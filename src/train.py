"""Train and evaluate one configuration; every run is saved under runs/<name>/.

Saved per run: config.json, history.json (loss and macro-F1 per epoch), best.pt (weights
with the best validation macro-F1), metrics.json (test results), loss/confusion plots.
"""

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from torch import nn  # noqa: E402

from src import data as ecg  # noqa: E402
from src import models  # noqa: E402

DEFAULTS = {
    "model": "cnn",
    "channels": [16, 32, 64],
    "kernel": 7,
    "dropout": 0.3,
    "batchnorm": True,
    "use_rr": True,
    "optimizer": "adam",
    "lr": 1e-3,
    "weight_decay": 0.0,
    "batch_size": 128,
    "epochs": 20,
    "patience": 6,
    "class_weights": "sqrt",  # "full" (inverse frequency), "sqrt" (softer) or "none"
    "schedule": "cosine",  # "cosine" or "none"
    "threads": 2,
    "augment": True,
    "split": "inter",
    "seed": 0,
}


def augment(x):
    """Realistic ECG variations: amplitude scale, small time shift, low-level noise."""
    scale = torch.empty(x.size(0), 1).uniform_(0.85, 1.15)
    shift = int(torch.randint(-5, 6, (1,)))
    x = torch.roll(x * scale, shifts=shift, dims=1)
    return x + 0.03 * torch.randn_like(x)


def evaluate(model, X, rr, y, batch=2048):
    model.eval()
    predictions, losses = [], []
    loss_fn = nn.CrossEntropyLoss()
    with torch.no_grad():
        for i in range(0, len(y), batch):
            logits = model(X[i : i + batch], rr[i : i + batch])
            losses.append(loss_fn(logits, y[i : i + batch]).item() * len(logits))
            predictions.append(logits.argmax(1))
    predicted = torch.cat(predictions).numpy()
    return sum(losses) / len(y), predicted


def report(y_true, y_pred):
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=range(4), zero_division=0
    )
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "per_class": {
            c: {
                "precision": round(float(p), 4),
                "recall": round(float(r), 4),
                "f1": round(float(f), 4),
                "support": int(s),
            }
            for c, p, r, f, s in zip(ecg.CLASSES, precision, recall, f1, support)
        },
        "confusion": confusion_matrix(y_true, y_pred, labels=range(4)).tolist(),
    }


def plot(history, confusion, out):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].plot(epochs, history["train_loss"], label="train")
    axes[0].plot(epochs, history["val_loss"], label="validation")
    axes[0].set(title="Loss", xlabel="epoch")
    axes[0].legend()
    axes[1].plot(epochs, history["val_macro_f1"], color="tab:green")
    axes[1].set(title="Validation macro-F1 (N, S, V)", xlabel="epoch", ylim=(0, 1))
    fig.tight_layout()
    fig.savefig(out / "curves.png", dpi=120)
    plt.close(fig)
    matrix = np.array(confusion)
    normalised = matrix / matrix.sum(1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(4.4, 3.8))
    ax.imshow(normalised, cmap="Blues", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{matrix[i, j]}\n{normalised[i, j]:.0%}", ha="center", va="center",
                    fontsize=8, color="white" if normalised[i, j] > 0.5 else "black")
    ax.set(xticks=range(4), yticks=range(4), xticklabels=ecg.CLASSES, yticklabels=ecg.CLASSES,
           xlabel="predicted", ylabel="true", title="Test confusion matrix")
    fig.tight_layout()
    fig.savefig(out / "confusion.png", dpi=120)
    plt.close(fig)


def run(name, overrides=None, data=None, quiet=False):
    config = {**DEFAULTS, **(overrides or {})}
    torch.set_num_threads(config["threads"])
    torch.manual_seed(config["seed"])
    np.random.seed(config["seed"])
    data = data or ecg.load()
    parts = ecg.split(data, config["split"], config["seed"])
    tensors = {
        part: (
            torch.from_numpy(data["X"][idx]),
            torch.from_numpy(data["rr"][idx]),
            torch.from_numpy(data["y"][idx]),
        )
        for part, idx in parts.items()
        if part != "val_records"
    }
    Xtr, rrtr, ytr = tensors["train"]
    model = models.build(config["model"], **config)
    counts = torch.bincount(ytr, minlength=4).float()
    inverse = counts.sum() / (4 * counts.clamp(min=1))
    weights = {"full": inverse, "sqrt": inverse.sqrt(), "none": None}[config["class_weights"]]
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    optimizer = {
        "adam": torch.optim.Adam,
        "adamw": torch.optim.AdamW,
        "sgd": lambda p, lr, weight_decay: torch.optim.SGD(
            p, lr=lr, momentum=0.9, weight_decay=weight_decay
        ),
    }[config["optimizer"]](model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])

    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"])
        if config["schedule"] == "cosine"
        else None
    )
    out = Path("runs") / name
    out.mkdir(parents=True, exist_ok=True)
    history = {"train_loss": [], "val_loss": [], "val_macro_f1": [], "seconds": []}  # val F1 = N,S,V
    best, stale = -1.0, 0
    for epoch in range(config["epochs"]):
        started = time.time()
        model.train()
        order = torch.randperm(len(ytr))
        total = 0.0
        for i in range(0, len(order), config["batch_size"]):
            idx = order[i : i + config["batch_size"]]
            x = augment(Xtr[idx]) if config["augment"] else Xtr[idx]
            loss = loss_fn(model(x, rrtr[idx]), ytr[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)
        if scheduler:
            scheduler.step()
        val_loss, val_pred = evaluate(model, *tensors["val"])
        # Model selection uses N, S and V only: the validation patients contain just 16 F
        # beats, so an F1 term for F would make the choice depend on a handful of beats.
        val_f1 = f1_score(
            tensors["val"][2].numpy(), val_pred, labels=[0, 1, 2], average="macro", zero_division=0
        )
        history["train_loss"].append(round(total / len(ytr), 4))
        history["val_loss"].append(round(val_loss, 4))
        history["val_macro_f1"].append(round(float(val_f1), 4))
        history["seconds"].append(round(time.time() - started, 1))
        if not quiet:
            print(f"{name} epoch {epoch + 1}: train {total / len(ytr):.3f} "
                  f"val {val_loss:.3f} val-F1 {val_f1:.3f}", flush=True)
        if val_f1 > best:
            best, stale = val_f1, 0
            torch.save(model.state_dict(), out / "best.pt")
        else:
            stale += 1
            if stale >= config["patience"]:
                break

    model.load_state_dict(torch.load(out / "best.pt"))
    _, test_pred = evaluate(model, *tensors["test"])
    metrics = report(tensors["test"][2].numpy(), test_pred)
    metrics.update(
        best_val_macro_f1_nsv=round(best, 4),
        epochs_run=len(history["train_loss"]),
        parameters=models.parameters(model),
        train_seconds=round(sum(history["seconds"]), 1),
        val_records=parts["val_records"],
        test_records=np.unique(data["record"][parts["test"]]).tolist(),
    )
    (out / "config.json").write_text(json.dumps(config, indent=2))
    (out / "history.json").write_text(json.dumps(history, indent=2))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    plot(history, metrics["confusion"], out)
    return config, history, metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--set", default="{}", help='JSON overrides, e.g. \'{"lr": 0.0003}\'')
    args = parser.parse_args()
    _, _, metrics = run(args.name, json.loads(args.set))
    print(json.dumps({k: metrics[k] for k in ("accuracy", "macro_f1", "per_class")}, indent=2))
