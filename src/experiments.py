"""Run the full experiment grid (resumable) and write results/summary.csv + comparison plots.

  python -m src.experiments          # run everything not yet finished
  python -m src.experiments --report # only rebuild the summary from saved runs
  python -m src.experiments --refresh-test # reevaluate saved patient-split checkpoints
"""

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from src import data as ecg  # noqa: E402
from src import models  # noqa: E402
from src.train import evaluate, plot, report, run  # noqa: E402

EXPERIMENTS = [
    # group, name, overrides
    ("baseline", "mlp", {"model": "mlp"}),
    ("baseline", "cnn", {}),
    ("learning rate", "lr_3e-3", {"lr": 3e-3}),
    ("learning rate", "lr_3e-4", {"lr": 3e-4}),
    ("learning rate", "lr_1e-4", {"lr": 1e-4, "epochs": 30}),
    ("optimizer", "adamw_wd1e-4", {"optimizer": "adamw", "weight_decay": 1e-4}),
    ("optimizer", "sgd_momentum", {"optimizer": "sgd", "lr": 1e-2}),
    ("batch size", "batch_64", {"batch_size": 64}),
    ("batch size", "batch_512", {"batch_size": 512}),
    ("regularization", "dropout_0", {"dropout": 0.0}),
    ("regularization", "dropout_0.5", {"dropout": 0.5}),
    ("regularization", "weight_decay_1e-4", {"weight_decay": 1e-4}),
    ("regularization", "no_batchnorm", {"batchnorm": False}),
    ("data", "no_augmentation", {"augment": False}),
    ("data", "full_class_weights", {"class_weights": "full"}),
    ("data", "no_class_weights", {"class_weights": "none"}),
    ("optimizer", "no_lr_schedule", {"schedule": "none"}),
    ("training length", "short_training", {"schedule": "none", "epochs": 5}),
    ("data", "no_rr_features", {"use_rr": False}),
    ("architecture", "small", {"channels": [8, 16, 32]}),
    ("architecture", "deep", {"channels": [16, 32, 64, 128]}),
    ("architecture", "kernel_3", {"kernel": 3}),
    ("architecture", "kernel_15", {"kernel": 15}),
    ("architecture", "rr_branch", {"rr_branch": True}),
    ("architecture", "rr_branch_seed1", {"rr_branch": True, "seed": 1}),
    ("architecture", "rr_branch_seed2", {"rr_branch": True, "seed": 2}),
    ("leakage demo", "cnn_intra_patient", {"split": "intra"}),
    ("leakage demo", "mlp_intra_patient", {"model": "mlp", "split": "intra"}),
    ("repeatability", "cnn_seed1", {"seed": 1}),
    ("repeatability", "cnn_seed2", {"seed": 2}),
]


def refresh_test_metrics():
    """Reevaluate checkpoints after changing only the held-out test cohort."""
    dataset = ecg.load()
    parts = ecg.split(dataset)
    idx = parts["test"]
    tensors = tuple(torch.from_numpy(dataset[key][idx]) for key in ("X", "rr", "y"))
    test_records = np.unique(dataset["record"][idx]).tolist()
    for group, name, _ in EXPERIMENTS:
        out = Path("runs") / name
        metrics_path = out / "metrics.json"
        if group == "leakage demo" or not metrics_path.exists():
            continue
        config = json.loads((out / "config.json").read_text())
        metrics = json.loads(metrics_path.read_text())
        if config["split"] != "inter" or metrics["val_records"] != parts["val_records"]:
            raise ValueError(f"{name}: checkpoint does not use the expected validation split")
        torch.set_num_threads(config["threads"])
        model = models.build(config["model"], **config)
        model.load_state_dict(torch.load(out / "best.pt", map_location="cpu", weights_only=True))
        _, predictions = evaluate(model, *tensors)
        metrics.update(report(tensors[2].numpy(), predictions), test_records=test_records)
        history = json.loads((out / "history.json").read_text())
        plot(history, metrics["confusion"], out)
        temp_metrics = metrics_path.with_suffix(".tmp")
        temp_metrics.write_text(json.dumps(metrics, indent=2))
        temp_metrics.replace(metrics_path)
        print(f"Refreshed {name}: macro-F1 {metrics['macro_f1']:.4f}", flush=True)


def summarise():
    rows = []
    for group, name, overrides in EXPERIMENTS:
        path = Path("runs") / name / "metrics.json"
        if not path.exists():
            continue
        m = json.loads(path.read_text())
        rows.append({
            "group": group,
            "run": name,
            "changes": json.dumps(overrides) if overrides else "defaults",
            "test_macro_f1": m["macro_f1"],
            "test_accuracy": m["accuracy"],
            **{f"{c}_recall": m["per_class"][c]["recall"] for c in ecg.CLASSES},
            **{f"{c}_precision": m["per_class"][c]["precision"] for c in ecg.CLASSES},
            "best_val_macro_f1_nsv": m["best_val_macro_f1_nsv"],
            "epochs": m["epochs_run"],
            "parameters": m["parameters"],
            "train_seconds": m["train_seconds"],
        })
    out = Path("results")
    out.mkdir(exist_ok=True)
    if not rows:
        return rows
    with (out / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    honest = [r for r in rows if r["group"] != "leakage demo"]
    fig, ax = plt.subplots(figsize=(9, 0.32 * len(honest) + 1.2))
    names = [r["run"] for r in honest][::-1]
    ax.barh(names, [r["test_macro_f1"] for r in honest][::-1], color="tab:blue")
    ax.set(xlabel="test macro-F1 (unseen patients)", xlim=(0, 1),
           title="Experiment comparison")
    for i, r in enumerate(honest[::-1]):
        ax.text(r["test_macro_f1"] + 0.01, i, f"{r['test_macro_f1']:.3f}", va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "comparison.png", dpi=120)
    plt.close(fig)
    by_name = {row["run"]: row for row in rows}
    seed_lines = []
    for name, label in (("cnn", "default CNN"), ("rr_branch", "CNN + RR branch")):
        names = [name, f"{name}_seed1", f"{name}_seed2"]
        if all(run_name in by_name for run_name in names):
            scores = [by_name[run_name]["test_macro_f1"] for run_name in names]
            recalls = [by_name[run_name]["S_recall"] for run_name in names]
            seed_lines.append(
                f"{label}: test macro-F1 {np.mean(scores):.3f} +/- {np.std(scores):.3f}"
                f" | S recall {np.mean(recalls):.2f} +/- {np.std(recalls):.2f}"
            )
    if seed_lines:
        (out / "seed_variance.txt").write_text("\n".join(seed_lines) + "\n")
    return rows


if __name__ == "__main__":
    # Optional sharding for parallel workers: python -m src.experiments --shard 0/3
    shard = next((a.split("/") for a in sys.argv if "/" in a), ["0", "1"])
    index, total = int(shard[0]), int(shard[1])
    if "--refresh-test" in sys.argv:
        refresh_test_metrics()
    elif "--report" not in sys.argv:
        dataset = ecg.load()
        for position, (_, name, overrides) in enumerate(EXPERIMENTS):
            if position % total != index:
                continue
            if (Path("runs") / name / "metrics.json").exists():
                continue
            print("running", name, overrides, flush=True)
            _, _, metrics = run(name, overrides, data=dataset, quiet=True)
            print(f"  {name}: macro-F1 {metrics['macro_f1']}  accuracy {metrics['accuracy']}",
                  flush=True)
    for row in summarise():
        print(f"{row['group']:15s} {row['run']:22s} F1 {row['test_macro_f1']:.3f} "
              f"acc {row['test_accuracy']:.3f} S-rec {row['S_recall']:.2f} "
              f"V-rec {row['V_recall']:.2f} F-rec {row['F_recall']:.2f}")
