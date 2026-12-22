"""Export the selected checkpoint and short, reference-labelled MIT-BIH excerpts."""

import argparse
import json
import sys
from pathlib import Path
from shutil import copy2

import numpy as np
import torch
import wfdb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import data, models


def export(model_dir):
    config = json.loads((model_dir / "config.json").read_text())
    model = models.build(config["model"], **config)
    model.load_state_dict(torch.load(model_dir / "best.pt", map_location="cpu", weights_only=True))
    model.eval()
    torch.onnx.export(
        model, (torch.zeros(2, 256), torch.ones(2, 3)), str(model_dir / "model.onnx"),
        input_names=["windows", "rr"], output_names=["logits"], opset_version=17,
        dynamic_axes={"windows": {0: "batch"}, "rr": {0: "batch"}, "logits": {0: "batch"}},
        dynamo=False,
    )


def export_library():
    limit = 120 * data.FS
    arrays = {}
    for record in data.TEST_RECORDS:
        path = str(ROOT / "data" / "mitdb" / str(record))
        lead = wfdb.rdheader(path).sig_name.index("MLII")
        arrays[f"signal_{record}"] = wfdb.rdrecord(path, channels=[lead], sampto=limit).p_signal[:, 0]
        ann = wfdb.rdann(path, "atr", sampto=limit - 1)
        mapped = [(sample, data.CLASSES.index(data.AAMI[label]))
                  for sample, label in zip(ann.sample, ann.symbol) if label in data.AAMI]
        arrays[f"reference_{record}"] = np.asarray(mapped, dtype=np.int32)
    np.savez_compressed(ROOT / "app" / "reference.npz", **arrays)


def export_catalog():
    for model_id, relative in {
        "batch_512": "models/final", "rr_branch": "runs/rr_branch",
        "no_rr_features": "runs/no_rr_features", "mlp": "runs/mlp",
    }.items():
        source = ROOT / relative
        export(source)
        target = ROOT / "models" / "catalog" / model_id
        target.mkdir(parents=True, exist_ok=True)
        for name in ("model.onnx", "config.json", "metrics.json"):
            copy2(source / name, target / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models" / "final")
    parser.add_argument("--catalog", action="store_true")
    args = parser.parse_args()
    if args.catalog:
        export_catalog()
    else:
        export(args.model_dir)
        export_library()
