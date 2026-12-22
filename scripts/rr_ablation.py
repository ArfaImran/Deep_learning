"""Measure how neutralizing RR inputs affects the selected model on held-out beats."""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import data, inference
from src.train import report


def compare(dataset, model):
    indices = data.split(dataset)["test"]
    actual, neutral = [], []
    for start in range(0, len(indices), 512):
        batch = indices[start:start + 512]
        windows, rr = dataset["X"][batch], dataset["rr"][batch]
        actual.append(model.predict(windows, rr).argmax(axis=1))
        neutral.append(model.predict(windows, np.ones_like(rr)).argmax(axis=1))
    y = dataset["y"][indices]
    observed, changed = np.concatenate(actual), np.concatenate(neutral)
    return {
        "test_beats": len(indices),
        "test_subjects": len(np.unique(dataset["record"][indices])),
        "label_switches": int(np.count_nonzero(observed != changed)),
        "label_switches_by_reference": {
            label: int(np.count_nonzero((observed != changed) & (y == i)))
            for i, label in enumerate(data.CLASSES)
        },
        "observed_rr": report(y, observed),
        "neutral_rr": report(y, changed),
    }


if __name__ == "__main__":
    result = compare(data.load(ROOT / "data" / "beats.npz"), inference.Classifier(ROOT / "models" / "final"))
    (ROOT / "results" / "rr_ablation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"{result['label_switches']:,} of {result['test_beats']:,} predictions changed.")
