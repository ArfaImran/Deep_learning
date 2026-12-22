"""Allowlisted model artifacts and metadata for the evaluator."""

import json
from functools import lru_cache
from pathlib import Path

from fastapi import HTTPException

from src.inference import Classifier

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = "batch_512"
MODELS = {
    DEFAULT: ("1D CNN · Validation-selected", "CNN", "Waveform with three RR timing ratios"),
    "rr_branch": ("1D CNN · Separate RR branch", "CNN", "Waveform and independently encoded timing ratios"),
    "no_rr_features": ("1D CNN · Waveform only", "CNN", "Waveform without timing ratios"),
    "mlp": ("Multilayer perceptron · Baseline", "MLP", "Flattened waveform with RR timing ratios"),
}


@lru_cache
def engine(model_id):
    return Classifier(ROOT / "models" / "catalog" / model_id)


@lru_cache
def catalog():
    entries = []
    for model_id, (title, architecture, inputs) in MODELS.items():
        directory = ROOT / "models" / "catalog" / model_id
        if not (directory / "model.onnx").is_file():
            continue
        config = json.loads((directory / "config.json").read_text())
        metrics = json.loads((directory / "metrics.json").read_text())
        entries.append({"id": model_id, "title": title, "architecture": architecture,
                        "inputs": inputs, "config": config, "metrics": metrics})
    return entries


def select(model_id, comparison, default_engine):
    available = {entry["id"] for entry in catalog()}
    requested = {value for value in (model_id, comparison) if value is not None}
    if requested - available:
        raise HTTPException(422, "Select checkpoints from the model catalog.")
    if comparison == model_id:
        raise HTTPException(422, "Choose a different comparison checkpoint.")
    return default_engine if model_id == DEFAULT else engine(model_id), engine(comparison) if comparison else None
