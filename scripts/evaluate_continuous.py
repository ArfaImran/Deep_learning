"""Calibrate on validation recordings and evaluate fresh detection through classification on DS2."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import wfdb
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.model_catalog import MODELS, engine
from src import data
from src.inference import prepare_signal
from src.review_policy import bad_reason, quality_segments

TARGET_PRECISION = .70
MIN_VALIDATION = 25
TOLERANCE = 36


def match(positions, samples):
    used = set()
    result = np.full(len(positions), -1, dtype=int)
    for i, center in enumerate(positions):
        a = np.searchsorted(samples, center - TOLERANCE)
        b = np.searchsorted(samples, center + TOLERANCE, side="right")
        eligible = [j for j in range(a, b) if j not in used]
        if eligible:
            j = min(eligible, key=lambda value: abs(samples[value] - center))
            result[i] = j
            used.add(j)
    return result


def recordings(records):
    result = []
    for number in records:
        path = str(ROOT / "data" / "mitdb" / str(number))
        signal = wfdb.rdrecord(path, channels=[wfdb.rdheader(path).sig_name.index("MLII")]).p_signal[:, 0]
        ann = wfdb.rdann(path, "atr")
        selected = [(int(s), data.CLASSES.index(data.AAMI[label]))
                    for s, label in zip(ann.sample, ann.symbol) if label in data.AAMI]
        samples, truth = map(np.asarray, zip(*selected))
        start = perf_counter()
        _, peaks, windows, rr, positions = prepare_signal(signal)
        flags = quality_segments(signal)
        valid = np.asarray([not bad_reason(sample, flags) for sample in positions], dtype=bool)
        elapsed = (perf_counter() - start) * 1000
        joined = match(positions, samples)
        matched = joined >= 0
        label = np.full(len(positions), -1)
        label[matched] = truth[joined[matched]]
        result.append({"id": number, "windows": windows, "rr": rr, "labels": label, "truth": truth,
                       "valid": valid, "preprocess_ms": elapsed, "n_peaks": len(peaks),
                       "matched_peaks": int(np.sum(match(peaks, samples) >= 0)), "seconds": len(signal) / data.FS})
        print("Prepared", number, flush=True)
    return result


def fit_policy(logits, labels, valid):
    good = (labels >= 0) & valid
    values, truth = logits[good], labels[good]
    def nll(log_t):
        scaled = values / np.exp(log_t)
        return np.mean(logsumexp(scaled, axis=1) - scaled[np.arange(len(truth)), truth])
    fit = minimize_scalar(nll, bounds=(-2, 3), method="bounded")
    temperature = float(np.exp(fit.x))
    distribution = softmax(logits / temperature, axis=1)
    predictions = distribution.argmax(axis=1)
    confidence = distribution.max(axis=1)
    thresholds = {}
    for i, label in enumerate(data.CLASSES):
        chosen = None
        for threshold in np.linspace(.25, .99, 75):
            keep = (predictions == i) & (confidence >= threshold) & valid
            if keep.sum() >= MIN_VALIDATION and np.mean(labels[keep] == i) >= TARGET_PRECISION:
                chosen = round(float(threshold), 4)
                break
        thresholds[label] = chosen
    return {"temperature": temperature, "thresholds": thresholds}


def reliability(raw, targets):
    count = len(targets)
    correct = raw.argmax(axis=1) == targets
    confidence = raw.max(axis=1)
    ece = 0
    for i in range(15):
        mask = (confidence >= i/15) & (confidence < (i+1)/15 if i < 14 else confidence <= 1)
        if mask.any():
            ece += mask.sum()/count * abs(correct[mask].mean() - confidence[mask].mean())
    brier = np.mean(np.sum((raw-np.eye(4)[targets])**2, axis=1))
    return {"ece": float(ece), "brier": float(brier)}


def evaluate(model, val, test):
    val_logits = np.concatenate([model.logits(row["windows"], row["rr"]) for row in val])
    policy = fit_policy(val_logits, np.concatenate([row["labels"] for row in val]),
                        np.concatenate([row["valid"] for row in val]))
    timing, labels, probabilities, raw, retained, stats = [], [], [], [], [], []
    for row in test:
        start = perf_counter()
        logits = model.logits(row["windows"], row["rr"])
        timing.append((perf_counter() - start) * 1000 + row["preprocess_ms"])
        prob = softmax(logits / policy["temperature"], axis=1)
        raw.append(softmax(logits, axis=1))
        cls, confidence = prob.argmax(axis=1), prob.max(axis=1)
        limits = [policy["thresholds"][key] if policy["thresholds"][key] is not None else 2 for key in data.CLASSES]
        keep = row["valid"] & (confidence >= np.asarray(limits)[cls])
        labels.append(row["labels"])
        probabilities.append(prob)
        retained.append(keep)
        totals = np.bincount(row["truth"], minlength=4)
        hits = np.bincount(cls[(cls == row["labels"]) & keep], minlength=4)
        tp_all = np.bincount(cls[cls == row["labels"]], minlength=4)
        pred_total = np.bincount(cls, minlength=4)
        stats.append((totals, hits, tp_all, pred_total))
    y, p, r, keep = map(np.concatenate, (labels, probabilities, raw, retained))
    matched = y >= 0
    cls = p.argmax(axis=1)
    totals, hits, all_hits, all_pred = np.sum(stats, axis=0)
    rng = np.random.default_rng(883)
    groups = np.asarray(stats)[rng.integers(len(stats), size=(800, len(stats)))].sum(axis=1)
    per_class = {}
    for i, name in enumerate(data.CLASSES):
        recall_i = groups[:, 2, i] / groups[:, 0, i].clip(min=1)
        truth = y[matched] == i
        specificity = np.mean(cls[matched & (y != i)] != i)
        per_class[name] = {
            "support": int(totals[i]), "e2e_recall": float(all_hits[i] / max(totals[i], 1)),
            "e2e_precision": float(all_hits[i] / max(all_pred[i], 1)),
            "e2e_recall_ci95": np.quantile(recall_i, [.025,.975]).tolist(),
            "selective_e2e_recall": float(hits[i] / max(totals[i], 1)),
            "matched_specificity": float(specificity),
            "matched_average_precision": float(average_precision_score(truth, p[matched, i])),
        }
    matrix = np.zeros((4,4), dtype=int)
    np.add.at(matrix, (y[matched], cls[matched]), 1)
    macro = np.mean(2 * all_hits / np.maximum(totals + all_pred, 1))
    return {"policy": policy, "matched_beats": int(matched.sum()), "classified_candidates": len(y),
            "withheld": int((~keep).sum()), "coverage": float(keep.mean()),
            "retained_precision": float(np.mean(y[keep] == cls[keep])) if keep.any() else None,
            "end_to_end_macro_f1": float(macro), "matched_confusion": matrix.tolist(), "per_class": per_class,
            "raw_calibration": reliability(r[matched], y[matched]),
            "scaled_calibration": reliability(p[matched], y[matched]),
            "median_processing_ms_per_record": float(np.median(timing))}


if __name__ == "__main__":
    validation = recordings(data.VALIDATION_RECORDS)
    testing = recordings(data.TEST_RECORDS)
    output = {"validation_records": data.VALIDATION_RECORDS, "test_records": data.TEST_RECORDS,
              "reference_beats": sum(len(row["truth"]) for row in testing),
              "matched_peaks": sum(row["matched_peaks"] for row in testing),
              "detected_peaks": sum(row["n_peaks"] for row in testing),
              "target_validation_precision": TARGET_PRECISION, "minimum_validation_predictions": MIN_VALIDATION,
              "matching_tolerance_ms": 100, "models": {}}
    for key in MODELS:
        output["models"][key] = evaluate(engine(key), validation, testing)
        print(key, output["models"][key]["policy"], flush=True)
    (ROOT/"results"/"continuous_evaluation.json").write_text(json.dumps(output, indent=2) + "\n")
