"""Signal integrity gates and validation-derived selective prediction."""

import numpy as np
from scipy.special import softmax

from src.data import CLASSES, FS


def quality_segments(signal, fs=FS):
    """Report two-second intervals with flat traces or dominant sample-to-sample variation."""
    segments = []
    step = 2 * fs
    for a in range(0, len(signal), step):
        x = np.asarray(signal[a:a + step], dtype=float)
        if len(x) < fs // 2:
            continue
        span = np.ptp(x)
        centered = x - np.median(x)
        power = np.sqrt(np.mean(centered ** 2))
        roughness = np.sqrt(np.mean(np.diff(x) ** 2)) / max(power, 1e-9)
        reason = None
        if span <= 1e-6 or np.mean(np.diff(x) == 0) >= .98:
            reason = "flatline"
        elif roughness >= .8:
            reason = "high-frequency variation"
        if reason:
            segments.append({"start_sample": a, "stop_sample": a + len(x), "reason": reason})
    return segments


def bad_reason(sample, segments, before=90, after=166):
    return next((entry["reason"] for entry in segments
                 if entry["start_sample"] < sample + after and entry["stop_sample"] > sample - before), None)


def calibrated(probabilities, temperature):
    """Temperature scaling via log-softmax values, which differ from logits by a constant."""
    return softmax(np.log(np.maximum(probabilities, 1e-12)) / temperature, axis=-1)


def decide(beat, policy, segments):
    reason = bad_reason(beat["sample"], segments)
    if policy:
        p = beat.pop("_calibrated", None)
        if p is None:
            p = calibrated([beat["probabilities"][key] for key in CLASSES], policy["temperature"])
        beat["calibrated_probabilities"] = dict(zip(CLASSES, map(lambda value: round(float(value), 4), p)))
        threshold = policy["thresholds"][beat["label"]]
        if reason is None and (threshold is None or p[CLASSES.index(beat["label"])] < threshold):
            reason = "validation confidence rule"
    else:
        reason = reason or "no validated threshold"
    beat["decision"] = "withheld" if reason else "retained"
    beat["decision_reason"] = reason
    return beat
