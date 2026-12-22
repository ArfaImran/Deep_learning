"""Inference on raw ECG: find heartbeats, cut windows exactly as in training, classify.

In deployment there are no expert annotations, so R peaks are found automatically with a
simplified Pan-Tompkins detector (derivative -> square -> moving-window integration ->
peak picking with a 250 ms refractory period), then refined to the largest local deflection.
"""

import json
from pathlib import Path

import numpy as np
from scipy.special import softmax
from scipy.signal import find_peaks

from src import data as ecg


# Tuned on training-side (DS1) patients only, see scripts/tune_detector.py.
THRESHOLD_FACTOR, THRESHOLD_WINDOW_S = 0.2, 10


def detect_r_peaks(signal, fs=ecg.FS):
    clean = ecg.remove_baseline(np.asarray(signal, dtype=np.float64))
    n = int(0.15 * fs)
    energy = np.convolve(np.diff(clean, prepend=clean[0]) ** 2, np.ones(n) / n, mode="same")
    # Local threshold: quiet stretches with small beats are not judged against the
    # loudest beats of the whole recording.
    w = int(THRESHOLD_WINDOW_S * fs)
    threshold = np.empty_like(energy)
    for start in range(0, len(energy), w // 2):
        segment = energy[max(0, start - w // 2) : start + w]
        threshold[start : start + w // 2] = THRESHOLD_FACTOR * np.percentile(segment, 98)
    candidates, _ = find_peaks(energy, distance=int(0.25 * fs))
    candidates = candidates[energy[candidates] > threshold[candidates]]
    half = int(0.06 * fs)
    peaks = []
    for c in candidates:
        lo, hi = max(0, c - half), min(len(clean), c + half)
        peaks.append(lo + int(np.argmax(np.abs(clean[lo:hi]))))
    return np.unique(np.array(peaks, dtype=int)), clean


def beats_from_signal(signal, peaks=None, fs=ecg.FS):
    """Windows and RR features for every beat with a full window and both neighbours."""
    if peaks is None:
        peaks, clean = detect_r_peaks(signal, fs)
    else:
        clean = ecg.remove_baseline(np.asarray(signal, dtype=np.float64))
    return _windows(clean, peaks, fs)


def prepare_signal(signal, fs=ecg.FS):
    if fs != ecg.FS:
        raise ValueError(f"The model expects {ecg.FS} Hz signals; got {fs} Hz")
    peaks, clean = detect_r_peaks(signal, fs)
    windows, rr, positions = _windows(clean, peaks, fs)
    return clean, peaks, windows, rr, positions


def _windows(clean, peaks, fs):
    if len(peaks) < 3:
        return np.empty((0, 256), np.float32), np.empty((0, 3), np.float32), np.empty(0, int)
    rr = np.diff(peaks) / fs
    mean_rr = rr.mean()
    windows, features, kept = [], [], []
    for i in range(1, len(peaks) - 1):
        s = peaks[i]
        if s - ecg.BEFORE < 0 or s + ecg.AFTER > len(clean):
            continue
        w = clean[s - ecg.BEFORE : s + ecg.AFTER]
        windows.append(((w - w.mean()) / (w.std() + 1e-6)).astype(np.float32))
        local = rr[max(0, i - 10) : i].mean()
        features.append([rr[i - 1] / mean_rr, rr[i] / mean_rr, rr[i - 1] / local])
        kept.append(s)
    return np.stack(windows), np.array(features, np.float32), np.array(kept)


class Classifier:
    def __init__(self, run_dir):
        run_dir = Path(run_dir)
        self.config = json.loads((run_dir / "config.json").read_text())
        self.name = run_dir.name
        graph = run_dir / "model.onnx"
        if graph.exists():
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.intra_op_num_threads = 2
            options.inter_op_num_threads = 1
            session = ort.InferenceSession(str(graph), options, providers=["CPUExecutionProvider"])
            requires_rr = any(item.name == "rr" for item in session.get_inputs())
            self._logits = lambda windows, rr: session.run(
                None, {"windows": windows, **({"rr": rr} if requires_rr else {})}
            )[0]
            self.runtime = "ONNX Runtime"
        else:
            import torch
            from src import models

            model = models.build(self.config["model"], **self.config)
            model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True))
            model.eval()

            def torch_logits(windows, rr):
                with torch.inference_mode():
                    return model(torch.from_numpy(windows), torch.from_numpy(rr)).numpy()

            self._logits = torch_logits
            self.runtime = "PyTorch"

    def predict(self, windows, rr):
        return softmax(self._logits(windows, rr), axis=1)

    def logits(self, windows, rr):
        return np.concatenate([self._logits(windows[i:i + 256], rr[i:i + 256])
                               for i in range(0, len(windows), 256)], axis=0)

    def analyze_signal(self, signal, fs=ecg.FS, *, compare_timing=False, comparator=None, temperature=None):
        clean, peaks, windows, rr, positions = prepare_signal(signal, fs)
        if not len(positions):
            return clean, peaks, []
        def scores(engine, timing):
            return softmax(engine.logits(windows, timing), axis=1)

        logits = self.logits(windows, rr)
        probabilities = softmax(logits, axis=1)
        neutral = scores(self, np.ones_like(rr)) if compare_timing and self.config.get("use_rr", True) else None
        compared = scores(comparator, rr) if comparator is not None else None
        beats = [
            {
                "sample": int(p),
                "time_s": round(p / fs, 3),
                "label": ecg.CLASSES[int(pr.argmax())],
                "confidence": round(float(pr.max()), 3),
                "probabilities": dict(zip(ecg.CLASSES, map(lambda v: round(float(v), 4), pr))),
                "rr": timing.round(4).astype(float).tolist(),
            }
            for p, pr, timing in zip(positions, probabilities, rr)
        ]
        if temperature is not None:
            for beat, calibrated in zip(beats, softmax(logits / temperature, axis=1)):
                beat["_calibrated"] = calibrated
        for key, results in (("neutral_rr", neutral), ("comparison_model", compared)):
            if results is not None:
                for beat, probabilities in zip(beats, results):
                    beat[key] = {
                        "label": ecg.CLASSES[int(probabilities.argmax())],
                        "probabilities": {label: round(float(score), 4)
                                          for label, score in zip(ecg.CLASSES, probabilities)},
                    }
        return clean, peaks, beats

    def classify_signal(self, signal, fs=ecg.FS):
        return self.analyze_signal(signal, fs)[2]
