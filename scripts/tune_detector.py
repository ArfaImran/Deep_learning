"""Tune the R-peak detector threshold on training-side (DS1) patients only.

Run from the project root: python scripts/tune_detector.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, wfdb
from scipy.signal import find_peaks
from src import data as ecg
from src.inference import detect_r_peaks

def detect(signal, factor, window_s):
    clean = ecg.remove_baseline(signal)
    n = int(0.15 * ecg.FS)
    energy = np.convolve(np.diff(clean, prepend=clean[0]) ** 2, np.ones(n) / n, mode="same")
    # Local threshold: a fraction of the 98th percentile in a sliding window, so quiet
    # stretches with small beats are not judged against the loudest beats of the record.
    w = int(window_s * ecg.FS)
    thr = np.empty_like(energy)
    for start in range(0, len(energy), w // 2):
        seg = energy[max(0, start - w // 2): start + w]
        thr[start:start + w // 2] = factor * np.percentile(seg, 98)
    cand, _ = find_peaks(energy, distance=int(0.25 * ecg.FS))
    cand = cand[energy[cand] > thr[cand]]
    half = int(0.06 * ecg.FS)
    return np.unique([max(0, c - half) + int(np.argmax(np.abs(clean[max(0, c - half): c + half]))) for c in cand])

def score(records, detector):
    tp = fn = fp = 0
    for r in records:
        h = wfdb.rdheader(f"data/mitdb/{r}")
        sig = wfdb.rdrecord(f"data/mitdb/{r}", channels=[h.sig_name.index("MLII")]).p_signal[:, 0]
        ann = wfdb.rdann(f"data/mitdb/{r}", "atr")
        true = np.array([s for s, c in zip(ann.sample, ann.symbol) if c in "NLRejAaJSVEFf/Q"])
        det = detector(sig)
        used = np.zeros(len(det), bool); m = 0
        for t, i in zip(true, np.searchsorted(det, true)):
            for k in (i - 1, i):
                if 0 <= k < len(det) and not used[k] and abs(det[k] - t) <= 36:
                    used[k] = True; m += 1; break
        tp += m; fn += len(true) - m; fp += len(det) - used.sum()
    return tp, fn, fp

if __name__ == "__main__":
    if "--test" in sys.argv:
        tp, fn, fp = score(ecg.TEST_RECORDS, lambda signal: detect_r_peaks(signal)[0])
        print(f"Sensitivity {tp / (tp + fn):.4f}, positive predictivity {tp / (tp + fp):.4f} "
              f"(TP {tp}, FN {fn}, FP {fp}; {len(ecg.TEST_RECORDS)} test records)")
    else:
        for factor in (0.1, 0.2, 0.3):
            for window_s in (5, 10):
                tp, fn, fp = score(ecg.DS1, lambda signal: detect(signal, factor, window_s))
                se, ppv = tp / (tp + fn), tp / (tp + fp)
                print(f"factor {factor} window {window_s}s: sensitivity {se:.4f} "
                      f"ppv {ppv:.4f} sum {se + ppv:.4f}", flush=True)
