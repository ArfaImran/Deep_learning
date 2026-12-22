"""MIT-BIH beat extraction and patient-separated splits.

Each heartbeat becomes one example: a 0.7 s window of the ECG (lead MLII) centred on the
annotated R peak, plus three timing features (RR intervals). Beats are labelled with the
four AAMI classes used in arrhythmia research:

    N  normal and bundle-branch-block beats      (N, L, R, e, j)
    S  supraventricular ectopic beats             (A, a, J, S)
    V  ventricular ectopic beats                  (V, E)
    F  fusion of ventricular and normal beats     (F)

Records with pacemakers (102, 104, 107, 217) are excluded, as is standard. The test set
uses the DS1/DS2 split of de Chazal et al. (2004), with record 202 held out of the
benchmark because it shares a subject with validation record 201.
"""

from pathlib import Path

import numpy as np
from scipy.signal import medfilt

FS = 360  # samples per second
BEFORE, AFTER = 90, 166  # 0.25 s before and 0.46 s after the R peak -> 256 samples
CLASSES = ["N", "S", "V", "F"]
AAMI = {
    **dict.fromkeys("NLRej", "N"),
    **dict.fromkeys("AaJS", "S"),
    **dict.fromkeys("VE", "V"),
    "F": "F",
}
DS1 = [101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122, 124, 201, 203, 205, 207, 208,
       209, 215, 220, 223, 230]
DS2 = [100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210, 212, 213, 214, 219, 221, 222,
       228, 231, 232, 233, 234]
# PhysioNet's MIT-BIH directory identifies 201 and 202 as recordings of one subject.
# Keep 201 in validation and retain 202 in the data archive and random-split illustration.
RECORD_TO_SUBJECT = {202: 201}
TEST_RECORDS = [record for record in DS2 if RECORD_TO_SUBJECT.get(record, record) not in DS1]


def remove_baseline(signal):
    """Baseline wander removal with two median filters (200 ms then 600 ms)."""
    baseline = medfilt(medfilt(signal, 71), 215)
    return signal - baseline


def record_beats(path, record):
    """(windows, rr_features, labels) for one record."""
    import wfdb

    header = wfdb.rdheader(str(path / str(record)))
    lead = header.sig_name.index("MLII")
    signal = wfdb.rdrecord(str(path / str(record)), channels=[lead]).p_signal[:, 0]
    signal = remove_baseline(signal)
    ann = wfdb.rdann(str(path / str(record)), "atr")
    peaks = [(s, AAMI[c]) for s, c in zip(ann.sample, ann.symbol) if c in AAMI]
    samples = np.array([s for s, _ in peaks])
    rr = np.diff(samples) / FS
    mean_rr = rr.mean()
    windows, features, labels = [], [], []
    # Skip the first and last beat: they lack a previous or next RR interval.
    for i in range(1, len(peaks) - 1):
        sample, label = peaks[i]
        if sample - BEFORE < 0 or sample + AFTER > len(signal):
            continue
        window = signal[sample - BEFORE : sample + AFTER]
        window = (window - window.mean()) / (window.std() + 1e-6)
        pre, post = rr[i - 1], rr[i]
        local = rr[max(0, i - 10) : i].mean()
        # RR features are relative to the patient's own rhythm, so no label is used.
        features.append([pre / mean_rr, post / mean_rr, pre / local])
        windows.append(window.astype(np.float32))
        labels.append(CLASSES.index(label))
    return np.stack(windows), np.array(features, np.float32), np.array(labels, np.int64)


def build(raw_dir="data/mitdb", out="data/beats.npz"):
    raw = Path(raw_dir)
    parts = {"X": [], "rr": [], "y": [], "record": []}
    for record in DS1 + DS2:
        X, rr, y = record_beats(raw, record)
        parts["X"].append(X)
        parts["rr"].append(rr)
        parts["y"].append(y)
        parts["record"].append(np.full(len(y), record))
    data = {k: np.concatenate(v) for k, v in parts.items()}
    np.savez_compressed(out, **data)
    return data


def load(path="data/beats.npz"):
    return dict(np.load(path))


# Whole DS1 patients held out for validation (model selection / early stopping). Chosen for a
# mix of S and V beats; record 208 stays in training because it holds 372 of the 415 F beats
# on the training side, and the model would otherwise barely see the F class.
VALIDATION_RECORDS = [118, 201, 207, 223]


def choose_validation(data=None):
    return VALIDATION_RECORDS


def split(data, scheme="inter", seed=0):
    """Index arrays for train/val/test.

    inter: patients are separated (DS1 train/val, DS2 test) - the honest setting.
    intra: beats from all patients are shuffled together - the common but leaky setting,
           kept only to show how much it inflates scores.
    """
    n = len(data["y"])
    if scheme == "inter":
        val_records = choose_validation(data)
        is_ds1 = np.isin(data["record"], DS1)
        is_val = np.isin(data["record"], val_records)
        return {
            "train": np.where(is_ds1 & ~is_val)[0],
            "val": np.where(is_val)[0],
            "test": np.where(np.isin(data["record"], TEST_RECORDS))[0],
            "val_records": val_records,
        }
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    a, b = int(0.7 * n), int(0.85 * n)
    return {"train": order[:a], "val": order[a:b], "test": order[b:], "val_records": []}


if __name__ == "__main__":
    data = build()
    print("beats:", len(data["y"]), "per class:", dict(zip(CLASSES, np.bincount(data["y"]))))
    parts = split(data)
    for name in ("train", "val", "test"):
        counts = np.bincount(data["y"][parts[name]], minlength=4)
        print(name, len(parts[name]), dict(zip(CLASSES, counts)))
    print("validation patients:", parts["val_records"])
