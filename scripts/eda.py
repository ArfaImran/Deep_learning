"""Exploratory data analysis figures for the proposal (results/eda_*.png)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src import data as ecg  # noqa: E402

COLORS = {"N": "#64748b", "S": "#d97706", "V": "#dc2626", "F": "#7c3aed"}

d = ecg.load()
parts = ecg.split(d, "inter")
included = np.concatenate([parts[name] for name in ("train", "val", "test")])
d = {key: values[included] for key, values in d.items()}
parts = ecg.split(d, "inter")
out = Path("results")
out.mkdir(exist_ok=True)

# 1. Class distribution per split (log scale shows the imbalance).
fig, ax = plt.subplots(figsize=(7, 3.4))
width = 0.26
for k, name in enumerate(("train", "val", "test")):
    counts = np.bincount(d["y"][parts[name]], minlength=4)
    ax.bar(np.arange(4) + (k - 1) * width, counts, width, label=f"{name} ({len(parts[name]):,})")
    for i, c in enumerate(counts):
        ax.text(i + (k - 1) * width, c, f"{c:,}", ha="center", va="bottom", fontsize=6.5)
ax.set(xticks=range(4), xticklabels=ecg.CLASSES, yscale="log", ylabel="beats (log scale)",
       title="Beats per class and split (patients never shared between splits)")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(out / "eda_class_distribution.png", dpi=130)
plt.close(fig)

# 2. Mean beat shape per class with one standard deviation band.
t = (np.arange(256) - ecg.BEFORE) / ecg.FS * 1000
fig, axes = plt.subplots(1, 4, figsize=(12, 2.8), sharey=True)
for ax, (i, c) in zip(axes, enumerate(ecg.CLASSES)):
    beats = d["X"][d["y"] == i]
    mean, std = beats.mean(0), beats.std(0)
    ax.fill_between(t, mean - std, mean + std, color=COLORS[c], alpha=0.2)
    ax.plot(t, mean, color=COLORS[c])
    ax.set(title=f"{c} (n={len(beats):,})", xlabel="ms from R peak")
axes[0].set_ylabel("normalised amplitude")
fig.tight_layout()
fig.savefig(out / "eda_mean_beats.png", dpi=130)
plt.close(fig)

# 3. RR features per class: why rhythm timing helps separate S from N.
fig, axes = plt.subplots(1, 2, figsize=(9, 3))
for i, c in enumerate(ecg.CLASSES):
    rr = d["rr"][d["y"] == i]
    axes[0].hist(rr[:, 0], bins=60, range=(0.3, 1.8), density=True, histtype="step",
                 color=COLORS[c], label=c)
    axes[1].hist(rr[:, 2], bins=60, range=(0.3, 1.8), density=True, histtype="step",
                 color=COLORS[c], label=c)
axes[0].set(title="Previous RR / patient's mean RR", xlabel="ratio")
axes[1].set(title="Previous RR / local mean RR (last 10 beats)", xlabel="ratio")
axes[0].legend()
fig.tight_layout()
fig.savefig(out / "eda_rr_features.png", dpi=130)
plt.close(fig)

summary = {
    "beats": int(len(d["y"])),
    "patients": int(len(set(d["record"]))),
    "per_class": dict(zip(ecg.CLASSES, map(int, np.bincount(d["y"], minlength=4)))),
    "missing_values": int(np.isnan(d["X"]).sum() + np.isnan(d["rr"]).sum()),
}
print(summary)
