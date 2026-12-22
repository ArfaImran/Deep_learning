"""Pick the deployed model by validation score only, then copy it to models/final.

The test set never influences the choice: among honest (patient-separated) runs, the one
with the highest validation macro-F1 (N, S, V) wins.
"""

import filecmp
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.experiments import EXPERIMENTS  # noqa: E402

candidates = []
for group, name, _ in EXPERIMENTS:
    path = Path("runs") / name / "metrics.json"
    if group == "leakage demo" or not path.exists():
        continue
    metrics = json.loads(path.read_text())
    candidates.append((metrics["best_val_macro_f1_nsv"], name, metrics))

candidates.sort(reverse=True)
score, name, metrics = candidates[0]
target = Path("models/final")
target.mkdir(parents=True, exist_ok=True)
checkpoint = Path("runs") / name / "best.pt"
export = target / "model.onnx"
if export.exists() and (
    not (target / "best.pt").is_file() or not filecmp.cmp(checkpoint, target / "best.pt", shallow=False)
):
    export.unlink()
    print("Selected weights changed. Regenerate the serving graph with scripts/export_serving_assets.py.")
for file in ("best.pt", "config.json", "metrics.json", "history.json", "curves.png", "confusion.png"):
    shutil.copy(Path("runs") / name / file, target / file)
(target / "selection.json").write_text(
    json.dumps({"selected_run": name, "rule": "highest validation macro-F1 (N,S,V)",
                "validation_score": score, "ranking": [(round(s, 4), n) for s, n, _ in candidates]},
               indent=2)
)
print(f"selected {name}: validation {score:.4f}, test macro-F1 {metrics['macro_f1']}")
