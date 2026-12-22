"""Check signal recovery on programmatically rendered held-out ECG strips."""

import io
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.digitizer import Calibration, digitize
from app.main import attach_reference
from scripts.render_reference_strip import render
from src.data import FS, TEST_RECORDS
from src.inference import Classifier


def run():
    model = Classifier(ROOT / "models" / "final")
    rows = []
    with np.load(ROOT / "app" / "reference.npz") as library:
        for record in TEST_RECORDS:
            original = library[f"signal_{record}"][:FS * 10]
            picture = io.BytesIO()
            render(original, picture)
            try:
                traced = digitize(picture.getvalue(), Calibration(seconds=10))
            except ValueError as exc:
                rows.append({"record": record, "error": str(exc)})
                continue
            recovered = np.asarray(traced["signal"])
            baseline = model.analyze_signal(original)[2]
            predictions = model.analyze_signal(recovered)[2]
            agreement = attach_reference(predictions, baseline)
            rows.append({"record": record, "correlation": round(float(np.corrcoef(original, recovered)[0,1]), 4),
                         "coverage": traced["quality"]["coverage"], "compared": agreement["matched"],
                         "agreed": agreement["agree"], "source_beats": len(baseline)})
    completed = [row for row in rows if "error" not in row]
    report = {"protocol": "Ten-second single-lead strips rendered from held-out MIT-BIH signals",
              "images": len(rows), "completed": len(completed),
              "median_correlation": float(np.median([row["correlation"] for row in completed])),
              "paired_predictions": sum(row["compared"] for row in completed),
              "label_agreements": sum(row["agreed"] for row in completed), "results": rows}
    (ROOT / "results" / "digitization_evaluation.json").write_text(json.dumps(report, indent=2) + "\n")
    print({key: value for key, value in report.items() if key != "results"})


if __name__ == "__main__":
    run()
