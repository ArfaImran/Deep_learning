"""Create a Vercel release directory containing only inference dependencies and assets."""

from argparse import ArgumentParser
from pathlib import Path
from shutil import copy2

ROOT = Path(__file__).resolve().parents[1]


def stage(output):
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise SystemExit("Choose an empty Vercel release directory.")
    files = [
        "app/main.py", "app/accounts.py", "app/model_catalog.py", "app/digitizer.py", "app/cases.py", "app/wfdb_input.py",
        "app/reference.npz", "app/static/index.html", "app/static/workspace.css", "app/static/workspace.js",
        "app/static/intake.js", "app/static/clinical-review.js", "app/static/example-strip.png",
        "src/data.py", "src/inference.py", "src/review_policy.py",
        "models/final/model.onnx", "models/final/config.json", "models/final/metrics.json",
        "models/final/selection.json", "models/final/history.json", "results/summary.csv",
        "results/rr_ablation.json", "results/digitization_evaluation.json", "results/continuous_evaluation.json",
        "results/quality_checks.json",
    ]
    artifacts = (ROOT / "models" / "catalog").glob("*/*")
    files.extend(path.relative_to(ROOT).as_posix() for path in sorted(artifacts) if path.is_file())
    for relative in files:
        target = output / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        copy2(ROOT / relative, target)
    for name in ("requirements.txt", ".python-version", "vercel.json"):
        copy2(ROOT / name, output / name)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    stage(parser.parse_args().directory)
