import json
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import TEST_RECORDS
from src.review_policy import quality_segments
rng = np.random.default_rng(336)
total = flat = noise = clear_flags = 0
with np.load("app/reference.npz") as library:
    for record in TEST_RECORDS:
        clean = library[f"signal_{record}"][:3600]
        stop, start = 2160, 1440
        clear_flags += sum(interval["start_sample"] == start for interval in quality_segments(clean))
        changed = clean.copy()
        changed[start:stop] = 0
        flat += sum(item["start_sample"] == start and item["reason"] == "flatline" for item in quality_segments(changed))
        changed[start:stop] = rng.normal(0, 1, stop-start)
        noise += sum(item["start_sample"] == start and item["reason"] == "high-frequency variation" for item in quality_segments(changed))
        total += 1
result = {"records":total,"flatline_flagged":flat,"synthetic_noise_flagged":noise,"original_windows_flagged":clear_flags}
Path("results/quality_checks.json").write_text(json.dumps(result,indent=2)+"\n")
print(result)
