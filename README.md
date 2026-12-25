# Heartbeat ECG Review

A research workstation for single-lead ECG review. Heartbeat takes a continuous recording through signal preparation, beat detection, 1D CNN classification, and reviewer annotation. It separates automatic beat categories from withheld candidates and human observations in the exported report.

## Screenshots

**Recording review**

![Heartbeat recording review with annotated waveform and beat inspector](results/app_screenshot.png)

| Continuous evaluation | Reviewed report |
| --- | --- |
| ![Continuous recording benchmark and per-class metrics](results/continuous_benchmark_screenshot.png) | ![Reviewed ECG report with model findings and reviewer observations](results/review_report_screenshot.png) |

[View the example report](results/example_review_report.pdf)

## Quick start

Use Python 3.11 or 3.12. From the repository root, create a virtual environment, then install the serving dependencies and start the API.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

On macOS or Linux, use `.venv/bin/python` in place of `.venv\Scripts\python.exe`.

Open <http://127.0.0.1:8000>, create a local account, and analyze an included MIT-BIH reference recording. The serving bundle includes ONNX checkpoints and reference excerpts. API documentation is at [`/docs`](http://127.0.0.1:8000/docs).

### Docker

```sh
docker build -t heartbeat .
docker run --rm -p 127.0.0.1:8000:8000 -v ecg-accounts:/var/lib/ecg heartbeat
```

The volume retains the local account and review database. Use de-identified inputs and notes. The worklist stores review metadata, and waveform data remains in the current analysis session.

## Review a recording

1. Choose an annotated reference, upload a single-column CSV or TXT, open a supported WFDB header and signal pair, or calibrate a PNG or JPEG of a single ECG lead.
2. Choose one checkpoint or compare two checkpoints on the same detected beat windows.
3. Inspect the waveform, signal-quality intervals, model scores, and reasons for withholding. Review queued beats and record your annotations.
4. Save a review summary to the worklist, export CSV or JSON, or print a reviewed report to PDF.

CSV and WFDB inputs accept supported integer rates from 100 to 1,000 Hz and are resampled to 360 Hz. WFDB support covers paired formats 16 and 212 with a selectable II or MLII lead. The image workflow requires a clean single-lead crop and its duration. Its evaluation covers controlled rendered images.

## Evaluation

| Measure | Selected 1D CNN |
| --- | ---: |
| Continuous-recording macro-F1 | 0.4464 |
| Held-out continuous recordings and annotated beats | 21 / 47,569 |
| Automatic retention coverage | 82.0% |
| Expert-aligned beat-window macro-F1 | 0.4526 |

The continuous benchmark includes detector misses and unmatched predictions. Thresholds were set using validation recordings. The selected checkpoint's S, V, and F outputs did not qualify for automatic retention under that rule and appear as review candidates. Expected calibration error on the matched test subset changed from 0.0483 to 0.0516 after temperature scaling. The evidence covers MIT-BIH and controlled perturbations. External validation, clinical outcomes, and review-time savings have yet to be measured.

- [Continuous-recording metrics, recall intervals, and calibration](results/continuous_evaluation.json)
- [Checkpoint comparisons](results/summary.csv)
- [Signal-quality checks](results/quality_checks.json)
- [Image digitization evaluation](results/digitization_evaluation.json)
- [RR timing ablation](results/rr_ablation.json)

## Reproduce the research

The raw and processed data stay outside Git. Download the [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/) from PhysioNet, distributed under the [Open Data Commons Attribution License 1.0](https://opendatacommons.org/licenses/by/1-0/), then prepare the processed samples.

```sh
python -m pip install -r requirements-research.txt
python -c "import wfdb; wfdb.dl_database('mitdb', dl_dir='data/mitdb')"
python -m src.data
python -m pytest -q
python scripts/evaluate_continuous.py
python scripts/evaluate_quality.py
python scripts/evaluate_digitization.py
```

Training and per-run artifacts are under `src/` and `runs/`. Run `python -m src.experiments` to run missing experiments. The notebook-free pipeline keeps subjects separate across training, validation, and testing. MIT-BIH records 201 and 202 share a subject, so record 201 is used in validation and record 202 is excluded from the subject-disjoint benchmark.

## Repository layout

| Path | Contents |
| --- | --- |
| `app/` | FastAPI service, web workspace, accounts, reviews, and ingestion |
| `src/` | Data preparation, training, inference, and review policy |
| `models/` | ONNX checkpoints and selected-model metadata |
| `runs/` and `results/` | Experiment configurations, evaluations, and screenshots |
| `scripts/` and `tests/` | Reproduction, deployment staging, and verification |

## Deployment preparation

Import the repository root as a FastAPI project or run `python scripts/stage_vercel.py vercel-release` to prepare a serving-only directory for a CLI deployment. The root pins Python 3.12, and `requirements.txt` contains only inference and application dependencies. Set `ECG_DATABASE_URL` to a persistent PostgreSQL connection in Vercel for production accounts and reviews.

For a shared academic evaluation deployment without PostgreSQL, configure a random secret `ECG_EVALUATION_SESSION_KEY` in Vercel. Sign in with `admin` / `admin` to access analysis and exports. Registration, password changes and persistent review storage are unavailable in this mode. Use public or de-identified research recordings only. Remove the evaluation secret when enabling individual database-backed accounts.

## Course reports

| Phase | PDF | Editable Word document |
| --- | --- | --- |
| Phase 1 proposal | [PDF](docs/Phase1_Proposal.pdf) | [DOCX](docs/Phase1_Proposal.docx) |
| Phase 2 report | [PDF](docs/Phase2_Report.pdf) | [DOCX](docs/Phase2_Report.docx) |

## Presentation and demonstration

- [Project defense slides (PowerPoint)](docs/Heartbeat_Presentation.pptx)
- [Recorded live application walkthrough (WebM)](docs/Heartbeat_Demonstration.webm)
