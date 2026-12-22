"""Serving API for the ECG research workspace."""

import csv
import io
import json
import os
from functools import lru_cache
from math import gcd
from pathlib import Path
from time import perf_counter
from typing import Annotated

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, FiniteFloat, ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.formparsers import MultiPartParser
from scipy.signal import resample_poly

from app import accounts, cases, digitizer, model_catalog, wfdb_input
from src import data as ecg
from src.inference import Classifier, THRESHOLD_FACTOR, THRESHOLD_WINDOW_S
from src.review_policy import decide, quality_segments

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = Path(os.getenv("ECG_MODEL_DIR", ROOT / "models" / "final"))
MAX_SECONDS = 300
MAX_FILE = 2 * 1024 * 1024
REFERENCE_SECONDS = 120
MultiPartParser.spool_max_size = MAX_FILE + 8192
CLASS_LABELS = {
    "N": "Normal or bundle-branch-block beat",
    "S": "Supraventricular ectopic beat",
    "V": "Ventricular ectopic beat",
    "F": "Fusion of ventricular and normal beat",
}

app = FastAPI(title="ECG Classification Laboratory", version="4.0")
app.mount("/assets", StaticFiles(directory=ROOT / "app" / "static"), name="assets")
app.include_router(accounts.router)
app.include_router(cases.router)
classifier = Classifier(MODEL_DIR)


class Beat(BaseModel):
    signal: list[FiniteFloat] = Field(min_length=256, max_length=256)
    rr: list[Annotated[FiniteFloat, Field(gt=0, le=20)]] = Field(
        default=[1.0, 1.0, 1.0], min_length=3, max_length=3,
    )


class DigitizedSignal(BaseModel):
    signal: list[Annotated[FiniteFloat, Field(ge=-1, le=1)]] = Field(min_length=1800, max_length=10800)


@app.middleware("http")
async def response_policy(request: Request, call_next):
    if request.url.path.startswith("/api/") and not request.url.path.startswith("/api/account/"):
        try:
            user = await run_in_threadpool(accounts.signed_in_user, request)
        except HTTPException as exc:
            return JSONResponse({"detail": exc.detail}, status_code=exc.status_code,
                                headers={"Cache-Control": "no-store"})
        if user is None:
            return JSONResponse({"detail": "Sign in to access the workspace."}, status_code=401,
                                headers={"Cache-Control": "no-store"})
        request.state.user = user
    if request.url.path in {"/api/predict/record", "/api/predict/samples", "/api/predict/wfdb", "/api/digitize"} and request.method == "POST":
        length = request.headers.get("content-length", "")
        if not length.isdecimal():
            return JSONResponse({"detail": "Send the file with a known content length."}, status_code=411)
        if int(length) > MAX_FILE + 8192:
            return JSONResponse({"detail": "The file exceeds the 2 MiB limit."}, status_code=413)
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["X-Frame-Options"] = "DENY"
    if request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response


@lru_cache
def model_info():
    def metadata(name, default):
        path = MODEL_DIR / f"{name}.json"
        return json.loads(path.read_text()) if path.is_file() else default

    return {
        "name": metadata("selection", {}).get("selected_run", classifier.name),
        "runtime": classifier.runtime,
        "config": classifier.config,
        "test_metrics": metadata("metrics", None),
        "classes": CLASS_LABELS,
    }


@lru_cache
def research_info():
    summary = ROOT / "results" / "summary.csv"
    with summary.open(newline="", encoding="utf-8") as source:
        runs = list(csv.DictReader(source))
    history = MODEL_DIR / "history.json"
    ablation = ROOT / "results" / "rr_ablation.json"
    images = ROOT / "results" / "digitization_evaluation.json"
    integrity = ROOT / "results" / "quality_checks.json"
    return {"model": model_info(), "runs": runs, "history": json.loads(history.read_text()),
            "rr_ablation": json.loads(ablation.read_text()) if ablation.is_file() else None,
            "digitization": json.loads(images.read_text()) if images.is_file() else None,
            "sampling_hz": ecg.FS, "reference_records": ecg.TEST_RECORDS,
            "continuous": continuous_evaluation(),
            "quality_checks": json.loads(integrity.read_text()) if integrity.is_file() else None}


@lru_cache
def continuous_evaluation():
    path = ROOT / "results" / "continuous_evaluation.json"
    return json.loads(path.read_text()) if path.exists() else None


def resample(signal, fs):
    if fs == ecg.FS:
        return signal
    divisor = gcd(fs, ecg.FS)
    return resample_poly(signal, ecg.FS // divisor, fs // divisor)


def parse_signal(raw, fs=ecg.FS):
    try:
        source = io.StringIO(raw.decode("utf-8-sig"))
    except UnicodeError as exc:
        raise HTTPException(422, "Use a UTF-8 CSV or text file.") from exc
    values = []
    for number, row in enumerate(csv.reader(source), 1):
        if number == 1 and len(row) == 1 and row[0].strip().lower() in {"ecg", "signal", "amplitude"}:
            continue
        if len(row) != 1:
            raise HTTPException(422, f"Line {number} must contain exactly one sample.")
        try:
            value = float(row[0])
        except ValueError as exc:
            raise HTTPException(422, f"Line {number} contains an invalid sample.") from exc
        if not np.isfinite(value) or abs(value) > 1000:
            raise HTTPException(422, f"Line {number} must contain a finite value within ±1000.")
        values.append(value)
        if len(values) > fs * MAX_SECONDS:
            raise HTTPException(413, "Choose a recording of five minutes or less.")
    if len(values) < 5 * fs:
        raise HTTPException(422, "Provide at least five seconds of ECG at the selected sampling rate.")
    return np.asarray(values, dtype=np.float64)


def attach_reference(beats, expert, tolerance=36):
    """Match classified peaks to the nearest unused reference within 100 ms."""
    matches = []
    used = set()
    if expert:
        samples = np.asarray([point["sample"] for point in expert])
        for beat in beats:
            i = np.searchsorted(samples, beat["sample"])
            nearby = [j for j in (i - 1, i) if 0 <= j < len(samples) and j not in used]
            if not nearby:
                continue
            index = min(nearby, key=lambda j: abs(samples[j] - beat["sample"]))
            offset = int(beat["sample"] - samples[index])
            if abs(offset) <= tolerance:
                used.add(index)
                beat["reference"] = expert[index]["label"]
                beat["offset_ms"] = round(1000 * offset / ecg.FS, 1)
                matches.append(beat["label"] == beat["reference"])
    return {"matched": len(matches), "agree": sum(matches), "reference_beats": len(expert),
            "classified_without_match": len(beats) - len(matches), "reference_without_match": len(expert) - len(matches),
            "tolerance_ms": 100}


def analyze(signal, expert=None, start_s=0, *, model=model_catalog.DEFAULT, compare=None, source_hz=ecg.FS, lead=None):
    started = perf_counter()
    primary, comparator = model_catalog.select(model, compare, classifier)
    signal = resample(signal, source_hz)
    evaluation = continuous_evaluation() or {}
    policy = evaluation.get("models", {}).get(model, {}).get("policy")
    clean, peaks, beats = primary.analyze_signal(signal, compare_timing=True, comparator=comparator,
                                                temperature=policy["temperature"] if policy else None)
    quality = quality_segments(signal)
    duration = len(signal) / ecg.FS
    counts = dict.fromkeys(ecg.CLASSES, 0)
    for beat in beats:
        decide(beat, policy, quality)
        if beat["decision"] == "retained":
            counts[beat["label"]] += 1
        beat["rr"] = [round(value, 4) for value in beat["rr"]]
    baseline = signal - clean
    rr = np.diff(peaks) / ecg.FS
    interval = float(np.median(rr)) if rr.size else None
    response = {
        "sampling_hz": ecg.FS,
        "input_hz": source_hz,
        "lead": lead,
        "quality_intervals": quality,
        "start_s": start_s,
        "summary": {
            "duration_s": round(duration, 3), "beats": len(beats), "detected_peaks": len(peaks),
            "heart_rate_bpm": round(60 / interval, 1) if interval else None, "counts": counts,
            "unclassified_peaks": len(peaks) - len(beats),
            "withheld": sum(beat["decision"] == "withheld" for beat in beats),
        },
        "trace": {
            "samples": len(signal), "window_samples": ecg.BEFORE + ecg.AFTER,
            "before_samples": ecg.BEFORE, "after_samples": ecg.AFTER,
            "baseline_rms": round(float(np.sqrt(np.mean(baseline ** 2))), 4),
            "median_rr_ms": round(1000 * interval, 1) if interval else None,
            "signal_min": round(float(signal.min()), 4), "signal_max": round(float(signal.max()), 4),
            "unchanged_samples_fraction": round(float(np.mean(np.diff(signal) == 0)), 4),
            "peak_threshold_factor": THRESHOLD_FACTOR, "peak_threshold_window_s": THRESHOLD_WINDOW_S,
            "processing_ms": round(1000 * (perf_counter() - started)),
            "peak_samples": peaks.tolist(),
        },
        "model": {"name": model, "runtime": primary.runtime},
        "beats": beats, "signal": clean.round(4).tolist(), "raw": signal.round(4).tolist(),
    }
    if expert is not None:
        response["expert"] = expert
        response["comparison"] = attach_reference(beats, expert)
    if comparator is not None:
        response["model_comparison"] = {
            "name": compare,
            "label_disagreements": sum(beat["label"] != beat["comparison_model"]["label"] for beat in beats),
            "paired_beats": len(beats),
        }
    return response


@app.get("/health")
def health():
    return {"status": "ok", "model": model_info()["name"], "runtime": classifier.runtime}


app.get("/api/model")(model_info)
app.get("/api/research")(research_info)
app.get("/api/models", tags=["Checkpoints"])(model_catalog.catalog)


@app.post("/api/predict/beat")
def predict_beat(beat: Beat):
    if any(abs(sample) > 1000 for sample in beat.signal):
        raise HTTPException(422, "Samples must be within ±1000.")
    window = np.asarray(beat.signal, dtype=np.float32)
    window = (window - window.mean()) / (window.std() + 1e-6)
    probabilities = classifier.predict(window[None, :], np.asarray([beat.rr], dtype=np.float32))[0]
    return {
        "label": ecg.CLASSES[int(probabilities.argmax())],
        "probabilities": {label: round(float(p), 4) for label, p in zip(ecg.CLASSES, probabilities)},
    }


@app.post("/api/explain/beat", tags=["Model review"])
def explain_beat(beat: Beat, model: str = model_catalog.DEFAULT):
    selected, _ = model_catalog.select(model, None, classifier)
    window = np.asarray(beat.signal, dtype=np.float32)
    window = (window - window.mean()) / (window.std() + 1e-6)
    regions = [(a, min(a + 16, len(window))) for a in range(0, len(window), 16)]
    variants = np.stack([window.copy() for _ in range(len(regions) + 1)])
    for index, (a, b) in enumerate(regions, 1):
        variants[index, a:b] = 0
    rr = np.repeat(np.asarray([beat.rr], dtype=np.float32), len(variants), axis=0)
    logits = selected.logits(variants, rr)
    label = int(logits[0].argmax())
    return {"label": ecg.CLASSES[label], "window": window.round(5).tolist(), "r_peak_index": ecg.BEFORE,
            "regions": [{"start": a, "end": b, "logit_drop": float(logits[0, label] - logits[i, label])}
                        for i, (a, b) in enumerate(regions, 1)]}


@app.post("/api/predict/record")
async def predict_record(file: UploadFile = File(...), fs: int = Query(ecg.FS, ge=100, le=1000),
                         model: str = model_catalog.DEFAULT, compare: str | None = None):
    raw = await file.read(MAX_FILE + 1)
    if len(raw) > MAX_FILE:
        raise HTTPException(413, "The file exceeds the 2 MiB limit.")
    try:
        signal = await run_in_threadpool(parse_signal, raw, fs)
    except csv.Error as exc:
        raise HTTPException(422, "Use one numeric sample per CSV row.") from exc
    return await run_in_threadpool(analyze, signal, model=model, compare=compare, source_hz=fs)


@app.post("/api/predict/wfdb", tags=["ECG intake"])
async def predict_wfdb(header: UploadFile = File(...), data: UploadFile = File(...), lead: str = Form("MLII"),
                       model: str = model_catalog.DEFAULT, compare: str | None = None):
    manifest = await header.read(16_385)
    payload = await data.read(MAX_FILE + 1)
    if len(manifest) > 16_384 or len(manifest) + len(payload) > MAX_FILE:
        raise HTTPException(413, "The WFDB pair exceeds the upload limit.")
    try:
        signal, fs = await run_in_threadpool(wfdb_input.read_pair, manifest, payload, data.filename or "", lead)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return await run_in_threadpool(analyze, signal, model=model, compare=compare, source_hz=fs, lead=lead)


@app.post("/api/digitize", tags=["ECG intake"])
async def digitize_image(file: UploadFile = File(...), calibration: str = Form(...)):
    raw = await file.read(digitizer.MAX_IMAGE_BYTES + 1)
    if len(raw) > digitizer.MAX_IMAGE_BYTES:
        raise HTTPException(413, "The image exceeds 2 MiB.")
    try:
        settings = digitizer.Calibration.model_validate_json(calibration)
    except ValidationError as exc:
        raise HTTPException(422, "Set a valid crop, visible duration and dark-ink cutoff.") from exc
    try:
        return await run_in_threadpool(digitizer.digitize, raw, settings)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.post("/api/predict/samples", tags=["ECG intake"])
def predict_digitized(signal: DigitizedSignal, model: str = model_catalog.DEFAULT, compare: str | None = None):
    return analyze(np.asarray(signal.signal), model=model, compare=compare)


@app.get("/api/reference")
@app.get("/api/demo", include_in_schema=False)
def reference_records():
    return {"records": ecg.TEST_RECORDS, "available_seconds": REFERENCE_SECONDS,
            "sampling_hz": ecg.FS, "source": "MIT-BIH Arrhythmia Database, PhysioNet"}


@app.get("/api/reference/{record}")
@app.get("/api/demo/{record}", include_in_schema=False)
def reference(record: int, start_s: float = Query(0, ge=0, lt=REFERENCE_SECONDS),
              seconds: float = Query(30, ge=5, le=REFERENCE_SECONDS),
              model: str = model_catalog.DEFAULT, compare: str | None = None):
    if record not in ecg.TEST_RECORDS:
        raise HTTPException(404, "This recording is outside the held-out reference library.")
    first, stop = round(start_s * ecg.FS), round((start_s + seconds) * ecg.FS)
    if stop > REFERENCE_SECONDS * ecg.FS:
        raise HTTPException(422, "Choose a window within the first 120 seconds.")
    with np.load(ROOT / "app" / "reference.npz", allow_pickle=False) as library:
        signal = library[f"signal_{record}"][first:stop]
        points = library[f"reference_{record}"]
    expert = [{"sample": int(sample - first), "label": ecg.CLASSES[label]}
              for sample, label in points if first <= sample < stop]
    return {"record": record, **analyze(signal, expert, first / ecg.FS, model=model, compare=compare)}


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(ROOT / "app" / "static" / "index.html")
