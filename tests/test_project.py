"""Tests: patient separation, model shapes, beat extraction and the API."""

import io
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest
import torch
import wfdb

from src import data as ecg
from src import models
from src.inference import Classifier, beats_from_signal, detect_r_peaks


@pytest.fixture(scope="module")
def beats():
    return ecg.load()


def test_no_patient_appears_in_two_splits(beats):
    parts = ecg.split(beats, "inter")
    records = {name: set(beats["record"][parts[name]]) for name in ("train", "val", "test")}
    subjects = {
        name: {ecg.RECORD_TO_SUBJECT.get(record, record) for record in group}
        for name, group in records.items()
    }
    for first, second in combinations(subjects.values(), 2):
        assert first.isdisjoint(second)
    assert 201 in records["val"]
    assert records["test"] == set(ecg.DS2) - {202}


def test_every_class_is_present_in_training(beats):
    parts = ecg.split(beats, "inter")
    counts = np.bincount(beats["y"][parts["train"]], minlength=4)
    assert (counts > 100).all(), counts


@pytest.mark.parametrize("name", ["mlp", "cnn"])
def test_models_output_four_classes(name):
    model = models.build(name)
    out = model(torch.randn(5, 256), torch.ones(5, 3))
    assert out.shape == (5, 4)


def test_inference_windows_match_training_windows(beats):
    """The deployed pipeline must cut beats exactly as training did."""
    path = "data/mitdb/100"
    lead = wfdb.rdheader(path).sig_name.index("MLII")
    signal = wfdb.rdrecord(path, channels=[lead]).p_signal[:, 0]
    ann = wfdb.rdann(path, "atr")
    peaks = np.array([s for s, c in zip(ann.sample, ann.symbol) if c in ecg.AAMI])
    windows, rr, kept = beats_from_signal(signal, peaks=peaks)
    train_windows = beats["X"][beats["record"] == 100]
    np.testing.assert_allclose(windows[:50], train_windows[:50], atol=1e-4)
    np.testing.assert_allclose(rr[:50], beats["rr"][beats["record"] == 100][:50], atol=1e-4)


def test_detector_finds_beats_in_a_test_patient():
    path = "data/mitdb/100"
    lead = wfdb.rdheader(path).sig_name.index("MLII")
    signal = wfdb.rdrecord(path, channels=[lead], sampto=360 * 60).p_signal[:, 0]
    peaks, _ = detect_r_peaks(signal)
    assert 60 <= len(peaks) <= 90  # about 75 beats per minute in this record


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    from fastapi.testclient import TestClient

    from app.main import app

    with pytest.MonkeyPatch.context() as environment:
        environment.delenv("VERCEL", raising=False)
        environment.delenv("ECG_DATABASE_URL", raising=False)
        environment.setenv("ECG_ACCOUNT_DB", str(tmp_path_factory.mktemp("ecg-accounts") / "accounts.sqlite3"))
        with TestClient(app) as browser:
            response = browser.post("/api/account/register", headers={"X-ECG-Request": "1"},
                                    json={"username": "test-reviewer", "password": "review-fixture-only-123"})
            assert response.status_code == 201
            yield browser


def test_private_workspace_and_account_session(client):
    from fastapi.testclient import TestClient

    headers = {"X-ECG-Request": "1"}
    credentials = {"username": "isolated-reviewer", "password": "isolated-test-password"}
    with TestClient(client.app) as browser:
        assert browser.get("/api/reference").status_code == 401
        assert browser.post("/api/account/register", json=credentials).status_code == 403
        registration = browser.post("/api/account/register", json=credentials, headers=headers)
        assert registration.status_code == 201
        assert "HttpOnly" in registration.headers["set-cookie"]
        token = browser.cookies["ecg_session"]
        assert browser.get("/api/account/session").json()["username"] == credentials["username"]
        assert browser.get("/api/reference").status_code == 200
        assert browser.post("/api/account/logout", headers=headers).status_code == 204
        assert browser.get("/api/reference", headers={"Cookie": f"ecg_session={token}"}).status_code == 401
        assert browser.post("/api/account/login", json=credentials, headers=headers).status_code == 200
        assert browser.cookies["ecg_session"] != token


def test_api_health_and_model(client):
    assert client.get("/health").json()["status"] == "ok"
    info = client.get("/api/model").json()
    assert set(info["classes"]) == set(ecg.CLASSES)


def test_api_single_beat(client):
    beat = ecg.load()["X"][0].tolist()
    body = client.post("/api/predict/beat", json={"signal": beat}).json()
    assert body["label"] in ecg.CLASSES
    assert abs(sum(body["probabilities"].values()) - 1) < 1e-3


def test_api_rejects_wrong_beat_length(client):
    assert client.post("/api/predict/beat", json={"signal": [0.0] * 100}).status_code == 422


def test_api_record_upload(client):
    path = "data/mitdb/100"
    lead = wfdb.rdheader(path).sig_name.index("MLII")
    signal = wfdb.rdrecord(path, channels=[lead], sampto=360 * 20).p_signal[:, 0]
    csv = "\n".join(f"{v:.4f}" for v in signal).encode()
    response = client.post("/api/predict/record", files={"file": ("ecg.csv", io.BytesIO(csv))})
    assert response.status_code == 200
    body = response.json()
    assert body["summary"]["beats"] > 15
    assert len(body["signal"]) == len(signal)
    assert len(body["raw"]) == len(signal)
    assert body["trace"]["window_samples"] == 256
    assert all(len(beat["rr"]) == 3 for beat in body["beats"])
    assert all(set(beat["neutral_rr"]["probabilities"]) == set(ecg.CLASSES) for beat in body["beats"])


def test_upload_rejects_invalid_sample_without_shifting_timestamps(client):
    payload = "\n".join(["0.1"] * 1800 + ["NaN"])
    response = client.post("/api/predict/record", files={"file": ("ecg.csv", payload)})
    assert response.status_code == 422
    assert "Line 1801" in response.json()["detail"]


def test_reference_window_and_agreement(client):
    response = client.get("/api/reference/233?start_s=90&seconds=30")
    assert response.status_code == 200
    body = response.json()
    assert body["start_s"] == 90
    assert body["comparison"]["classified_without_match"] + body["comparison"]["matched"] == len(body["beats"])
    assert body["comparison"]["reference_without_match"] + body["comparison"]["matched"] == len(body["expert"])
    assert client.get("/api/reference/233?start_s=91&seconds=30").status_code == 422
    assert client.get("/api/reference/202").status_code == 404


def test_serving_model_matches_pytorch_checkpoint(beats):
    import json
    from pathlib import Path

    directory = Path("models/final")
    config = json.loads((directory / "config.json").read_text())
    model = models.build(config["model"], **config)
    model.load_state_dict(torch.load(directory / "best.pt", weights_only=True))
    model.eval()
    indices = np.concatenate([np.flatnonzero(beats["y"] == label)[:32] for label in range(4)])
    windows, rr = beats["X"][indices], beats["rr"][indices]
    with torch.inference_mode():
        expected = model(torch.from_numpy(windows), torch.from_numpy(rr)).softmax(1).numpy()
    serving = Classifier(directory)
    assert serving.runtime == "ONNX Runtime"
    np.testing.assert_allclose(serving.predict(windows, rr), expected, atol=2e-6, rtol=1e-5)


def test_api_demo_only_serves_unseen_patients(client):
    assert client.get("/api/demo/101").status_code == 404  # a training patient
    assert client.get("/api/demo/202").status_code == 404  # same subject as validation record 201
    assert client.get("/api/demo").json()["records"] == ecg.TEST_RECORDS
    assert client.get("/api/demo/213?seconds=10").status_code == 200


def test_digitized_strip_preserves_waveform_and_can_be_compared(client):
    source = Path("app/static/example-strip.png").read_bytes()
    response = client.post("/api/digitize", files={"file": ("strip.png", source)},
                           data={"calibration": '{"seconds":10}'})
    payload = response.raise_for_status().json()
    assert payload["quality"]["coverage"] > .98
    assert len(payload["signal"]) == 3600
    with np.load("app/reference.npz") as data:
        assert np.corrcoef(payload["signal"], data["signal_233"][:3600])[0, 1] > .97
    result = client.post("/api/predict/samples?model=rr_branch&compare=no_rr_features",
                         json={"signal": payload["signal"]}).raise_for_status().json()
    assert result["model"]["name"] == "rr_branch"
    assert result["model_comparison"]["paired_beats"] == len(result["beats"]) > 0
    assert all("comparison_model" in beat for beat in result["beats"])
    assert len(client.get("/api/models").raise_for_status().json()) == 4


def test_digitizer_rejects_unreadable_image(client):
    response = client.post("/api/digitize", files={"file": ("strip.png", b"unreadable")},
                           data={"calibration": '{"seconds":10}'})
    assert response.status_code == 422


def test_saved_review_access_and_activity(client):
    from fastapi.testclient import TestClient

    headers = {"X-ECG-Request": "1"}
    body = {"title": "ECG review", "source": "image", "model": "batch_512",
            "beats": 20, "flagged": 5, "reviewed": 3}
    entry = client.post("/api/cases", headers=headers, json=body).raise_for_status().json()
    url = "/api/cases/" + entry["id"]
    client.patch(url, headers=headers, json={"state": "closed", "notes": "Reviewed"}).raise_for_status()
    saved = client.get(url).raise_for_status().json()
    assert saved["state"] == "closed" and len(saved["events"]) == 2
    with TestClient(client.app) as other:
        other.post("/api/account/register", headers=headers, json={
            "username": "different-owner", "password": "different-owner-password-123",
        }).raise_for_status()
        assert other.get(url).status_code == 404
        assert other.get("/api/cases").json() == []


def test_wfdb_212_and_subject_scoped_reporting(client):
    original = wfdb.rdrecord("data/mitdb/100", sampto=3600, channels=[0]).p_signal[:,0]
    from app.wfdb_input import read_pair
    header = Path("data/mitdb/100.hea").read_text().splitlines()
    fields = header[0].split()
    fields[3] = "3600"
    text = "\n".join([" ".join(fields), *header[1:3]]).encode("ascii")
    payload = Path("data/mitdb/100.dat").read_bytes()[:10800]
    signal, fs = read_pair(text, payload, "100.dat", "MLII")
    np.testing.assert_allclose(signal, original, atol=1e-10)
    result = client.post("/api/predict/wfdb", files={"header":("100.hea",text),"data":("100.dat",payload)})
    assert result.raise_for_status().json()["lead"] == "MLII"
    assert fs == 360
    request = {"X-ECG-Request":"1"}
    subject = client.post("/api/cases/subjects", headers=request, json={"code":"ECG-100"}).raise_for_status().json()
    created = client.post("/api/cases", headers=request, json={"title":"Review 100", "source":"wfdb",
        "beats":10,"flagged":1,"reviewed":2,"model":"batch_512","subject_id":subject["id"]}).raise_for_status().json()
    route = "/api/cases/" + created["id"]
    assert client.get(route).raise_for_status().json()["subject_code"] == "ECG-100"
    assert client.delete(route, headers=request).status_code == 204
    assert client.get(route).status_code == 404


def test_quality_gate_calibration_and_attribution(client):
    from src.review_policy import quality_segments
    rng = np.random.default_rng(3)
    degraded = np.r_[np.zeros(720), rng.normal(0, 1, 720)]
    assert [interval["reason"] for interval in quality_segments(degraded)] == ["flatline","high-frequency variation"]
    result = client.get("/api/reference/233?seconds=10").raise_for_status().json()
    assert result["summary"]["withheld"] > 0
    beat = result["beats"][0]
    assert abs(sum(beat["calibrated_probabilities"].values()) - 1) < .001
    signal = result["signal"][beat["sample"]-90:beat["sample"]+166]
    evidence = client.post("/api/explain/beat", json={"signal":signal,"rr":beat["rr"]}).raise_for_status().json()
    assert len(evidence["window"]) == 256 and len(evidence["regions"]) == 16
    assert any(abs(region["logit_drop"]) > 0 for region in evidence["regions"])
