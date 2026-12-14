import json

import pytest
from fastapi.testclient import TestClient

from api.main import app

KEYS = {"predicted_kwh", "current_tier", "predicted_tier", "will_cross", "probability", "message"}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("LOG_DIR", str(tmp_path))
    with TestClient(app) as c:
        yield c


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_predict_returns_agreed_keys(client):
    r = client.post("/predict", json={"last_kwh": [90, 95, 98], "target_month": 1})
    assert r.status_code == 200
    body = r.json()
    assert KEYS <= body.keys()
    assert body["fallback"] is False
    assert 0 <= body["probability"] <= 1


def test_new_customer_fallback(client):
    body = client.post("/predict", json={"last_kwh": [40, 45], "target_month": 1}).json()
    assert body["fallback"] is True
    assert body["predicted_kwh"] == 45


def test_no_history(client):
    r = client.post("/predict", json={"last_kwh": [], "target_month": 1})
    assert r.status_code == 200
    assert r.json()["predicted_kwh"] is None


def test_prediction_is_logged(client, tmp_path):
    client.post("/predict", json={"meter_id": "m1", "last_kwh": [90, 95, 98], "target_month": 1})
    line = (tmp_path / "predictions.jsonl").read_text(encoding="utf-8").splitlines()[0]
    assert json.loads(line)["input"]["meter_id"] == "m1"


def test_reading_is_saved(client, tmp_path):
    r = client.post("/readings", json={"meter_id": "m1", "month_date": "2026-11-15", "kwh": 120})
    assert r.status_code == 201
    saved = json.loads((tmp_path / "readings.jsonl").read_text(encoding="utf-8"))
    assert saved["month_date"] == "2026-11-01"
