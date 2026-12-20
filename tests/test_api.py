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


# ---- monitoring: database and Prometheus ----------------------------------

from sqlalchemy import text  # noqa: E402

from api import db  # noqa: E402


def _rows(sql):
    with db._engine.connect() as conn:
        return conn.execute(text(sql)).mappings().all()


def test_prediction_is_saved_in_database(client):
    client.post("/predict", json={"meter_id": "m1", "last_kwh": [90, 95, 98], "target_month": 1})
    rows = _rows("SELECT * FROM predictions")
    assert len(rows) == 1
    assert rows[0]["meter_id"] == "m1"
    assert rows[0]["level"] in {"ok", "watch", "high"}
    assert rows[0]["model_version"]


def test_reading_is_saved_in_database(client):
    client.post("/readings", json={"meter_id": "m1", "month_date": "2027-01-15", "kwh": 120})
    rows = _rows("SELECT * FROM readings")
    assert len(rows) == 1
    assert rows[0]["month_num"] == 1


def test_reading_is_matched_with_its_prediction(client):
    pred = client.post("/predict", json={"meter_id": "m1", "last_kwh": [90, 95, 98],
                                         "target_month": 1}).json()
    client.post("/readings", json={"meter_id": "m1", "month_date": "2027-01-01", "kwh": 120})
    rows = _rows("SELECT * FROM prediction_outcomes")
    assert len(rows) == 1
    assert rows[0]["actual_kwh"] == 120
    assert rows[0]["abs_error_kwh"] == pytest.approx(abs(120 - pred["predicted_kwh"]), abs=0.1)


def test_metrics_endpoint(client):
    client.post("/predict", json={"last_kwh": [90, 95, 98], "target_month": 1})
    text_out = client.get("/metrics").text
    assert "api_requests_total" in text_out
    assert "predictions_total" in text_out
    assert "predicted_kwh_bucket" in text_out
