import pytest
from fastapi.testclient import TestClient

from api.main import app


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("LOG_DIR", str(tmp_path))
    with TestClient(app) as c:
        yield c


def _save(client, meter, month_date, kwh):
    r = client.post("/readings", json={"meter_id": meter, "month_date": month_date, "kwh": kwh})
    assert r.status_code == 201


def test_history_is_empty_for_unknown_meter(client):
    body = client.get("/meters/77/readings").json()
    assert body["readings"] == []
    assert body["next_month"] is None


def test_history_returns_last_three_oldest_first(client):
    for month_date, kwh in [("2026-08-01", 80), ("2026-09-01", 90), ("2026-10-01", 100), ("2026-11-01", 110)]:
        _save(client, "m1", month_date, kwh)
    body = client.get("/meters/m1/readings?limit=3").json()
    assert [r["kwh"] for r in body["readings"]] == [90.0, 100.0, 110.0]
    assert body["next_month"] == 12


def test_history_next_month_wraps_to_january(client):
    _save(client, "m1", "2026-12-15", 120)
    assert client.get("/meters/m1/readings").json()["next_month"] == 1


def test_history_keeps_latest_value_for_same_month(client):
    _save(client, "m1", "2026-11-01", 110)
    _save(client, "m1", "2026-11-20", 111)
    readings = client.get("/meters/m1/readings").json()["readings"]
    assert [r["kwh"] for r in readings] == [111.0]


def test_history_does_not_mix_meters(client):
    _save(client, "m1", "2026-11-01", 110)
    _save(client, "m2", "2026-11-01", 50)
    assert [r["kwh"] for r in client.get("/meters/m2/readings").json()["readings"]] == [50.0]


@pytest.mark.parametrize("limit", [0, 25, -1])
def test_history_limit_is_validated(client, limit):
    assert client.get(f"/meters/m1/readings?limit={limit}").status_code == 422


def test_prediction_has_a_range(client):
    body = client.post("/predict", json={"last_kwh": [90, 95, 98], "target_month": 1}).json()
    assert body["range_low_kwh"] is not None and body["range_high_kwh"] is not None
    assert body["range_low_kwh"] <= body["range_high_kwh"]
    assert body["range_confidence"] == 0.8


def test_rough_estimate_has_no_range(client):
    body = client.post("/predict", json={"last_kwh": [40, 45], "target_month": 1}).json()
    assert body["fallback"] is True
    assert body["range_low_kwh"] is None and body["range_high_kwh"] is None
