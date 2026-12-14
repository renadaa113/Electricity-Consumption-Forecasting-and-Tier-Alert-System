import pytest
from fastapi.testclient import TestClient

from api.main import app


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("LOG_DIR", str(tmp_path))
    with TestClient(app) as c:
        yield c


@pytest.mark.parametrize("payload", [
    {"last_kwh": [90, -1, 98], "target_month": 1},
    {"last_kwh": [90, None, 98], "target_month": 1},
    {"last_kwh": ["abc"], "target_month": 1},
    {"last_kwh": [90, 95, 98], "target_month": 0},
    {"last_kwh": [90, 95, 98], "target_month": 13},
    {"last_kwh": [90, 95, 98]},
    {"target_month": 1},
    {"last_kwh": [90], "target_month": 1, "typo": 1},
])
def test_bad_input_is_rejected(client, payload):
    assert client.post("/predict", json=payload).status_code == 422


def test_nan_is_rejected(client):
    r = client.post("/predict", content='{"last_kwh": [NaN], "target_month": 1}',
                    headers={"Content-Type": "application/json"})
    assert r.status_code == 422
