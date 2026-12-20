import pytest
from fastapi.testclient import TestClient

from api.main import app


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("LOG_DIR", str(tmp_path))
    with TestClient(app) as c:
        yield c


def test_home_page_is_served(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]
    assert "Check Your Electricity Forecast" in r.text


def test_page_calls_existing_endpoints(client):
    html = client.get("/").text
    assert 'const API_URL = "/predict"' in html
    assert 'const READINGS_URL = "/readings"' in html
    assert 'const METERS_URL = "/meters"' in html


def test_page_has_the_forecast_chart(client):
    html = client.get("/").text
    assert 'id="chart"' in html
    assert "function buildChartSvg(" in html
