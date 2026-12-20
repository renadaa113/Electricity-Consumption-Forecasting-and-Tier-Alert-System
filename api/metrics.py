"""Prometheus metrics shown on the live Grafana dashboard (scraped from /metrics)."""
from prometheus_client import Counter, Gauge, Histogram

REQUESTS = Counter("api_requests_total", "HTTP requests", ["method", "endpoint", "status"])
LATENCY = Histogram("api_request_duration_seconds", "Request time in seconds", ["endpoint"])
PREDICTIONS = Counter("predictions_total", "Predictions served", ["level", "fallback"])
PREDICTED_KWH = Histogram(
    "predicted_kwh", "Predicted next-month consumption (kWh)",
    buckets=(25, 50, 100, 150, 200, 300, 500, 750, 1000, 2000),
)
READINGS = Counter("readings_saved_total", "Actual readings received")
MODEL_INFO = Gauge("model_info", "Loaded model (value is always 1)", ["version"])
