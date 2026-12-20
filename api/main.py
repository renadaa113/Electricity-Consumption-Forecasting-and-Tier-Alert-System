"""FastAPI service: /health, /predict, /readings, /metrics."""
import hashlib
import json
import logging
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from predict import forecast_alert, get_bundle

from . import db
from .history import next_month_after
from .interval import CONFIDENCE, prediction_range
from .metrics import LATENCY, MODEL_INFO, PREDICTED_KWH, PREDICTIONS, READINGS, REQUESTS
from .schemas import HistoryResponse, PredictRequest, PredictResponse, Reading

ROOT = Path(__file__).resolve().parent.parent
logger = logging.getLogger("api")


def append_log(filename: str, record: dict) -> None:
    log_dir = Path(os.getenv("LOG_DIR", ROOT / "logs"))
    log_dir.mkdir(parents=True, exist_ok=True)
    record = {"logged_at": datetime.now(timezone.utc).isoformat(), **record}
    with open(log_dir / filename, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the model once; the server refuses to start if it cannot be loaded.
    model_path = Path(os.getenv("MODEL_PATH", ROOT / "model.joblib"))
    get_bundle(str(model_path))
    # Short fingerprint of the model file, so every prediction says which model made it.
    app.state.model_version = hashlib.sha256(model_path.read_bytes()).hexdigest()[:8]
    MODEL_INFO.labels(app.state.model_version).set(1)
    db.init_db()
    yield


app = FastAPI(title="Tariff and Alert API", lifespan=lifespan)


@app.middleware("http")
async def track_requests(request: Request, call_next):
    """Count every request and measure how long it took (for Prometheus)."""
    if request.url.path == "/metrics":
        return await call_next(request)
    start = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        route = request.scope.get("route")
        endpoint = route.path if route else "unmatched"
        LATENCY.labels(endpoint).observe(time.perf_counter() - start)
        REQUESTS.labels(request.method, endpoint, str(status)).inc()


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    # Do not echo the input back: NaN / Infinity cannot be written as JSON.
    errors = [{"field": ".".join(str(p) for p in e["loc"]), "error": e["msg"]}
              for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": errors})


@app.get("/", include_in_schema=False)
def home():
    """The web page (web/index.html). It calls /predict and /readings on the same address."""
    return FileResponse(ROOT / "web" / "index.html")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/metrics", include_in_schema=False)
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest, request: Request):
    try:
        result = forecast_alert(req.last_kwh, req.target_month)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))

    # A range only makes sense when the model made the prediction (not the "same as last month" estimate).
    low = high = confidence = None
    if not result["fallback"] and result["predicted_kwh"] is not None:
        low, high = prediction_range(result["predicted_kwh"], get_bundle()["rel_residuals"])
        if low is not None:
            confidence = CONFIDENCE
    result["range_low_kwh"], result["range_high_kwh"], result["range_confidence"] = low, high, confidence

    PREDICTIONS.labels(level=result["level"], fallback=str(result["fallback"]).lower()).inc()
    if result["predicted_kwh"] is not None:
        PREDICTED_KWH.observe(result["predicted_kwh"])

    try:
        append_log("predictions.jsonl", {"input": req.model_dump(), "output": result})
    except OSError:
        logger.exception("Could not write the prediction log")
    try:
        db.save_prediction(req.meter_id, req.target_month, req.last_kwh, result,
                           request.app.state.model_version)
    except Exception:
        logger.exception("Could not save the prediction to the database")
    return result


@app.post("/readings", status_code=201)
def add_reading(reading: Reading):
    # readings.jsonl is the file scripts/retrain.py trains on.
    try:
        append_log("readings.jsonl", reading.model_dump(mode="json"))
    except OSError:
        logger.exception("Could not write the readings log")
    READINGS.inc()
    try:
        db.save_reading(reading.meter_id, reading.month_date, reading.kwh)
    except Exception:
        logger.exception("Could not save the reading to the database")
    return {"status": "saved"}


@app.get("/meters/{meter_id}/readings", response_model=HistoryResponse)
def meter_readings(meter_id: str, limit: int = Query(3, ge=1, le=24)):
    """Last saved monthly readings of a meter (oldest first), so the page can fill the form."""
    if not meter_id.strip() or len(meter_id) > 64:
        raise HTTPException(status_code=422, detail="Invalid meter id")
    try:
        rows = db.fetch_recent_readings(meter_id, limit)
    except Exception:
        logger.exception("Could not read the reading history")
        raise HTTPException(status_code=503, detail="Reading history is temporarily unavailable.")
    next_month = next_month_after(rows[-1]["month_date"]) if rows else None
    return {"meter_id": meter_id, "readings": rows, "next_month": next_month}
