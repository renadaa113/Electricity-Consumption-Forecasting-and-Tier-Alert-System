"""FastAPI service: /health, /predict, /readings."""
import json
import logging
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from predict import forecast_alert, get_bundle

from .schemas import PredictRequest, PredictResponse, Reading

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
    get_bundle(os.getenv("MODEL_PATH", str(ROOT / "model.joblib")))
    yield


app = FastAPI(title="Tariff and Alert API", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    # Do not echo the input back: NaN / Infinity cannot be written as JSON.
    errors = [{"field": ".".join(str(p) for p in e["loc"]), "error": e["msg"]}
              for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": errors})


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    try:
        result = forecast_alert(req.last_kwh, req.target_month)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    try:
        append_log("predictions.jsonl", {"input": req.model_dump(), "output": result})
    except OSError:
        logger.exception("Could not write the prediction log")
    return result


@app.post("/readings", status_code=201)
def add_reading(reading: Reading):
    append_log("readings.jsonl", reading.model_dump(mode="json"))
    return {"status": "saved"}
