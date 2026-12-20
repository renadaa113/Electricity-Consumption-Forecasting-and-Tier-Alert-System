"""Monitoring database: stores every prediction and every actual reading.

DATABASE_URL decides where the data goes:
  - not set  -> a SQLite file next to the logs (local runs and tests)
  - set      -> e.g. PostgreSQL in docker-compose (this is what Grafana reads)
"""
import json
import os
from datetime import date, datetime, timezone
from pathlib import Path

from .history import latest_per_month
from sqlalchemy import (Boolean, Column, Date, DateTime, Float, Integer, MetaData,
                        String, Table, Text, create_engine, insert, inspect, text)

ROOT = Path(__file__).resolve().parent.parent
metadata = MetaData()

predictions = Table(
    "predictions", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("created_at", DateTime(timezone=True), nullable=False, index=True),
    Column("meter_id", String(64), index=True),
    Column("target_month", Integer, nullable=False),
    Column("n_readings", Integer, nullable=False),
    Column("last_kwh", Text, nullable=False),
    Column("predicted_kwh", Float),
    Column("current_tier", Integer),
    Column("predicted_tier", Integer),
    Column("probability", Float),
    Column("level", String(16), nullable=False),
    Column("will_cross", Boolean, nullable=False),
    Column("threshold_kwh", Float),
    Column("expected_cost", Float),
    Column("range_low_kwh", Float),
    Column("range_high_kwh", Float),
    Column("fallback", Boolean, nullable=False),
    Column("model_version", String(16)),
)

readings = Table(
    "readings", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("created_at", DateTime(timezone=True), nullable=False, index=True),
    Column("meter_id", String(64), nullable=False, index=True),
    Column("month_date", Date, nullable=False),
    Column("month_num", Integer, nullable=False),
    Column("kwh", Float, nullable=False),
)

# Each actual reading is matched with the LAST prediction made for the same meter and
# the same month number before that reading arrived.
OUTCOMES_VIEW = """
CREATE VIEW prediction_outcomes AS
SELECT * FROM (
    SELECT
        p.id AS prediction_id,
        r.id AS reading_id,
        p.meter_id AS meter_id,
        p.created_at AS predicted_at,
        r.created_at AS reading_at,
        p.model_version AS model_version,
        p.target_month AS target_month,
        p.fallback AS fallback,
        p.level AS level,
        p.probability AS probability,
        p.threshold_kwh AS threshold_kwh,
        p.predicted_kwh AS predicted_kwh,
        p.range_low_kwh AS range_low_kwh,
        p.range_high_kwh AS range_high_kwh,
        r.kwh AS actual_kwh,
        r.kwh - p.predicted_kwh AS error_kwh,
        ABS(r.kwh - p.predicted_kwh) AS abs_error_kwh,
        CASE WHEN p.range_low_kwh IS NULL OR p.range_high_kwh IS NULL THEN NULL
             WHEN r.kwh BETWEEN p.range_low_kwh AND p.range_high_kwh THEN 1 ELSE 0 END AS within_range,
        CASE WHEN p.will_cross THEN 1 ELSE 0 END AS alerted,
        CASE WHEN p.threshold_kwh IS NULL THEN NULL
             WHEN r.kwh > p.threshold_kwh THEN 1 ELSE 0 END AS crossed,
        ROW_NUMBER() OVER (PARTITION BY r.id ORDER BY p.created_at DESC) AS rn
    FROM readings r
    JOIN predictions p
      ON p.meter_id = r.meter_id
     AND p.target_month = r.month_num
     AND p.created_at <= r.created_at
    WHERE p.predicted_kwh IS NOT NULL
) t
WHERE rn = 1
"""

_engine = None


def database_url() -> str:
    """The database address from DATABASE_URL (Neon / Render style), or a local SQLite file."""
    url = os.getenv("DATABASE_URL")
    if url and url.startswith(("postgres://", "postgresql://")):
        # Neon gives postgresql://... ; SQLAlchemy needs to be told to use the psycopg driver
        url = "postgresql+psycopg://" + url.split("://", 1)[1]
    if not url:
        log_dir = Path(os.getenv("LOG_DIR", ROOT / "logs"))
        log_dir.mkdir(parents=True, exist_ok=True)
        url = f"sqlite:///{(log_dir / 'monitoring.db').as_posix()}"
    return url


def _add_missing_columns() -> None:
    """Tables made by an older version of the app get the new columns added."""
    have = {c["name"] for c in inspect(_engine).get_columns("predictions")}
    for col in ("range_low_kwh", "range_high_kwh"):
        if col not in have:
            with _engine.begin() as conn:
                conn.execute(text(f"ALTER TABLE predictions ADD COLUMN {col} FLOAT"))


def init_db() -> None:
    """Connect, create the tables and (re)create the view. Called once at start-up."""
    global _engine
    url = database_url()
    if url.startswith("sqlite"):
        kwargs = {"connect_args": {"check_same_thread": False}}
    else:
        kwargs = {"pool_pre_ping": True, "pool_recycle": 240}   # Neon sleeps when idle
    if _engine is not None:
        _engine.dispose()
    _engine = create_engine(url, **kwargs)
    metadata.create_all(_engine)
    _add_missing_columns()
    with _engine.begin() as conn:
        conn.execute(text("DROP VIEW IF EXISTS prediction_outcomes"))
        conn.execute(text(OUTCOMES_VIEW))


def save_prediction(meter_id, target_month, last_kwh, result, model_version) -> None:
    with _engine.begin() as conn:
        conn.execute(insert(predictions).values(
            created_at=datetime.now(timezone.utc),
            meter_id=meter_id,
            target_month=target_month,
            n_readings=len(last_kwh),
            last_kwh=json.dumps(last_kwh),
            predicted_kwh=result["predicted_kwh"],
            current_tier=result["current_tier"],
            predicted_tier=result["predicted_tier"],
            probability=result["probability"],
            level=result["level"],
            will_cross=bool(result["will_cross"]),
            threshold_kwh=result["threshold_kwh"],
            expected_cost=result["expected_cost"],
            range_low_kwh=result.get("range_low_kwh"),
            range_high_kwh=result.get("range_high_kwh"),
            fallback=bool(result["fallback"]),
            model_version=model_version,
        ))


def save_reading(meter_id: str, month_date: date, kwh: float) -> None:
    with _engine.begin() as conn:
        conn.execute(insert(readings).values(
            created_at=datetime.now(timezone.utc),
            meter_id=meter_id,
            month_date=month_date,
            month_num=month_date.month,
            kwh=kwh,
        ))


def fetch_recent_readings(meter_id: str, limit: int = 3) -> list[dict]:
    """The last `limit` monthly readings of one meter, oldest first."""
    sql = text("SELECT month_date, kwh FROM readings WHERE meter_id = :m "
               "ORDER BY month_date DESC, created_at DESC LIMIT 200")
    with _engine.connect() as conn:
        rows = conn.execute(sql, {"m": meter_id}).all()
    return latest_per_month(rows, limit)
