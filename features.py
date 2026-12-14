"""
features.py

Single source of truth for feature engineering.
Import this module in BOTH training code and the API, never copy the logic.

Expected input columns (see data_contract.md):
    meter_id   : meter identifier
    month_date : first day of the month (datetime64)
    kwh        : consumption of that month
    is_valid   : True if the row is trusted (optional)
"""

import pandas as pd

FEATURE_COLS = ["lag_1", "lag_2", "lag_3", "rolling_mean_3", "month"]
TARGET_COL = "kwh"
N_LAGS = 3


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build lag / rolling / month features for a full table (training use).

    Features are computed on the FULL table first, then bad rows are
    filtered later. Rows flagged is_valid == False are blanked out inside
    the lags so a bad month never leaks into the next month's features.
    """
    df = df.sort_values(["meter_id", "month_date"]).reset_index(drop=True).copy()

    if "is_valid" in df.columns:
        df["kwh_clean"] = df[TARGET_COL].where(df["is_valid"])
    else:
        df["kwh_clean"] = df[TARGET_COL]

    g = df.groupby("meter_id")["kwh_clean"]

    for k in range(1, N_LAGS + 1):
        df[f"lag_{k}"] = g.shift(k)

    # shift(1) first so the rolling mean never sees the current month
    df["rolling_mean_3"] = g.transform(lambda s: s.shift(1).rolling(N_LAGS).mean())

    df["month"] = df["month_date"].dt.month
    return df


def make_training_set(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only trusted rows that have complete features."""
    out = build_features(df)
    if "is_valid" in out.columns:
        out = out[out["is_valid"]]
    return out.dropna(subset=FEATURE_COLS).copy()


def time_split(df: pd.DataFrame, split_date: str = "2025-10-01"):
    """Chronological split: rows before split_date -> train, the rest -> test."""
    train = df[df["month_date"] < split_date].copy()
    test = df[df["month_date"] >= split_date].copy()
    return train, test


def features_for_new_customer(last_kwh, target_month: int) -> pd.DataFrame:
    """Build ONE feature row for the API (prediction time).

    last_kwh     : list of past monthly readings in chronological order
                   (oldest first, most recent last). Needs at least 3 values.
    target_month : month number (1-12) of the month we want to predict.

    Returns a 1-row DataFrame with exactly FEATURE_COLS, same names and
    meaning as in training.
    """
    values = list(last_kwh)

    if len(values) < N_LAGS:
        raise ValueError(f"Need at least {N_LAGS} monthly readings, got {len(values)}")
    if not 1 <= int(target_month) <= 12:
        raise ValueError("target_month must be between 1 and 12")
    if any(v is None or v < 0 for v in values):
        raise ValueError("Readings must be non-negative numbers")

    recent = values[-N_LAGS:]  # last 3 months only
    row = {
        "lag_1": recent[-1],
        "lag_2": recent[-2],
        "lag_3": recent[-3],
        "rolling_mean_3": sum(recent) / N_LAGS,
        "month": int(target_month),
    }
    return pd.DataFrame([row], columns=FEATURE_COLS)
