"""
Monthly retraining.

    python scripts/retrain.py             -> writes model_candidate.joblib
    python scripts/retrain.py --promote   -> also replaces model.joblib (old one is backed up)
"""
import argparse
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from features import TARGET_COL, make_training_set  # noqa: E402
from model_utils import load_bundle, relative_residuals  # noqa: E402

COLS = ["meter_id", "month_date", "kwh"]


def load_data(data_path: Path, readings_path: Path) -> pd.DataFrame:
    df = pd.read_csv(data_path)
    missing = set(COLS) - set(df.columns)
    if missing:
        raise SystemExit(f"{data_path.name} is missing columns: {sorted(missing)}")
    df["month_date"] = pd.to_datetime(df["month_date"])

    if readings_path.exists():
        lines = readings_path.read_text(encoding="utf-8").splitlines()
        new = pd.DataFrame([json.loads(x) for x in lines if x.strip()])
        if not new.empty:
            new["month_date"] = pd.to_datetime(new["month_date"])
            new["is_valid"] = True
            df = pd.concat([df, new.drop(columns="logged_at")], ignore_index=True)

    df["meter_id"] = df["meter_id"].astype(str)
    if "is_valid" in df.columns:
        df["is_valid"] = df["is_valid"].fillna(True).astype(bool)
    # The newest value wins when a month was sent twice.
    return df.drop_duplicates(["meter_id", "month_date"], keep="last")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=ROOT / "clean_full__3_.csv")
    p.add_argument("--readings", type=Path, default=ROOT / "logs" / "readings.jsonl")
    p.add_argument("--holdout-months", type=int, default=2)
    p.add_argument("--promote", action="store_true")
    args = p.parse_args()

    bundle = load_bundle(ROOT / "model.joblib")
    cols = bundle["feature_cols"]
    data = make_training_set(load_data(args.data, args.readings))

    months = sorted(data["month_date"].unique())
    if len(months) <= args.holdout_months:
        raise SystemExit("Not enough months of data to hold some out.")
    split = months[-args.holdout_months]
    train, test = data[data["month_date"] < split], data[data["month_date"] >= split]

    candidate = clone(bundle["model"]).fit(train[cols], train[TARGET_COL])
    pred = candidate.predict(test[cols])
    mae = float(np.mean(np.abs(test[TARGET_COL] - pred)))
    naive_mae = float(np.mean(np.abs(test[TARGET_COL] - test["lag_1"])))
    current_mae = float(np.mean(np.abs(test[TARGET_COL] - bundle["model"].predict(test[cols]))))
    print(f"MAE  candidate={mae:.2f}  last-month baseline={naive_mae:.2f}  "
          f"current={current_mae:.2f} (current may have seen these months)")

    new_bundle = {
        **bundle,
        "model": clone(bundle["model"]).fit(data[cols], data[TARGET_COL]),
        "rel_residuals": relative_residuals(test[TARGET_COL], pred),
    }
    out = ROOT / "model_candidate.joblib"
    joblib.dump(new_bundle, out)
    print(f"Saved {out.name}")

    if args.promote:
        if mae > naive_mae:
            raise SystemExit("Not promoted: the candidate is worse than the baseline.")
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        shutil.copy(ROOT / "model.joblib", ROOT / f"model_backup_{stamp}.joblib")
        shutil.move(out, ROOT / "model.joblib")
        print("Promoted. Restart the API to load the new model.")


if __name__ == "__main__":
    main()
