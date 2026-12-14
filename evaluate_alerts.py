"""
evaluate_alerts.py  (Person 3)

Precision / Recall of the tier-crossing alert, on the out-of-sample rolling-origin
predictions of the final model (reports/residuals.csv, Jun-Dec 2025).

Event definition (same as predict.py)
    threshold = upper limit of the tier of LAST month's kWh (lag_1)
    truth     = real kWh of the target month > threshold   (customer really crossed)
    alert     = P(kWh > threshold) >= cutoff

Honest probabilities: the residual pool saved in model.joblib contains the very rows we
evaluate. To avoid testing on the pool, for every row the probability uses a pool WITHOUT
  (a) the same meter  (leave-one-meter-out), or
  (b) the same month  (leave-one-month-out, stricter: the error bias changes by month).
Rows of the 3 meters that follow a different tariff (see alerts_report.md) are excluded.
Run:  python evaluate_alerts.py
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from model_utils import prob_exceed
from tariff import load_tariff, tier_limit, tier_of

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
REP = ROOT / "reports"
NON_RESIDENTIAL = {90220, 1316240, 2187599}      # bill = other rate, see report
CUTOFFS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
T = load_tariff("2025")          # limits are identical in 2025 and 2026; prices do not matter here


def build_table():
    res = pd.read_csv(REP / "residuals.csv", parse_dates=["month_date"])
    feats = pd.concat([pd.read_csv(ROOT / f, parse_dates=["month_date"]) for f in ("train.csv", "test.csv")])
    d = res.merge(feats[["meter_id", "month_date", "lag_1"]], on=["meter_id", "month_date"], how="left")
    assert d["lag_1"].notna().all()
    d = d[~d["meter_id"].isin(NON_RESIDENTIAL)].copy()
    d["cur_tier"] = d["lag_1"].apply(lambda k: tier_of(k, T))
    d = d[d["cur_tier"] < 7].copy()
    d["thr"] = d["cur_tier"].apply(lambda t: tier_limit(t, T))
    d["truth"] = d["kwh"] > d["thr"]
    pool_all = pd.read_csv(REP / "residuals.csv", parse_dates=["month_date"])
    for name, key in (("p_meter", "meter_id"), ("p_month", "month_date")):
        ps = []
        for _, r in d.iterrows():
            pool = pool_all.loc[pool_all[key] != r[key], "rel_residual"].to_numpy()
            ps.append(prob_exceed(r["pred"], r["thr"], pool))
        d[name] = ps
    return d


def prf(truth, alert):
    tp = int((truth & alert).sum()); fp = int((~truth & alert).sum()); fn = int((truth & ~alert).sum())
    prec = tp / (tp + fp) if tp + fp else np.nan
    rec = tp / (tp + fn) if tp + fn else np.nan
    f1 = 2 * prec * rec / (prec + rec) if tp else np.nan
    return {"alerts": tp + fp, "TP": tp, "FP": fp, "FN": fn, "precision": prec, "recall": rec, "F1": f1}


def table(d, col):
    rows = []
    for c in CUTOFFS:
        rows.append({"cutoff": c, **prf(d["truth"].to_numpy(), (d[col] >= c).to_numpy())})
    # reference rules
    rows.append({"cutoff": "point forecast > limit", **prf(d["truth"].to_numpy(), (d["pred"] > d["thr"]).to_numpy())})
    rows.append({"cutoff": "last month >= 90% of limit", **prf(d["truth"].to_numpy(), (d["lag_1"] >= 0.9 * d["thr"]).to_numpy())})
    return pd.DataFrame(rows)


def calibration(d, col):
    bins = pd.cut(d[col], [0, .1, .2, .3, .4, .5, .6, .7, .8, 1.0001], right=False)
    g = d.groupby(bins, observed=True).agg(n=("truth", "size"), mean_p=(col, "mean"), observed=("truth", "mean"))
    return g.round(3)


def main():
    d = build_table()
    d.to_csv(REP / "alert_eval_rows.csv", index=False)
    print(f"rows {len(d)}, meters {d.meter_id.nunique()}, crossing events {int(d.truth.sum())} "
          f"({d.truth.mean():.1%})")
    out = {}
    for col, label in (("p_meter", "leave-one-meter-out"), ("p_month", "leave-one-month-out")):
        t = table(d, col)
        t.round(3).to_csv(REP / f"alert_pr_{col}.csv", index=False)
        print(f"\n== Precision/Recall, pool = {label} (all rows) ==")
        print(t.round(2).to_string(index=False))
        out[col] = t
    print("\n== Calibration (p_meter) ==")
    print(calibration(d, "p_meter").to_string())
    print("\n== Calibration (p_month) ==")
    print(calibration(d, "p_month").to_string())
    d["season"] = np.where(d.month_date.dt.month <= 9, "Jun-Sep (rise)", "Oct-Dec (fall)")
    d["limit_group"] = np.where(d.thr <= 100, "limit 50/100 (tiers 1-2)", "limit 200+ (tiers 3-6)")
    for gcol in ("season", "limit_group"):
        print(f"\n== cutoff 0.5 and 0.3 by {gcol} (p_month) ==")
        rows = []
        for k, s in d.groupby(gcol):
            for c in (0.3, 0.5):
                rows.append({gcol: k, "cutoff": c, "rows": len(s), "events": int(s.truth.sum()),
                             **prf(s["truth"].to_numpy(), (s["p_month"] >= c).to_numpy())})
        r = pd.DataFrame(rows)
        r.round(3).to_csv(REP / f"alert_pr_by_{gcol}.csv", index=False)
        print(r.round(2).to_string(index=False))
    d["brier"] = (d["p_month"] - d["truth"].astype(float)) ** 2
    print("\nBrier score (p_month): %.3f ; always-base-rate: %.3f" % (d.brier.mean(), d.truth.mean() * (1 - d.truth.mean())))


if __name__ == "__main__":
    main()
