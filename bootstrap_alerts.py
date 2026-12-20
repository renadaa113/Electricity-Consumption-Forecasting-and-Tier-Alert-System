"""Meter-level bootstrap CI for alert precision/recall (needs reports/alert_eval_rows.csv from evaluate_alerts.py)."""
import numpy as np, pandas as pd
d = pd.read_csv("reports/alert_eval_rows.csv")
rng = np.random.default_rng(42)
meters = d.meter_id.unique()
groups = {m: g for m, g in d.groupby("meter_id")}
rules = {"p>=0.5": lambda g: g.p_month >= .5, "p>=0.3": lambda g: g.p_month >= .3,
         "last month >= 90% of limit": lambda g: g.lag_1 >= .9 * g.thr}
rows = []
for name, f in rules.items():
    P, R = [], []
    for _ in range(2000):
        s = pd.concat([groups[m] for m in rng.choice(meters, len(meters))])
        a, t = f(s), s.truth
        tp = (a & t).sum()
        if a.sum(): P.append(tp / a.sum())
        if t.sum(): R.append(tp / t.sum())
    rows.append({"rule": name, "precision_95CI": f"{np.percentile(P,2.5):.2f}-{np.percentile(P,97.5):.2f}",
                 "recall_95CI": f"{np.percentile(R,2.5):.2f}-{np.percentile(R,97.5):.2f}"})
out = pd.DataFrame(rows); print(out.to_string(index=False)); out.to_csv("reports/alert_bootstrap_ci.csv", index=False)

