# Tariff & Alert Logic Report (Person 3)

Reproduce: `python evaluate_alerts.py` then `python bootstrap_alerts.py`; tests: `python -m pytest -q`.
Needs next to it: `model.joblib`, `features.py`, `model_utils.py`, `train.csv`, `test.csv`, `reports/residuals.csv`.

## 1. Summary

- `tariff.json` / `tariff.py` reproduce the real 2025 bills of 47 of 50 meters within 2.8 EGP (mean error 0.25 EGP, rounding only).
- Two billing rules matter: tiers 3, 6, 7 re-price the **whole** consumption, so the bill **jumps** when a customer crosses 100 kWh (about +23 EGP), 650 kWh (about +360 EGP) and 1000 kWh (about +130 EGP, tier-7 price unverified). The alert messages use this.
- 3 meters (90220, 1316240, 2187599) are billed at a different rate (about 0.85 EGP/kWh at low use, about 1.68 above ~100 kWh). They are excluded from tier alerts and from the evaluation. Person 1 should say what they are.
- The alert works as a two-level warning, not as an accurate yes/no predictor. With the cutoffs 0.5 ("high") and 0.3 ("watch") the numbers are in section 4.
- **A trivial rule ("last month is already at 90% of the tier limit") is as good as the model-based probability** (section 4). Same conclusion as `model_report.md`: with one year of data the learned part adds little.

## 2. Tariff

| Version | Status | Prices EGP/kWh, tiers 1..7 |
|---|---|---|
| `2025` | derived from the billed cost column in `clean_full.csv` | 0.68, 0.78, 0.95, 1.55, 1.95, 2.10, 2.23 |
| `2026-04` | as reported by Youm7, 2026-04-04: tiers 1-6 as in 2025, tier 7 up to 2000 kWh (2.23), tier 8 above 2000 (2.58) | 0.68, 0.78, 0.95, 1.55, 1.95, 2.10, 2.23, 2.58 |
| `2026-08` (default) | as reported by Masrawy, 2026-08-01, for the Ministry of Electricity announcement of 2026-07-31 | 0.68, 0.87, 1.06, 1.74, 2.18, 2.35, 2.89 |

Tier limits (kWh): 50, 100, 200, 350, 650, 1000 (plus 2000 in `2026-04`). Same limits up to 1000 in all versions, so the **alert logic does not depend on the version**; only the EGP amounts in the message do.

Billing rules (from the 2025 data): tier 1, 2, 4, 5 = "slice" (only the kWh inside the tier at the tier price); tier 3, 6, 7 = "whole".

Not verified, to check before the final demo:
1. The 2026 prices come from a news site, not from the Ministry or the distribution company page (could not be opened/confirmed here).
2. The slice/whole rules for 2026 are assumed equal to 2025. One real 2026 bill settles it.
3. Tier-7 price and the 2000 kWh tier: no row above 1000 kWh in the data (max 883). The Youm7 (April) and Masrawy (August) reports disagree on whether a tier 8 / 2000 kWh limit exists.
4. Energy charge only. `Bill Amount` is on average 26 EGP higher than `Consumption Value (cost)` (fixed fees); not modelled.

## 3. Alert definition

For a customer with past readings and a target month:
- `current_tier` = tier of the last reading; `threshold_kwh` = upper limit of that tier.
- `probability` = P(next month's real kWh > threshold) = `prob_exceed(pred, threshold, rel_residuals)` (Person 2's helper).
- `level`: **high** if probability >= 0.50 (`will_cross = true`), **watch** if >= 0.30, else **ok**.
- Last tier of the chosen version: no alert. Fewer than 3 readings: prediction = last reading (agreed fallback), message says it is a rough estimate. No readings: message asks for one. Messages are in English.
- Mid-month alert: not possible, the data has one reading per month only.

## 4. Evaluation (Jun-Dec 2025, out-of-sample predictions, 304 rows, 44 meters, 63 real crossings = 21%)

Truth = real kWh > limit of last month's tier. Probability for each row uses a residual pool **without** that row's month (leave-one-month-out, the stricter version; leave-one-meter-out is in `reports/alert_pr_p_meter.csv` and is slightly better).

| Rule | Alerts | Precision | Recall | 95% CI precision | 95% CI recall |
|---|---|---|---|---|---|
| probability >= 0.5 (high) | 14 | 0.71 | 0.16 | 0.50-0.93 | 0.08-0.25 |
| probability >= 0.3 (high + watch) | 66 | 0.44 | 0.46 | 0.32-0.56 | 0.33-0.61 |
| point forecast > limit | 29 | 0.55 | 0.25 | | |
| last month >= 90% of limit (no model) | 53 | 0.55 | 0.46 | 0.42-0.69 | 0.33-0.59 |

(Intervals: bootstrap over meters, 2000 resamples; the 0.3 and 0.5 rows use the leave-one-month-out probabilities.)

Reading:
- A "high" alert is right about 7 times out of 10 but it fires rarely: it catches about 1 crossing in 6.
- "High + watch" catches about half of the crossings, but more than half of those alerts are false alarms.
- Calibration is acceptable: in the bins 0.3-0.4 and 0.5-0.6 the observed crossing rate (0.41, 0.67) is close to or above the stated probability; Brier score 0.147 vs 0.164 for always predicting the base rate (small gain).
- By season at cutoff 0.5: Jun-Sep precision 0.86, recall 0.12; Oct-Dec (falling) precision 0.57, recall 0.36. At cutoff 0.3 in Oct-Dec precision drops to 0.25. The residual bias changes with the season (see `model_report.md`, section 6), so numbers can move with another year.
- By limit: for the low limits (50 and 100 kWh) the alerts work better (cutoff 0.5: precision 0.86, recall 0.38) than for limits 200+ (precision 0.57, recall 0.09), only 48 rows vs 256.
- Cutoffs 0.5 / 0.3 were picked from this same table (highest precision with usable recall, and best F1). With 63 events they are indicative, not tuned on separate data.

## 5. For Person 4 and Person 5

- Call `predict.forecast_alert(last_kwh, target_month)`. Output keys as agreed: `predicted_kwh, current_tier, predicted_tier, will_cross, probability, message`. Extra keys: `level, threshold_kwh, expected_cost, cost_if_cross, fallback`.
- Call `predict.get_bundle()` once at start-up. `forecast_alert(..., tariff=load_tariff("2025"))` to use another tariff version.
- Version mismatch: `model.joblib` metadata says it was saved with scikit-learn **1.8.0**, but `model_report.md` says to pin 1.9.1. Loading with 1.9.1 works but gives a warning. Pin the same version as the file (or have Person 2 re-save) and make sure `requirements.txt` matches.
- Slides: say "early warning with two levels" rather than "predicts tier crossing"; show the honest precision/recall table and the simple-rule comparison.
- Show the percentage as approximate (the message rounds it to the nearest 10%).
