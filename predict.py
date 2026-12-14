"""
predict.py  (Person 3)

One entry point for the API (Person 4):
    forecast_alert(last_kwh, target_month) -> dict

Agreed output keys (do not rename):
    predicted_kwh, current_tier, predicted_tier, will_cross, probability, message
Extra keys (safe to ignore or to show in the app):
    level, threshold_kwh, expected_cost, cost_if_cross, fallback

Definitions
    current_tier   : tier of the LAST actual reading (the tier the customer is in now).
    threshold_kwh  : upper limit of current_tier (the line the customer must not pass).
    probability    : P(next month's real kWh > threshold_kwh), from
                     model_utils.prob_exceed(pred, threshold, bundle["rel_residuals"]).
    will_cross     : probability >= P_ALERT.
    level          : "high" (>= P_ALERT) / "watch" (>= P_WATCH) / "ok".
"""
import warnings

from features import features_for_new_customer
from model_utils import load_bundle, predict_kwh, prob_exceed
from tariff import bill, crossing_jump, load_tariff, price_of, tier_limit, tier_of

# Cut-offs chosen from evaluate_alerts.py (see alerts_report.md, section 3).
P_ALERT = 0.50
P_WATCH = 0.30

_BUNDLE = None


def get_bundle(path="model.joblib"):
    """Load the model once (call at API start-up)."""
    global _BUNDLE
    if _BUNDLE is None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _BUNDLE = load_bundle(path)
    return _BUNDLE


def _pct(p):
    """Probability as text rounded to the nearest 10% (the model is not calibrated finely)."""
    return f"{int(round(p * 10) * 10)}%"


def build_message(level, pred, p, cur_tier, thr, next_tier, jump, new_price, old_price,
                  exp_cost, fallback):
    """English alert text. Short, with one concrete action."""
    pred_i = int(round(pred))
    if next_tier is None:
        msg = (f"Your expected consumption next month is about {pred_i} kWh, and you are already in the "
               f"highest tier. Expected bill: about {int(round(exp_cost))} EGP.")
    elif level == "high":
        gap = max(int(round(pred - thr)), 1)
        msg = (f"Warning: your expected consumption next month is about {pred_i} kWh, with about "
               f"{_pct(p)} chance of passing the limit of tier {cur_tier} ({thr} kWh). "
               f"In tier {next_tier} the price per kWh is {new_price:.2f} EGP instead of {old_price:.2f}"
               + (f", and your bill may rise by about {int(round(jump))} EGP." if jump >= 10 else ".")
               + f" Try to use about {gap} kWh less to stay in your tier.")
    elif level == "watch":
        room = int(round(thr - pred))
        close = (f"only about {room} kWh left before the limit" if room > 0
                 else "which is at or slightly above the limit")
        msg = (f"Heads up: your expected consumption next month is about {pred_i} kWh, close to the limit of "
               f"tier {cur_tier} ({thr} kWh), {close}. Keep an eye on your usage to avoid moving to tier {next_tier}.")
    else:
        room = max(int(round(thr - pred)), 0)
        msg = (f"Your expected consumption next month is about {pred_i} kWh, within tier {cur_tier} "
               f"(about {room} kWh left before the limit). Expected bill: about {int(round(exp_cost))} EGP.")
    if fallback:
        msg += " (Rough estimate: fewer than 3 past monthly readings. It gets more accurate with each new month.)"
    return msg


def forecast_alert(last_kwh, target_month, bundle=None, tariff=None,
                   p_alert=P_ALERT, p_watch=P_WATCH):
    bundle = bundle or get_bundle()
    tariff = tariff or load_tariff()
    values = list(last_kwh or [])

    if not values:
        return {"predicted_kwh": None, "current_tier": None, "predicted_tier": None,
                "will_cross": False, "probability": None, "level": "unknown",
                "threshold_kwh": None, "expected_cost": None, "cost_if_cross": None,
                "fallback": True,
                "message": "Not enough past readings to forecast next month. Please add at least one monthly reading."}

    # Prediction. <3 readings -> baseline "same as last month" (agreed fallback).
    fallback = len(values) < 3
    if fallback:
        if not 1 <= int(target_month) <= 12:
            raise ValueError("target_month must be between 1 and 12")
        if any(v is None or v < 0 for v in values):
            raise ValueError("Readings must be non-negative numbers")
        pred = float(values[-1])
    else:
        pred = float(predict_kwh(bundle, features_for_new_customer(values, target_month))[0])

    cur_tier = tier_of(values[-1], tariff)
    pred_tier = tier_of(pred, tariff)
    thr = tier_limit(cur_tier, tariff)               # None in tier 7
    if thr is None:
        p = 0.0
        next_tier, jump, new_price, old_price = None, 0.0, None, price_of(cur_tier, tariff)
    else:
        p = prob_exceed(pred, thr, bundle["rel_residuals"])
        next_tier = cur_tier + 1
        jump = crossing_jump(cur_tier, tariff)
        new_price, old_price = price_of(next_tier, tariff), price_of(cur_tier, tariff)

    level = "high" if p >= p_alert else "watch" if p >= p_watch else "ok"
    exp_cost = bill(pred, tariff)
    cost_if_cross = bill(thr + 1, tariff) if thr is not None else None

    return {
        "predicted_kwh": round(pred, 1),
        "current_tier": cur_tier,
        "predicted_tier": pred_tier,
        "will_cross": bool(level == "high"),
        "probability": round(p, 3),
        "message": build_message(level, pred, p, cur_tier, thr, next_tier, jump,
                                 new_price, old_price, exp_cost, fallback),
        "level": level,
        "threshold_kwh": thr,
        "expected_cost": round(exp_cost, 1),
        "cost_if_cross": None if cost_if_cross is None else round(cost_if_cross, 1),
        "fallback": fallback,
    }


if __name__ == "__main__":
    import json
    demos = [([90, 95, 98], 1), ([60, 80, 100], 1), ([150, 160, 150], 1), ([40, 45], 1), ([300, 320, 310], 1)]
    for hist, m in demos:
        print(hist, "->", json.dumps(forecast_alert(hist, m), ensure_ascii=False, indent=1))
