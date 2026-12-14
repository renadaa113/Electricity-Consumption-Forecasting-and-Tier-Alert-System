"""pytest -q   (run from the folder that holds model.joblib, features.py, model_utils.py)"""
import warnings; warnings.filterwarnings("ignore")
import pandas as pd, pytest
from tariff import load_tariff, tier_of, bill, tier_limit, crossing_jump
from predict import forecast_alert

T25, T26 = load_tariff("2025"), load_tariff("2026-08")
KEYS = {"predicted_kwh", "current_tier", "predicted_tier", "will_cross", "probability", "message"}


def test_tier_edges():
    assert [tier_of(k, T25) for k in (0, 50, 51, 100, 101, 200, 201, 350, 351, 650, 651, 1000, 1001)] == \
           [1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7]


def test_known_bills_2025():
    assert bill(50, T25) == pytest.approx(34.0)
    assert bill(100, T25) == pytest.approx(73.0)
    assert bill(200, T25) == pytest.approx(190.0)
    assert bill(655, T25) == pytest.approx(1375.5)       # whole at 2.10 (matches billed 1376)


def test_bill_matches_real_2025_bills():
    d = pd.read_csv("clean_full__3_.csv")
    d = d[d.is_valid & (d.billing_months == 1) & ~d.meter_id.isin([90220, 1316240, 2187599])]
    err = (d.kwh.apply(lambda k: bill(k, T25)) - d["Consumption Value (cost)"]).abs()
    assert err.max() < 3 and err.mean() < 0.5


def test_jump_at_650_is_big():
    assert crossing_jump(5, T25) > 300 and crossing_jump(2, T25) > 20 and crossing_jump(7, T25) == 0


def test_output_contract():
    r = forecast_alert([90, 95, 98], 1)
    assert KEYS <= set(r) and isinstance(r["message"], str) and 0 <= r["probability"] <= 1


def test_fallback_and_empty():
    assert forecast_alert([40, 45], 1)["fallback"] is True
    assert forecast_alert([], 1)["predicted_kwh"] is None


def test_top_tier_never_crosses():
    r = forecast_alert([1200, 1250, 1300], 1)
    assert r["current_tier"] == 7 and r["will_cross"] is False and r["probability"] == 0.0


def test_april_2026_version_has_8_tiers():
    T = load_tariff("2026-04")
    assert tier_of(1500, T) == 7 and tier_of(2001, T) == 8 and tier_limit(7, T) == 2000
    r = forecast_alert([1900, 1950, 1980], 1, tariff=T)
    assert r["current_tier"] == 7 and r["threshold_kwh"] == 2000 and r["probability"] > 0


def test_bad_input():
    with pytest.raises(ValueError):
        forecast_alert([10, -5, 20], 1)
    with pytest.raises(ValueError):
        forecast_alert([10, 20, 30], 13)
