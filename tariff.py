"""
tariff.py  (Person 3)

Tier lookup and cost calculation for residential electricity in Egypt.
All numbers live in tariff.json; this file has no hard-coded prices.

Billing rules (found in the 2025 data, see tariff.json):
  - "slice": only the kWh inside the tier are charged at the tier price.
  - "whole": ALL kWh are charged at the tier price (tiers 3, 6, 7).
  Because of "whole" tiers, the bill JUMPS when a customer crosses a tier limit
  (e.g. 100 -> 101 kWh, 650 -> 651 kWh). Alerts use this jump in their message.
"""
import json
from functools import lru_cache
from pathlib import Path

DEFAULT_PATH = Path(__file__).resolve().parent / "tariff.json"


@lru_cache(maxsize=None)
def load_tariff(version=None, path=None):
    """Return {'version', 'tiers', 'currency'} for one tariff version."""
    with open(path or DEFAULT_PATH, encoding="utf-8") as f:
        raw = json.load(f)
    version = version or raw["default_version"]
    if version not in raw["versions"]:
        raise ValueError(f"unknown tariff version {version!r}; have {list(raw['versions'])}")
    v = raw["versions"][version]
    return {"version": version, "status": v["status"], "currency": raw["currency"],
            "tiers": tuple(tuple(sorted(t.items())) for t in v["tiers"])}


def _tiers(tariff):
    return [dict(t) for t in tariff["tiers"]]


def tier_of(kwh, tariff):
    """Tier number (1..7) of a monthly consumption. 0 kWh -> tier 1."""
    if kwh is None or kwh < 0:
        raise ValueError("kwh must be a non-negative number")
    for t in _tiers(tariff):
        if t["max_kwh"] is None or kwh <= t["max_kwh"]:
            return t["tier"]


def tier_limit(tier, tariff):
    """Upper limit (kWh) of a tier, or None for the last tier."""
    return _tiers(tariff)[tier - 1]["max_kwh"]


def price_of(tier, tariff):
    return _tiers(tariff)[tier - 1]["price"]


def bill(kwh, tariff):
    """Consumption cost in EGP (energy charge only, no fixed fees / taxes)."""
    tiers = _tiers(tariff)
    t = tiers[tier_of(kwh, tariff) - 1]
    if t["billing"] == "whole":
        return kwh * t["price"]
    return bill(t["min_kwh"], tariff) + (kwh - t["min_kwh"]) * t["price"] if t["min_kwh"] > 0 \
        else kwh * t["price"]


def crossing_jump(tier, tariff):
    """Extra EGP paid when a customer moves from the top of `tier` to the next tier (+1 kWh)."""
    lim = tier_limit(tier, tariff)
    if lim is None:
        return 0.0
    return bill(lim + 1, tariff) - bill(lim, tariff)
