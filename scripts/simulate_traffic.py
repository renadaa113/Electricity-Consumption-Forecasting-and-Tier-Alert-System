"""
Send FAKE traffic to the API so the Grafana dashboard has something to show.

    python scripts/simulate_traffic.py --url http://127.0.0.1:8000 --meters 30
    python scripts/simulate_traffic.py --url http://127.0.0.1:8000 --loop      (keeps going, Ctrl+C to stop)

All fake meters are named sim-000, sim-001 ... and scripts/retrain.py ignores them.
"""
import argparse
import random
import time
from datetime import date

import httpx


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--meters", type=int, default=30)
    p.add_argument("--delay", type=float, default=0.2, help="seconds between meters")
    p.add_argument("--error-rate", type=float, default=0.03, help="share of deliberately bad requests")
    p.add_argument("--loop", action="store_true")
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args()

    rng = random.Random(args.seed)
    with httpx.Client(base_url=args.url, timeout=10) as client:
        while True:
            for i in range(args.meters):
                meter = f"sim-{i:03d}"
                base = rng.uniform(60, 350)
                # some customers have only 2 readings, so the "rough estimate" path is used too
                history = [round(max(0.0, base * (1 + rng.gauss(0, 0.08))), 1)
                           for _ in range(rng.choice([2, 3, 3, 4, 6]))]
                month = rng.randint(1, 12)

                if rng.random() < args.error_rate:
                    bad = client.post("/predict", json={"last_kwh": [-5], "target_month": 99})
                    print(f"{meter}: bad request -> {bad.status_code}")
                    continue

                r = client.post("/predict", json={"meter_id": meter, "last_kwh": history,
                                                  "target_month": month})
                if r.status_code != 200:
                    print(f"{meter}: /predict -> {r.status_code} {r.text[:120]}")
                    continue
                body = r.json()

                actual = max(0.0, history[-1] * (1 + rng.gauss(0.03, 0.10)))
                client.post("/readings", json={"meter_id": meter,
                                               "month_date": date(2026, month, 1).isoformat(),
                                               "kwh": round(actual, 1)})
                print(f"{meter}: predicted={body['predicted_kwh']} actual={actual:.1f} level={body['level']}")
                time.sleep(args.delay)
            if not args.loop:
                break


if __name__ == "__main__":
    main()
