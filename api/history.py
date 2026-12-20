"""Small pure helpers for the reading history (no database code here, so they are easy to test)."""


def latest_per_month(rows, limit):
    """rows = (month_date, kwh) pairs, newest month first and, inside a month, newest save first.

    Keeps ONE value per month (the most recently saved one) and returns the last `limit`
    months, oldest first, which is the order /predict wants.
    """
    seen, out = set(), []
    for month_date, kwh in rows:
        key = str(month_date)[:10]
        if key in seen:
            continue
        seen.add(key)
        out.append({"month_date": key, "kwh": float(kwh)})
        if len(out) == limit:
            break
    out.reverse()
    return out


def next_month_after(month_date: str) -> int:
    """'2026-12-01' -> 1,  '2026-10-01' -> 11"""
    return int(str(month_date)[5:7]) % 12 + 1
