"""Synthetic inputs: made-up round numbers, no real person's data."""
from datetime import date, datetime, timedelta, timezone

NOW = datetime(2026, 3, 10, 12, 0, tzinfo=timezone.utc)
TODAY = date(2026, 3, 10)


def days(n=70, base=100.0, end=TODAY, spikes=None, evening=20.0, delivery=10.0):
    """n days up to `end`, each spending `base` (Saturdays twice that); `spikes` = {date: amount} overrides the total."""
    out = []
    for i in range(n):
        d = end - timedelta(days=n - 1 - i)
        x = base * (2 if d.weekday() == 5 else 1) + (i % 3)          # a little wobble so the spread is not zero
        x = (spikes or {}).get(d, x)
        out.append({"day": d.isoformat(), "spendAed": x, "count": 3, "deliveryAed": delivery + (i % 2), "eveningAed": evening + (i % 4),
                    "eveningCount": 1})
    return out


def summary(**over):
    s = {
        "asOf": "2026-03-10T08:00:00+00:00", "today": TODAY.isoformat(),
        "salary": {"aed": 20000, "payDay": 10}, "salaryDetected": None, "payday": 10,
        "averages": {"months": 3, "inAed": 20000, "spendAed": 6000, "sentOutAed": 1000, "keptAed": 9000},
        "flows": [{"month": "2026-02", "inAed": 20000, "outAed": 7000}],
        "netWorth": {"netAed": 50000}, "liquidAed": 30000, "investedAed": 20000,
        "cards": [{"name": "Card A", "owedAed": 4000, "limitAed": 10000, "dueDate": "2026-03-11", "paidInFull": False, "cost12mAed": 600},
                  {"name": "Card B", "owedAed": 9000, "limitAed": 10000, "dueDate": "2026-03-28", "paidInFull": True, "cost12mAed": 0}],
        "categories": [{"category": "Groceries", "monthlyAed": 1500}],
        "recurring": [{"name": "Gym", "monthlyAed": 200}], "goals": [],
        "days": days(), "freshness": {"daysSinceLast": 0, "quietDays": 0},
    }
    s.update(over)
    return s


PROFILE = {"answers": {"family_risk": "Not sure"}, "salary": {"aed": 20000, "payDay": 10}, "age": 30}

LATEST = {"made": (NOW - timedelta(hours=1)).isoformat(), "triage": [
    {"kind": "cards", "level": "urgent", "line": "Your cards cost 600 AED over the last 12 months.", "aedYear": 600},
    {"kind": "evening", "level": "watch", "line": "Evenings are above usual.", "aedYear": None},
    {"kind": "subs", "level": "ok", "line": "Subscriptions look fine.", "aedYear": 2400},
]}


def returns_doc(n=240, start=(2000, 1)):
    """Made-up real monthly returns: a repeating, round pattern (no real market history)."""
    pat = [(0.02, 0.003, 0.001), (-0.01, 0.002, 0.001), (0.03, 0.004, 0.001), (-0.04, 0.006, 0.001), (0.01, 0.002, 0.001),
           (0.025, 0.001, 0.001)]
    y, m = start
    months = []
    for i in range(n):
        s, b, c = pat[i % len(pat)]
        months.append({"m": "%04d-%02d" % (y, m), "stocks": s, "bonds": b, "cash": c, "infl": 0.002})
        y, m = (y, m + 1) if m < 12 else (y + 1, 1)
    return {"at": NOW.isoformat(), "source": ["made up"], "months": months, "from": months[0]["m"], "to": months[-1]["m"]}
