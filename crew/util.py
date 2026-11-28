"""Small shared helpers: time, numbers, and the plain money wording."""
import math
from datetime import date, datetime, timedelta, timezone

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def utcnow():
    return datetime.now(timezone.utc).replace(microsecond=0)


def iso(dt):
    return dt.astimezone(timezone.utc).replace(microsecond=0).isoformat() if dt else None


def parse_iso(s):
    """An ISO time (with 'Z' or an offset; a bare date counts as midnight UTC), or None."""
    if not s or not isinstance(s, str):
        return None
    try:
        dt = datetime.fromisoformat(s.strip().replace("Z", "+00:00"))
    except ValueError:
        try:
            d = date.fromisoformat(s.strip()[:10])
        except ValueError:
            return None
        dt = datetime(d.year, d.month, d.day)
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def parse_day(s):
    try:
        return date.fromisoformat(str(s)[:10])
    except ValueError:
        return None


def num(x):
    """A finite number from the input, or 0.0 when it is missing or not a number."""
    try:
        v = float(x)
        return v if math.isfinite(v) else 0.0
    except (TypeError, ValueError):
        return 0.0


def has_num(x):
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def aed(x):
    """'1,234 AED': amounts written the way the Knowledge app reads them (it adds the other currencies on screen)."""
    return f"{x:,.0f} AED"


def today_of(summary, now):
    """The summary's own 'today' (the tracker's local day) when it sends one, else the UTC date of now."""
    d = parse_day((summary or {}).get("today")) if summary else None
    return d or now.date()


def age_from(profile, now):
    """The age from the profile: 'age' when it is there, else from 'birthYear'. None when neither is sensible."""
    p = profile or {}
    a = p.get("age")
    if isinstance(a, (int, float)) and 16 <= a <= 90:
        return int(a)
    by = p.get("birthYear") or p.get("birth_year")
    if isinstance(by, (int, float)) and 1900 < by <= now.year - 16:
        return int(now.year - by)
    return None


__all__ = ["WEEKDAYS", "utcnow", "iso", "parse_iso", "parse_day", "num", "has_num", "aed", "today_of", "age_from", "timedelta"]
