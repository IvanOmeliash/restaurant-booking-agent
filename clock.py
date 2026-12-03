"""London date/time helpers. All dates and times in prompts/logs come from
code via this module (zoneinfo, Europe/London) -- never from the LLM."""
from __future__ import annotations

from datetime import datetime, date
from zoneinfo import ZoneInfo

LONDON = ZoneInfo("Europe/London")


def london_now() -> datetime:
    return datetime.now(LONDON)


def today_london() -> date:
    return london_now().date()


def format_date_human(d: date) -> str:
    """e.g. 'Wednesday 2 December' (no locale-dependent %-d, works on Windows)."""
    return f"{d.strftime('%A')} {d.day} {d.strftime('%B')}"


def format_datetime_human(dt: datetime) -> str:
    return f"{format_date_human(dt.date())}, {dt.strftime('%H:%M')} London time"


def booking_datetime_today(booking_time: str) -> datetime:
    """Today's booking time (e.g. 17:00) as a London datetime, from code."""
    h, m = map(int, booking_time.split(":"))
    return london_now().replace(hour=h, minute=m, second=0, microsecond=0)


def booking_time_passed(booking_time: str, now: datetime | None = None) -> bool:
    """True if today's booking time in London is already in the past."""
    now = now or london_now()
    h, m = map(int, booking_time.split(":"))
    booking_dt = now.replace(hour=h, minute=m, second=0, microsecond=0)
    return now > booking_dt
