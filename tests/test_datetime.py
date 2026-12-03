"""Tests for London date/time logic (rule 5: dates come from code)."""
import re
from datetime import date

from clock import london_now, today_london, format_date_human, format_datetime_human, LONDON


def test_london_now_has_london_tz():
    now = london_now()
    assert now.tzinfo is not None
    assert str(now.tzinfo) == "Europe/London" or now.tzinfo.key == "Europe/London"


def test_today_london_is_a_date_in_london():
    today = today_london()
    assert isinstance(today, date)
    # same calendar day as london_now
    assert today == london_now().date()


def test_format_date_human_matches_expected_pattern():
    d = date(2026, 12, 2)  # a Wednesday
    assert format_date_human(d) == "Wednesday 2 December"
    assert re.fullmatch(r"\w+ \d{1,2} \w+", format_date_human(today_london()))


def test_format_datetime_human_contains_date_and_time():
    s = format_datetime_human(london_now())
    assert "London time" in s
    assert re.search(r"\d{2}:\d{2}", s)
