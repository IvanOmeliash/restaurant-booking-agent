"""Tests for the 'booking time already passed' guard and the live/stub ban."""
from datetime import datetime

import pytest

from clock import LONDON, booking_time_passed
from config import ConfigError, load_config, validate_live


def _dt(y, mo, d, h, mi):
    return datetime(y, mo, d, h, mi, tzinfo=LONDON)


def test_booking_time_passed_before_and_after():
    # On 2 Dec 2026 at 16:59 London, 17:00 today has NOT passed
    assert booking_time_passed("17:00", now=_dt(2026, 12, 2, 16, 59)) is False
    # At 17:00 exactly it has not passed yet (booking is still possible)
    assert booking_time_passed("17:00", now=_dt(2026, 12, 2, 17, 0)) is False
    # At 17:01 it has passed
    assert booking_time_passed("17:00", now=_dt(2026, 12, 2, 17, 1)) is True
    # Late night: definitely passed
    assert booking_time_passed("17:00", now=_dt(2026, 12, 2, 23, 30)) is True
    # Early morning: not passed
    assert booking_time_passed("17:00", now=_dt(2026, 12, 2, 8, 0)) is False


def test_live_mode_forbids_stub_llm_without_key(tmp_path, monkeypatch):
    for k in ("DRY_RUN", "TARGET_USERNAME", "TELEGRAM_API_ID", "TELEGRAM_API_HASH", "GEMINI_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    env = tmp_path / ".env"
    env.write_text("DRY_RUN=false\nTARGET_USERNAME=someone\n"
                   "TELEGRAM_API_ID=123\nTELEGRAM_API_HASH=abc\n")  # no GEMINI_API_KEY
    cfg = load_config(env_file=env, mode="live")
    with pytest.raises(ConfigError, match="stub LLM is forbidden"):
        validate_live(cfg)
