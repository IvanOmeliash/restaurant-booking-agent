"""Tests for config validation: refuse real Telegram when TARGET is empty,
plus FACTS building and flexibility parsing."""
import pytest

from config import (ConfigError, build_facts, load_config, parse_flexibility,
                    validate_live)

ENV_KEYS = ["DRY_RUN", "TARGET_USERNAME", "TELEGRAM_API_ID", "TELEGRAM_API_HASH",
            "GEMINI_API_KEY", "RESTAURANT_NAME", "PARTY_SIZE", "BOOKING_TIME",
            "BOOKING_NAME", "BOOKING_PHONE", "SPECIAL_REQUESTS", "ALLOWED_FLEXIBILITY"]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    """load_dotenv writes into os.environ; clear keys so tests are independent."""
    for k in ENV_KEYS:
        monkeypatch.delenv(k, raising=False)


def test_parse_flexibility():
    assert parse_flexibility("none") is None
    assert parse_flexibility("") is None
    assert parse_flexibility("30") == 30
    assert parse_flexibility("+/-30m") == 30


def test_dry_run_is_default(tmp_path, monkeypatch):
    monkeypatch.delenv("DRY_RUN", raising=False)
    cfg = load_config(env_file=tmp_path / "missing.env", mode="dry")
    assert cfg.dry_run is True
    assert cfg.target_username == ""
    assert cfg.restaurant_name == "Vapiano Paddington"
    assert cfg.booking_time == "17:00"
    assert cfg.party_size == 2


def test_live_mode_refused_without_target(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("DRY_RUN=false\nTARGET_USERNAME=\n")
    monkeypatch.delenv("TARGET_USERNAME", raising=False)
    cfg = load_config(env_file=env, mode="live")
    with pytest.raises(ConfigError, match="TARGET_USERNAME"):
        validate_live(cfg)


def test_live_mode_refused_when_dry_run_true(tmp_path):
    env = tmp_path / ".env"
    env.write_text("DRY_RUN=true\nTARGET_USERNAME=someone\n")
    cfg = load_config(env_file=env, mode="live")
    with pytest.raises(ConfigError, match="DRY_RUN"):
        validate_live(cfg)


def test_live_mode_ok_when_fully_configured(tmp_path):
    env = tmp_path / ".env"
    env.write_text("DRY_RUN=false\nTARGET_USERNAME=someone\n"
                   "TELEGRAM_API_ID=123\nTELEGRAM_API_HASH=abc\nGEMINI_API_KEY=k\n")
    cfg = load_config(env_file=env, mode="live")
    validate_live(cfg)  # must not raise


def test_build_facts_contains_only_config_values(tmp_path):
    cfg = load_config(env_file=tmp_path / "missing.env", mode="dry")
    facts = build_facts(cfg)
    assert facts["RESTAURANT_NAME"] == "Vapiano Paddington"
    assert facts["PARTY_SIZE"] == "2"
    assert facts["BOOKING_TIME"] == "17:00"
    assert facts["ALLOWED_FLEXIBILITY"] == "none"


def test_invalid_booking_time_rejected(tmp_path):
    env = tmp_path / ".env"
    env.write_text("BOOKING_TIME=25:99\n")
    with pytest.raises(ConfigError):
        load_config(env_file=env, mode="dry")
