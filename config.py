"""Configuration: loads .env, validates it, and builds the FACTS block.

Nothing secret is ever hardcoded here -- every value comes from the
environment / .env file (see .env.example).
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

LONDON_TZ = "Europe/London"


class ConfigError(Exception):
    """Raised when the configuration is missing or invalid."""


@dataclass
class Config:
    mode: str                      # dry | sim | live
    restaurant_name: str
    party_size: int
    booking_time: str              # "HH:MM" 24h, Europe/London
    booking_name: str
    booking_phone: str
    special_requests: str
    allowed_flexibility_min: int | None   # None = no flexibility at all
    target_username: str
    dry_run: bool
    gemini_api_key: str
    gemini_model: str
    telegram_api_id: str
    telegram_api_hash: str
    session_name: str
    reply_timeout_s: float
    max_turns: int
    batch_silence_s: float
    log_dir: Path
    voice_enabled: bool
    stt_model: str
    tts_model: str
    tts_voice: str
    bot_token: str
    allowed_username: str


def _parse_bool(raw: str, default: bool) -> bool:
    if raw == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def parse_flexibility(raw: str) -> int | None:
    """Parse ALLOWED_FLEXIBILITY. 'none'/'': None. '30' or '30m': 30 minutes."""
    raw = raw.strip().lower()
    if raw in ("", "none", "no", "0"):
        return None
    m = re.fullmatch(r"(?:\+/-)?(\d+)\s*m?(?:in)?", raw)
    if not m:
        raise ConfigError(f"Cannot parse ALLOWED_FLEXIBILITY={raw!r} (use 'none' or minutes like '30')")
    value = int(m.group(1))
    return value if value > 0 else None


def parse_booking_time(raw: str) -> str:
    m = re.fullmatch(r"([01]?\d|2[0-3]):([0-5]\d)", raw.strip())
    if not m:
        raise ConfigError(f"BOOKING_TIME must be HH:MM 24h, got {raw!r}")
    return f"{int(m.group(1)):02d}:{m.group(2)}"


def load_config(env_file: str | Path = ".env", mode: str = "dry") -> Config:
    load_dotenv(env_file, override=False)

    cfg = Config(
        mode=mode,
        restaurant_name=os.getenv("RESTAURANT_NAME", "Vapiano Paddington"),
        party_size=int(os.getenv("PARTY_SIZE", "2")),
        booking_time=parse_booking_time(os.getenv("BOOKING_TIME", "17:00")),
        booking_name=os.getenv("BOOKING_NAME", ""),
        booking_phone=os.getenv("BOOKING_PHONE", ""),
        special_requests=os.getenv("SPECIAL_REQUESTS", ""),
        allowed_flexibility_min=parse_flexibility(os.getenv("ALLOWED_FLEXIBILITY", "none")),
        target_username=os.getenv("TARGET_USERNAME", "").strip().lstrip("@"),
        dry_run=_parse_bool(os.getenv("DRY_RUN", "true"), True),
        gemini_api_key=os.getenv("GEMINI_API_KEY", ""),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        telegram_api_id=os.getenv("TELEGRAM_API_ID", ""),
        telegram_api_hash=os.getenv("TELEGRAM_API_HASH", ""),
        session_name=os.getenv("TELEGRAM_SESSION", "booking_agent"),
        reply_timeout_s=float(os.getenv("REPLY_TIMEOUT_SECONDS", "600")),
        max_turns=int(os.getenv("MAX_TURNS", "20")),
        batch_silence_s=float(os.getenv("BATCH_SILENCE_SECONDS", "4")),
        log_dir=Path(os.getenv("LOG_DIR", "logs")),
        voice_enabled=_parse_bool(os.getenv("VOICE_ENABLED", "false"), False),
        stt_model=os.getenv("STT_MODEL", "gemini-4-hydrogen"),
        tts_model=os.getenv("TTS_MODEL", "gemini-3.8-flash-tts"),
        tts_voice=os.getenv("TTS_VOICE", "Kore"),
        bot_token=os.getenv("BOT_TOKEN", ""),
        allowed_username=os.getenv("ALLOWED_USERNAME", "").strip().lstrip("@"),
    )
    if cfg.party_size < 1:
        raise ConfigError("PARTY_SIZE must be >= 1")
    return cfg


def validate_live(cfg: Config) -> None:
    """Refuse to touch real Telegram unless everything needed is configured."""
    if cfg.mode != "live":
        return
    if cfg.dry_run:
        raise ConfigError("Live mode requires DRY_RUN=false in .env (default is true for safety).")
    if not cfg.target_username:
        raise ConfigError("TARGET_USERNAME is empty: refusing to send real Telegram messages.")
    if not cfg.telegram_api_id or not cfg.telegram_api_hash:
        raise ConfigError("TELEGRAM_API_ID / TELEGRAM_API_HASH are required for live mode.")
    if not cfg.gemini_api_key:
        raise ConfigError("GEMINI_API_KEY is required in live mode "
                          "(the stub LLM is forbidden in live mode).")


def build_facts(cfg: Config, extra: dict[str, str] | None = None) -> dict[str, str]:
    """The FACTS block the agent is allowed to use. Never invent beyond this."""
    facts = {
        "RESTAURANT_NAME": cfg.restaurant_name,
        "PARTY_SIZE": str(cfg.party_size),
        "BOOKING_TIME": cfg.booking_time,
        "BOOKING_NAME": cfg.booking_name or "(not provided)",
        "BOOKING_PHONE": cfg.booking_phone or "(not provided)",
        "SPECIAL_REQUESTS": cfg.special_requests or "(none)",
        "ALLOWED_FLEXIBILITY": (
            "none" if cfg.allowed_flexibility_min is None
            else f"+/-{cfg.allowed_flexibility_min} minutes"
        ),
    }
    if extra:
        facts.update(extra)
    return facts
