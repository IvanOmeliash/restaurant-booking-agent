"""Offline tests for BotTransport: /start gating, single-session rule,
ALLOWED_USERNAME check, and that the bot token never leaks into logs."""
import json

import pytest

from agent import BookingAgent
from config import load_config
from human_operator import Operator
from logger import DecisionLogger
from transport import BotTransport

ENV_KEYS = ["DRY_RUN", "TARGET_USERNAME", "BOOKING_NAME", "BOOKING_PHONE",
            "SPECIAL_REQUESTS", "BOOKING_TIME", "RESTAURANT_NAME", "PARTY_SIZE",
            "ALLOWED_FLEXIBILITY", "GEMINI_API_KEY", "VOICE_ENABLED", "BOT_TOKEN",
            "ALLOWED_USERNAME"]

TOKEN = "123456:FAKE-TEST-TOKEN-do-not-leak"


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for k in ENV_KEYS:
        monkeypatch.delenv(k, raising=False)


def make_transport(allowed=""):
    return BotTransport(TOKEN, allowed_username=allowed, batch_silence_s=0.05,
                        out=lambda *a, **k: None)


def test_refuses_empty_token():
    with pytest.raises(ValueError, match="BOT_TOKEN"):
        BotTransport("", out=lambda *a, **k: None)


def test_nothing_before_start_and_start_not_passed_to_agent():
    t = make_transport()
    t._handle_incoming(111, "manager", "hello there")   # before /start: ignored
    assert t.receive_batch(timeout=0.1) == []
    t._handle_incoming(111, "manager", "/start")
    t.wait_for_start(timeout=2)
    # /start must NOT appear as a manager message
    assert t.receive_batch(timeout=0.1) == []
    t._handle_incoming(111, "manager", "hi, table for 2?")
    assert t.receive_batch(timeout=1) == ["hi, table for 2?"]


def test_only_active_chat_is_served():
    t = make_transport()
    t._handle_incoming(111, "manager", "/start")
    t.wait_for_start(timeout=2)
    t._handle_incoming(999, "intruder", "let me in")
    t._handle_incoming(111, "manager", "real message")
    assert t.receive_batch(timeout=1) == ["real message"]


def test_single_session_busy_reply_then_new_start_after_end():
    t = make_transport()
    t._handle_incoming(111, "manager", "/start")
    t.wait_for_start(timeout=2)
    t._handle_incoming(222, "second", "/start")          # during active session
    assert t.busy_replies == [222]
    assert any("already in progress" in text for _, text in t.sent_log)
    t.end_session()
    t._handle_incoming(222, "second", "/start")           # after session ended
    t.wait_for_start(timeout=2)
    assert t.busy_replies == [222]                        # no new busy reply


def test_allowed_username_gating():
    t = make_transport(allowed="restaurant_mgr")
    t._handle_incoming(111, "someone_else", "/start")
    assert t.rejected == [(111, "someone_else")]
    with pytest.raises(TimeoutError):
        t.wait_for_start(timeout=0.2)
    t._handle_incoming(112, "restaurant_mgr", "/start")
    t.wait_for_start(timeout=2)                          # allowed user starts fine


def test_voice_message_flag():
    t = make_transport()
    t._handle_incoming(111, "manager", "/start")
    t.wait_for_start(timeout=2)
    t._handle_incoming(111, "manager", "[voice message, transcribed]: hello", voice=True)
    msgs = t.receive_batch(timeout=1)
    assert msgs == ["[voice message, transcribed]: hello"]
    assert t.last_batch_voice is True


def test_token_never_in_logs_or_sent(tmp_path):
    t = make_transport()
    t._handle_incoming(111, "manager", "/start")
    t.wait_for_start(timeout=2)

    class FakeLLM:
        def generate_json(self, system, user, ctx=None):
            return {"reply": "Hello! Table for 2 at 17:00, please?",
                    "understood": "start", "decided": "open", "status": "negotiating",
                    "missing_info": ""}

    import os
    os.environ["BOOKING_TIME"] = "23:00"
    cfg = load_config(env_file=tmp_path / "no.env", mode="bot")
    agent = BookingAgent(cfg, FakeLLM(), t, Operator(scripted_answers=[]),
                         DecisionLogger(tmp_path / "logs"))
    agent._last_batch_size = 0
    agent._turn()  # opening message through the bot transport
    assert t.sent_log and t.sent_log[0][1].startswith("Hello!")
    for p in (tmp_path / "logs").rglob("*"):
        if p.is_file():
            assert TOKEN not in p.read_text(encoding="utf-8"), f"token leaked into {p}"
    assert all(TOKEN not in text for _, text in t.sent_log)


def test_wait_for_start_does_not_block_event_loop():
    """A running asyncio loop (the polling thread's loop) must keep ticking
    while wait_for_start() blocks the main thread on the queue."""
    import asyncio
    import threading
    import time

    counter = {"n": 0}
    stop = threading.Event()

    def loop_thread():
        async def tick():
            while not stop.is_set():
                counter["n"] += 1
                await asyncio.sleep(0.01)
        asyncio.run(tick())

    lt = threading.Thread(target=loop_thread, daemon=True)
    lt.start()
    time.sleep(0.1)
    at_wait_start = counter["n"]

    bt = make_transport()

    def feed_start():
        time.sleep(0.3)               # wait_for_start is blocked here
        during_wait = counter["n"]    # if the loop were frozen, this == at_wait_start
        bt._handle_incoming(111, "mgr", "/start")
        bt.during_wait_sample = during_wait

    threading.Thread(target=feed_start, daemon=True).start()
    bt.wait_for_start(timeout=5)      # blocks the MAIN thread, not the loop thread
    stop.set()
    assert bt.during_wait_sample > at_wait_start, \
        "event loop was frozen while wait_for_start blocked -> polling would never consume updates"


# -- BUG 1: /start with payload / @botname / case ----------------------------

@pytest.mark.parametrize("cmd", [
    "/start", "/start test", "/start@TableBookingAssistant_bot",
    "/START", "/start@TableBookingAssistant_bot test", "/Start some payload",
])
def test_start_variants_all_begin_session(cmd):
    t = make_transport()
    t._handle_incoming(111, "mgr", cmd)
    t.wait_for_start(timeout=2)          # must not time out
    t._handle_incoming(111, "mgr", "hello after start")
    assert t.receive_batch(timeout=1) == ["hello after start"]


@pytest.mark.parametrize("cmd", ["/starting", "start", "start /start", "/startx"])
def test_non_start_commands_do_not_begin_session(cmd):
    t = make_transport()
    t._handle_incoming(111, "mgr", cmd)
    with pytest.raises(TimeoutError):
        t.wait_for_start(timeout=0.2)
    # and the text was NOT queued as a manager message (no active session)
    assert t.receive_batch(timeout=0.1) == []
