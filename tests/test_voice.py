"""Offline tests for the voice feature (no network, no Telegram)."""
import pytest

from agent import BookingAgent
from config import load_config
from human_operator import Operator
from logger import DecisionLogger
from voice import (UNCLEAR_MARK, VOICE_PREFIX, ffmpeg_available, ffmpeg_command,
                   format_voice_transcript, is_unclear_transcript, wav_to_ogg_opus)

ENV_KEYS = ["DRY_RUN", "TARGET_USERNAME", "BOOKING_NAME", "BOOKING_PHONE",
            "SPECIAL_REQUESTS", "BOOKING_TIME", "RESTAURANT_NAME", "PARTY_SIZE",
            "ALLOWED_FLEXIBILITY", "GEMINI_API_KEY", "VOICE_ENABLED"]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for k in ENV_KEYS:
        monkeypatch.delenv(k, raising=False)


# -- pure helpers -----------------------------------------------------------

def test_format_voice_transcript():
    assert format_voice_transcript("hello there") == \
        "[voice message, transcribed]: hello there"


def test_is_unclear_transcript():
    assert is_unclear_transcript("")
    assert is_unclear_transcript(UNCLEAR_MARK)
    assert not is_unclear_transcript("hello")


def test_ffmpeg_command_shape():
    cmd = ffmpeg_command("in.wav", "out.ogg")
    assert cmd[0] == "ffmpeg" and "-c:a" in cmd and "libopus" in cmd
    assert cmd[-1] == "out.ogg"


def test_wav_to_ogg_opus_real_ffmpeg(tmp_path):
    if not ffmpeg_available():
        pytest.skip("ffmpeg not installed")
    import wave, struct, math
    wav = tmp_path / "t.wav"
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(8000)
        frames = b"".join(struct.pack("<h", int(3000 * math.sin(i / 10)))
                          for i in range(8000))
        w.writeframes(frames)
    ogg = wav_to_ogg_opus(wav, tmp_path / "t.ogg")
    assert ogg.exists() and ogg.stat().st_size > 100
    assert ogg.read_bytes()[:4] == b"OggS"


# -- agent voice behaviour (fake LLM + fake transport) -----------------------

class FakeLLM:
    def __init__(self, status="negotiating"):
        self.status = status
    def generate_json(self, system, user, ctx=None):
        return {"reply": "Some reply.", "understood": "u", "decided": "d",
                "status": self.status, "missing_info": ""}


class FakeTransport:
    def __init__(self):
        self.sent_text = []
        self.sent_voice = []
        self.eof = False
        self.last_batch_voice = False
    def send(self, text): self.sent_text.append(text)
    def send_voice(self, text): self.sent_voice.append(text)
    def send_typing(self, s): pass
    def receive_batch(self, timeout): return []
    def close(self): pass


def make_agent(tmp_path, voice_enabled):
    import os
    os.environ["VOICE_ENABLED"] = "true" if voice_enabled else "false"
    cfg = load_config(env_file=tmp_path / "no.env", mode="dry")
    t = FakeTransport()
    a = BookingAgent(cfg, FakeLLM(), t, Operator(scripted_answers=[]),
                     DecisionLogger(tmp_path / "logs"))
    return a, t


def test_voice_reply_only_when_manager_sent_voice(tmp_path):
    agent, t = make_agent(tmp_path, voice_enabled=True)
    agent.history.append({"role": "manager", "text": f"{VOICE_PREFIX}hello"})
    agent._last_batch_size = 1
    agent.last_batch_voice = True
    agent._turn()
    assert t.sent_voice == ["Some reply."]      # voice because manager used voice
    assert t.sent_text == []                     # not a confirmation -> no extra text


def test_text_reply_when_manager_did_not_use_voice(tmp_path):
    agent, t = make_agent(tmp_path, voice_enabled=True)
    agent.history.append({"role": "manager", "text": "hello"})
    agent._last_batch_size = 1
    agent.last_batch_voice = False
    agent._turn()
    assert t.sent_voice == []
    assert t.sent_text == ["Some reply."]


def test_voice_disabled_means_text_even_after_voice(tmp_path):
    agent, t = make_agent(tmp_path, voice_enabled=False)
    agent.history.append({"role": "manager", "text": f"{VOICE_PREFIX}hello"})
    agent._last_batch_size = 1
    agent.last_batch_voice = True
    agent._turn()
    assert t.sent_voice == []
    assert t.sent_text == ["Some reply."]


def test_confirmation_always_also_sent_as_text(tmp_path):
    agent, t = make_agent(tmp_path, voice_enabled=True)
    agent.llm = FakeLLM(status="confirmed")
    agent.history.append({"role": "manager", "text": f"{VOICE_PREFIX}yes, confirmed for 2 at 17:00"})
    agent._last_batch_size = 1
    agent.last_batch_voice = True
    agent._turn()
    assert t.sent_voice == ["Some reply."]       # voice note sent
    assert t.sent_text == ["Some reply."]        # AND text, because it is the confirmation
    assert agent.state == "CONFIRMED"


def test_unclear_voice_never_confirms(tmp_path):
    agent, t = make_agent(tmp_path, voice_enabled=True)
    agent.llm = FakeLLM(status="confirmed")
    agent.history.append({"role": "manager",
                          "text": f"{VOICE_PREFIX}{UNCLEAR_MARK}"})
    agent._last_batch_size = 1
    agent.last_batch_voice = True
    agent._turn()
    assert agent.state != "CONFIRMED"            # guard downgraded the confirmation
