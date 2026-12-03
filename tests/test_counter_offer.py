"""BUG 2: counter-offer must trigger need_info (never failed/refusal), agreed-time
confirmation, and re-open after FAILED."""
import pytest

from agent import BookingAgent, validate_confirmation
from config import load_config
from human_operator import Operator
from logger import DecisionLogger

ENV_KEYS = ["DRY_RUN", "TARGET_USERNAME", "BOOKING_NAME", "BOOKING_PHONE",
            "SPECIAL_REQUESTS", "BOOKING_TIME", "RESTAURANT_NAME", "PARTY_SIZE",
            "ALLOWED_FLEXIBILITY", "GEMINI_API_KEY", "VOICE_ENABLED"]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for k in ENV_KEYS:
        monkeypatch.delenv(k, raising=False)


class FakeLLM:
    def __init__(self, statuses):
        self.statuses = list(statuses)
    def generate_json(self, system, user, ctx=None):
        s = self.statuses.pop(0) if self.statuses else "negotiating"
        return {"reply": f"reply-{s}", "understood": "u", "decided": "d",
                "status": s, "missing_info": "" if s != "need_info" else "q?"}


class FakeTransport:
    def __init__(self, batches):
        self.batches = list(batches)
        self.sent = []
        self.eof = False
        self.last_batch_voice = False
        self.start_in_batch = False
    def send(self, text): self.sent.append(text)
    def send_voice(self, text): self.sent.append("[voice] " + text)
    def send_typing(self, s): pass
    def receive_batch(self, timeout):
        if self.batches:
            return self.batches.pop(0)
        self.eof = True
        return []
    def close(self): pass


def make_agent(tmp_path, llm, transport, scripted):
    cfg = load_config(env_file=tmp_path / "no.env", mode="dry")
    return BookingAgent(cfg, llm, transport, Operator(scripted_answers=scripted),
                        DecisionLogger(tmp_path / "logs"))


def test_counter_offer_overrides_failed_into_need_info(tmp_path):
    t = FakeTransport([])
    agent = make_agent(tmp_path, FakeLLM(["failed"]), t, ["Yes, accept 17:30."])
    agent.history.append({"role": "manager",
                          "text": "Sorry, 17:00 is taken, but we have 17:30 or 18:00."})
    agent._last_batch_size = 1
    agent._turn()
    # operator must have been asked, listing the alternatives
    assert any("17:30" in a and "18:00" in a for a in agent.operator_answers)
    # a holding message must have been sent to the manager
    assert any("reply-" in m for m in t.sent) or t.sent
    # agent must not have gone FAILED on its own
    assert agent.state != "FAILED"


def test_operator_acceptance_sets_agreed_time(tmp_path):
    t = FakeTransport([])
    agent = make_agent(tmp_path, FakeLLM(["negotiating"]), t, ["Yes, accept 17:30."])
    agent.history.append({"role": "manager", "text": "17:00 is taken; 17:30 or 18:00 free."})
    agent._last_batch_size = 1
    agent._turn()
    assert agent.agreed_time == "17:30"


def test_reopen_after_failed_persistent(tmp_path):
    # batch1: counter-offer -> operator declines -> FAILED; batch2: manager writes again
    t = FakeTransport([["Sorry, 17:00 is taken; 17:30 or 18:00?"], ["Are you still there?"]])
    llm = FakeLLM(["failed", "negotiating"])
    agent = make_agent(tmp_path, llm, t, ["No, decline all alternatives."])
    status = agent.run(persistent=True)
    # after the decline the session is FAILED, but the second message re-opened it
    rows = (tmp_path / "logs" / "decision_log.jsonl").read_text(encoding="utf-8")
    assert "Re-opening the same conversation" in rows
    assert '"status": "negotiating"' in rows  # re-open set status back to negotiating


def test_agreed_time_in_confirmation_validation():
    msg = "Confirmed: Vapiano Paddington, Wednesday 2 December at 17:30 for 2 people."
    assert validate_confirmation(msg, "Vapiano Paddington", "Wednesday 2 December",
                                 "17:00", 2, agreed_time="17:30") == []
