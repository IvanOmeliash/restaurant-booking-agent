"""Code-side rule: a manager batch containing BOTH an agreement AND an
unanswered info question must NOT end in a bare confirmation -- the agent
must ask the operator (need_info) first."""
import pytest

from agent import BookingAgent
from config import load_config
from human_operator import Operator
from logger import DecisionLogger

ENV_KEYS = ["DRY_RUN", "TARGET_USERNAME", "BOOKING_NAME", "BOOKING_PHONE",
            "SPECIAL_REQUESTS", "BOOKING_TIME", "RESTAURANT_NAME", "PARTY_SIZE",
            "ALLOWED_FLEXIBILITY", "GEMINI_API_KEY"]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for k in ENV_KEYS:
        monkeypatch.delenv(k, raising=False)


class FakeLLM:
    """Always wants to confirm immediately, ignoring any question."""
    def generate_json(self, system, user, ctx=None):
        return {"reply": "All confirmed!", "understood": "manager agreed",
                "decided": "confirm now", "status": "confirmed", "missing_info": ""}


class FakeTransport:
    def __init__(self):
        self.sent = []
        self.eof = False
    def send(self, text): self.sent.append(text)
    def send_typing(self, seconds): pass
    def receive_batch(self, timeout): return []
    def close(self): pass


def make_agent(tmp_path, scripted):
    cfg = load_config(env_file=tmp_path / "no.env", mode="dry")
    transport = FakeTransport()
    operator = Operator(scripted_answers=scripted)
    logger = DecisionLogger(tmp_path / "logs")
    return BookingAgent(cfg, FakeLLM(), transport, operator, logger), transport


def test_agreement_plus_phone_question_forces_need_info(tmp_path):
    agent, _ = make_agent(tmp_path, scripted=["07700900123"])
    agent.history.append({"role": "manager",
                          "text": "Great news -- we can confirm a table for 2 at 17:00!"})
    agent.history.append({"role": "manager",
                          "text": "Could I have a phone number for the booking, please?"})
    agent._last_batch_size = 2
    agent._turn()
    # the operator MUST have been asked about the phone before confirming
    assert any("phone" in a.lower() for a in agent.operator_answers), \
        "operator was not asked about the phone despite the unanswered question"
    # and only after the operator answered may the agent confirm
    assert agent.state == "CONFIRMED"
    assert any("07700900123" in a for a in agent.operator_answers)


def test_agreement_alone_confirms_without_operator(tmp_path):
    agent, _ = make_agent(tmp_path, scripted=[])
    agent.history.append({"role": "manager",
                          "text": "Yes, we can confirm a table for 2 at 17:00!"})
    agent._last_batch_size = 1
    agent._turn()
    assert agent.operator_answers == []
    assert agent.state == "CONFIRMED"


def test_question_answered_by_operator_does_not_block(tmp_path):
    agent, _ = make_agent(tmp_path, scripted=["07700900123"])
    agent.operator_answers.append("Q: phone? A: 07700900123")
    agent.history.append({"role": "manager", "text": "Yes, confirmed for 2 at 17:00!"})
    agent.history.append({"role": "manager", "text": "And a phone number, please?"})
    agent._last_batch_size = 2
    agent._turn()
    # phone already answered -> no NEW operator question, straight to confirmed
    assert len(agent.operator_answers) == 1
    assert agent.state == "CONFIRMED"
