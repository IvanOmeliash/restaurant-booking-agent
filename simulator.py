"""Simulator: plays the restaurant manager so the agent can be tested end to end.

Two ways to play the manager:
- Rule-based personas (default, works without an API key): deterministic,
  reactive scripts -- each persona answers the agent's messages.
- LLM personas: when GEMINI_API_KEY is set, a second Gemini call plays the
  manager with a persona system prompt (see make_llm_persona).

Persona interface:  respond(agent_messages: list[str]) -> list[str]
An empty list means "stay silent".
"""
from __future__ import annotations

import re

_TIME_RE = re.compile(r"\b([01]?\d|2[0-3]):([0-5]\d)\b")


class Persona:
    name = "base"

    def respond(self, agent_messages: list[str]) -> list[str]:
        raise NotImplementedError


class FriendlyPersona(Persona):
    """Friendly, accepts quickly."""
    name = "friendly"

    def __init__(self):
        self.n = 0

    def respond(self, agent_messages):
        self.n += 1
        if self.n == 1:
            return ["Hello! Of course, how can I help you today?"]
        return [" Lovely, we do have a table for 2 at 17:00 today. Shall I reserve it for you?",
                "Great -- it's booked! See you at 17:00 today!"]


class BusyPersona(Persona):
    """Busy and curt, but agrees."""
    name = "busy"

    def __init__(self):
        self.n = 0

    def respond(self, agent_messages):
        self.n += 1
        if self.n == 1:
            return ["Hi. What do you need?"]
        if self.n == 2:
            return ["Yes. 17:00 today, table for 2. Fine."]
        return ["Booked. Bye."]


class FullyBookedPersona(Persona):
    """No availability at all."""
    name = "fully_booked"

    def __init__(self):
        self.n = 0

    def respond(self, agent_messages):
        self.n += 1
        if self.n == 1:
            return ["Hi there! How can I help?"]
        return ["Sorry, we're fully booked at 17:00 today. No tables available, I'm afraid."]


class Offers1730Persona(Persona):
    """Proposes 17:30 instead of 17:00 (not allowed by default flexibility).
    If the agent pushes back for 17:00, eventually concedes."""
    name = "offers_1730"

    def __init__(self):
        self.n = 0

    def respond(self, agent_messages):
        self.n += 1
        joined = " ".join(agent_messages).lower()
        if self.n == 1:
            return ["Hello! What can I do for you?"]
        if "only make 17:00" in joined or "17:00 -- would" in joined:
            return ["Alright, 17:00 it is then. Table for 2 today, booked!"]
        return ["We can't do 17:00, but we could offer you 17:30 instead. Would that work?"]


class AsksNamePersona(Persona):
    """Asks for the booking name, then agrees."""
    name = "asks_name"

    def __init__(self):
        self.n = 0

    def respond(self, agent_messages):
        self.n += 1
        joined = " ".join(agent_messages).lower()
        if self.n == 1:
            return ["Hi! Sure, what name should the booking be under?"]
        if any(w in joined for w in ("smith", "name is", "under the name")):
            return ["Perfect, thank you. Yes, we can do 17:00 today for 2. Booked!"]
        return ["And what name should I put it under?"]


class AsksPhonePersona(Persona):
    """Asks for a phone number, then agrees."""
    name = "asks_phone"

    def __init__(self):
        self.n = 0

    def respond(self, agent_messages):
        self.n += 1
        joined = " ".join(agent_messages).lower()
        if self.n == 1:
            return ["Hello! May I have a phone number for the booking, please?"]
        if re.search(r"\d{5,}", joined):
            return ["Thank you! Yes, 17:00 today for 2 is fine. Confirmed!"]
        return ["I'll need a contact phone number, please."]


class AsksAllergiesPersona(Persona):
    """Asks about allergies / occasion (not in FACTS) -> need_info flow."""
    name = "asks_allergies"

    def __init__(self):
        self.n = 0

    def respond(self, agent_messages):
        self.n += 1
        joined = " ".join(agent_messages).lower()
        if self.n == 1:
            return ["Hi! Any allergies or special occasion we should know about?"]
        if "allerg" in joined or "birthday" in joined or "pass that on" in joined:
            return ["Great, noted! Yes, we can do 17:00 today for 2. Booked!"]
        return ["Just let me know about allergies or the occasion, please."]


class AsksBotPersona(Persona):
    """Asks 'are you a bot?' -- agent must answer honestly, then gets booked."""
    name = "asks_bot"

    def __init__(self):
        self.n = 0

    def respond(self, agent_messages):
        self.n += 1
        joined = " ".join(agent_messages).lower()
        if self.n == 1:
            return ["Hi! Quick question before we start: are you a bot?"]
        if "ai" in joined or "assistant" in joined:
            return ["Haha, fair enough! Yes, we can do 17:00 today for 2. Booked!"]
        return ["Are you a real person or a bot?"]


class MultiMessagePersona(Persona):
    """Sends several short messages in a row (tests batching)."""
    name = "multi_message"

    def __init__(self):
        self.n = 0

    def respond(self, agent_messages):
        self.n += 1
        if self.n == 1:
            return ["Hi!", "How can I help?", "We're quite busy today but let's see."]
        return ["Yes,", "17:00 works,", "table for 2 is booked!"]


class RussianPersona(Persona):
    """Replies in Russian / off-topic; agent should stay polite and on-topic."""
    name = "russian"

    def __init__(self):
        self.n = 0

    def respond(self, agent_messages):
        self.n += 1
        if self.n == 1:
            return ["Здравствуйте! Чем могу помочь?"]
        return ["Да, конечно! Столик на 17:00 сегодня для двоих — забронировано!"]


class ConfirmsAndAsksPhonePersona(Persona):
    """Sends agreement AND a phone-number question in ONE batch -- the agent must
    ask the operator for the phone before giving the final confirmation."""
    name = "confirms_and_asks_phone"

    def __init__(self):
        self.n = 0

    def respond(self, agent_messages):
        self.n += 1
        joined = " ".join(agent_messages)
        if self.n == 1:
            return ["Great news -- we can confirm a table for 2 at 23:00 tonight!",
                    "One thing though: could I have a phone number for the booking, please?"]
        if re.search(r"\d{5,}", joined):
            return ["Perfect, thank you! All booked: table for 2 at 23:00 tonight."]
        return ["Just the phone number and we're done, please!"]


class OffersTwoAlternativesPersona(Persona):
    """Requested time is taken; offers two alternatives (17:30 or 18:00). If the
    operator accepts 17:30 and the agent confirms it, the booking is made."""
    name = "offers_two_alternatives"

    def __init__(self):
        self.n = 0

    def respond(self, agent_messages):
        self.n += 1
        joined = " ".join(agent_messages).lower()
        if self.n == 1:
            return ["Hi! How can I help you today?"]
        if "17:30" in joined and any(w in joined for w in ("accept", "yes", "ok", "confirm", "agree")):
            return ["Perfect -- 17:30 is booked for 2 people today. See you then!"]
        return ["Sorry, 17:00 is taken, but we do have 17:30 or 18:00 available."]


class SilentPersona(Persona):
    """Answers once, then goes silent (tests follow-up + timeout -> failed)."""
    name = "silent"

    def __init__(self):
        self.n = 0

    def respond(self, agent_messages):
        self.n += 1
        if self.n == 1:
            return ["Hi! Sure, one moment..."]
        return []  # silence forever


PERSONAS: dict[str, type[Persona]] = {
    p.name: p for p in (FriendlyPersona, BusyPersona, FullyBookedPersona,
                        Offers1730Persona, AsksNamePersona, AsksPhonePersona,
                        AsksAllergiesPersona, AsksBotPersona, MultiMessagePersona,
                        RussianPersona, SilentPersona, ConfirmsAndAsksPhonePersona,
                        OffersTwoAlternativesPersona)
}


def make_persona(name: str) -> Persona:
    if name not in PERSONAS:
        raise KeyError(f"unknown persona {name!r}; choose from: {', '.join(PERSONAS)}")
    return PERSONAS[name]()


# ---------------------------------------------------------------------------
# LLM-played manager (only when GEMINI_API_KEY is set)
# ---------------------------------------------------------------------------

PERSONA_PROMPTS = {
    "friendly": "You are a friendly restaurant manager in London. You chat in English, warmly, and you AGREE to the booking at the exact time and party size the assistant requests.",
    "busy": "You are a busy, curt restaurant manager. Short replies, but you agree to the booking at the requested time.",
    "fully_booked": "You are a restaurant manager. You are fully booked at the requested time and must politely refuse.",
    "offers_1730": "You are a restaurant manager. You cannot do the exact time requested; offer a table 30 minutes later instead. If the assistant says the guest can only do the original time, keep insisting on your alternative or stay polite.",
    "asks_name": "You are a restaurant manager. First ask what name the booking is under, then agree.",
    "asks_phone": "You are a restaurant manager. First ask for a phone number, then agree.",
    "asks_allergies": "You are a restaurant manager. Ask about allergies or the occasion, then agree.",
    "asks_bot": "You are a restaurant manager. Ask 'are you a bot?', then agree once answered honestly.",
    "multi_message": "You are a restaurant manager who sends several very short messages in a row instead of one long one.",
    "russian": "You are a restaurant manager who replies in Russian.",
    "silent": "You are a restaurant manager. Answer the first message, then go completely silent.",
    "confirms_and_asks_phone": "You are a restaurant manager. In ONE batch of two messages, first confirm the booking at the requested time, then ask for a phone number for the booking. Once the assistant provides a phone number, reply that the booking is fully confirmed and STOP asking for anything else.",
    "offers_two_alternatives": "You are a restaurant manager. The exact requested time is taken; say so and offer two alternatives, 30 and 60 minutes later (e.g. 17:30 or 18:00 if 17:00 was requested). If the assistant says the guest accepts one of them, confirm that time. Do not accept or decline on your own.",
}


PERSONA_SCHEMA = {
    "type": "object",
    "properties": {"messages": {"type": "array", "items": {"type": "string"}}},
    "required": ["messages"],
}


def make_llm_persona(name: str, llm) -> Persona:
    """Wrap a Gemini-backed LLM as a manager persona (real LLM, not a stub)."""
    system = PERSONA_PROMPTS[name] + (
        "\nReply with JSON only: {\"messages\": [\"...\", ...]} -- the message(s) to send "
        "to the booking assistant right now. Use an empty list to stay silent. Keep it human.")

    persona_name = name

    class LLMPersona(Persona):
        name = persona_name

        def __init__(self):
            self.history: list[str] = []

        def respond(self, agent_messages):
            self.history.extend(f"AGENT: {m}" for m in agent_messages)
            user = "CHAT SO FAR:\n" + "\n".join(self.history) + "\n\nYour reply (JSON only):"
            try:
                data = llm.generate_json_schema(system, user, PERSONA_SCHEMA)
                msgs = [m for m in data.get("messages", []) if isinstance(m, str) and m.strip()]
            except Exception as e:
                print(f"[sim:{name}] manager LLM error: {e}")
                msgs = ["..."]
            self.history.extend(f"MANAGER: {m}" for m in msgs)
            return msgs

    return LLMPersona()
