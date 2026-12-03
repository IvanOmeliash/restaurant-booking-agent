"""LLM layer.

- GeminiLLM: Google Gemini via the official `google-genai` SDK, structured
  JSON output (response_mime_type="application/json" + response_schema),
  with retries on malformed JSON / transient errors.
- StubLLM: deterministic rule-based stand-in used ONLY when GEMINI_API_KEY
  is not set, so the project can be run and tested without a key. With a
  real key, every message to the manager is written by Gemini.

Both implement:  generate_json(system_prompt, user_prompt, ctx) -> dict
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# Structured turn context shared by both backends
# ---------------------------------------------------------------------------

@dataclass
class TurnContext:
    facts: dict[str, str]
    date_human: str          # e.g. "Wednesday 2 December"
    time_human: str          # e.g. "17:00"
    now_human: str           # current London date/time
    history: list[dict] = field(default_factory=list)   # {"role": "agent"|"manager", "text": str}
    operator_answers: list[str] = field(default_factory=list)
    state: str = "INIT"
    turn_number: int = 0


TURN_SCHEMA = {
    "type": "object",
    "properties": {
        "reply": {"type": "string"},
        "understood": {"type": "string"},
        "decided": {"type": "string"},
        "status": {"type": "string", "enum": ["negotiating", "confirmed", "failed", "need_info"]},
        "missing_info": {"type": "string"},
    },
    "required": ["reply", "understood", "decided", "status", "missing_info"],
}

REQUIRED_KEYS = {"reply", "understood", "decided", "status", "missing_info"}
VALID_STATUSES = {"negotiating", "confirmed", "failed", "need_info"}


class LLMError(Exception):
    pass


def parse_turn_json(raw: str) -> dict:
    """Parse and validate the LLM's JSON turn. Raises LLMError on problems."""
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        raise LLMError(f"malformed JSON from LLM: {e}") from e
    if not isinstance(data, dict):
        raise LLMError("LLM returned a non-object JSON")
    missing = REQUIRED_KEYS - set(data)
    if missing:
        raise LLMError(f"LLM JSON missing keys: {sorted(missing)}")
    if data["status"] not in VALID_STATUSES:
        raise LLMError(f"invalid status {data['status']!r}")
    for k in REQUIRED_KEYS:
        if not isinstance(data[k], str):
            raise LLMError(f"key {k!r} must be a string")
    return data


# ---------------------------------------------------------------------------
# Gemini backend (official google-genai SDK)
# ---------------------------------------------------------------------------

def _is_rate_limit(err: Exception) -> bool:
    s = str(err).lower()
    return "429" in s or "resource_exhausted" in s or "quota" in s or "rate" in s


class GeminiLLM:
    def __init__(self, api_key: str, model: str, max_retries: int = 5):
        if not api_key:
            raise LLMError("GeminiLLM requires an API key")
        from google import genai
        from google.genai import types
        self._types = types
        self.client = genai.Client(api_key=api_key)
        self.model = model
        self.max_retries = max_retries

    def _call(self, system_prompt: str, user_prompt: str, schema: dict,
              temperature: float = 0.4) -> str:
        """One API call with polite retries: on 429/quota (free-tier per-minute
        limits) wait longer and try again; on malformed JSON retry briefly."""
        last_err: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = self.client.models.generate_content(
                    model=self.model,
                    contents=user_prompt,
                    config=self._types.GenerateContentConfig(
                        system_instruction=system_prompt,
                        response_mime_type="application/json",
                        response_schema=schema,
                        temperature=temperature,
                    ),
                )
                return resp.text
            except Exception as e:
                last_err = e
                if _is_rate_limit(e):
                    wait = min(15 * attempt, 60)   # 15s, 30s, 45s, 60s...
                    print(f"[llm] rate limited (429/quota), waiting {wait}s before retry "
                          f"{attempt}/{self.max_retries}...")
                    time.sleep(wait)
                    continue
            if attempt < self.max_retries:
                time.sleep(min(2 ** attempt, 8))
        raise LLMError(f"Gemini failed after {self.max_retries} attempts: {last_err}")

    def generate_json(self, system_prompt: str, user_prompt: str,
                      ctx: TurnContext | None = None) -> dict:
        return parse_turn_json(self._call(system_prompt, user_prompt, TURN_SCHEMA))

    def generate_json_schema(self, system_prompt: str, user_prompt: str, schema: dict) -> dict:
        """Generic structured-JSON call (used e.g. by the LLM-played manager)."""
        return json.loads(self._call(system_prompt, user_prompt, schema, temperature=0.8))


# ---------------------------------------------------------------------------
# Stub backend (no API key): deterministic rule-based "LLM" for testing
# ---------------------------------------------------------------------------

_TIME_RE = re.compile(r"\b([01]?\d|2[0-3]):([0-5]\d)\b")

_AGREE_RE = re.compile(r"\b(yes|sure|ok|okay|confirmed|booked|you're booked|it's booked|"
                       r"table is yours|see you|sounds good|deal|забронировано|договорились|да|так)\b"
                       r"|we can(?!'?t)", re.I)
_POSTPONE_RE = re.compile(r"\b(one moment|hold on|just a (sec|moment|minute)|wait|подождите|секунду)\b", re.I)
_DECLINE_RE = re.compile(r"\b(fully booked|no tables|no availability|can't accommodate|cannot accommodate|"
                         r"we're full|no space)\b", re.I)


class StubLLM:
    """Rule-based stand-in for Gemini, used only when GEMINI_API_KEY is unset.

    It composes messages from FACTS (never invents) and always returns the
    same JSON turn structure, so the whole pipeline can be exercised offline.
    """

    def __init__(self):
        self._followups = 0

    def generate_json(self, system_prompt: str, user_prompt: str,
                      ctx: TurnContext | None = None) -> dict:
        if ctx is None:
            raise LLMError("StubLLM needs a TurnContext")
        f = ctx.facts
        restaurant = f["RESTAURANT_NAME"]
        size = f["PARTY_SIZE"]
        btime = f["BOOKING_TIME"]
        date_str = ctx.date_human
        manager_msgs = [m["text"] for m in ctx.history if m["role"] == "manager"]
        last = " ".join(manager_msgs[-3:]).lower() if manager_msgs else ""
        last_msg = manager_msgs[-1] if manager_msgs else ""

        def turn(reply, understood, decided, status, missing=""):
            return {"reply": reply, "understood": understood, "decided": decided,
                    "status": status, "missing_info": missing}

        if not manager_msgs:
            reply = (f"Hello! I hope you're well. I'm calling on behalf of a guest who would "
                     f"like to book a table for {size} at {restaurant} today, {date_str}, "
                     f"at {btime}. Would that be possible, please?")
            return turn(reply, "No messages yet; opening the conversation.",
                        "Ask politely for a table for the party at the requested time.",
                        "negotiating")

        # 1) Honesty about being an AI (only if the LAST message asks about it)
        if re.search(r"\b(bot|robot|ai|automat\w*)\b", last_msg, re.I) and "?" in last_msg:
            return turn("Yes, honestly: I'm an AI assistant booking on behalf of the guest. "
                        "Is there anything else I can help with?",
                        "Manager asked whether I am a bot/AI.",
                        "Answer honestly that I am an AI assistant.", "negotiating")

        # 2) Fully booked -> fail politely
        if _DECLINE_RE.search(last):
            return turn("I understand, thank you for letting me know. I'll pass that on to the guest. Goodbye!",
                        "Manager says there is no availability.",
                        "End the conversation politely; booking failed.", "failed")

        # 3) Clear agreement -> confirm with ALL required fields (check the LAST
        #    manager message so earlier questions in the batch don't shadow it)
        if _AGREE_RE.search(last_msg) and not _POSTPONE_RE.search(last_msg):
            reply = (f"Wonderful, thank you very much! Just to confirm the booking: "
                     f"{restaurant}, {date_str}, at {btime}, a table for {size}. "
                     f"We shall look forward to it. Have a lovely day!")
            return turn(reply, "Manager clearly agreed to the booking.",
                        "Confirm, restating restaurant, date, time and party size.", "confirmed")

        # 4) Manager proposed a different time
        proposed = {f"{int(h):02d}:{m}" for h, m in _TIME_RE.findall(last)} - {btime}
        if proposed and not _AGREE_RE.search(last_msg):
            t = sorted(proposed)[0]
            flex = f.get("ALLOWED_FLEXIBILITY", "none")
            rejected = any(t in a or any(w in a.lower() for w in
                           ("do not accept", "not accept", "decline", "reject"))
                           for a in ctx.operator_answers)
            if rejected:
                return turn(f"I'm afraid the guest can only make {btime} -- would that still be "
                            f"possible, please?", f"Operator rejected the offer of {t}.",
                            "Ask again for the original time.", "negotiating")
            return turn("", f"Manager proposed {t} instead of {btime}.",
                        "Time differs and flexibility is '" + flex + "'; cannot accept -> ask operator.",
                        "need_info",
                        f"The restaurant offered {t} instead of {btime} (allowed flexibility: {flex}). "
                        f"Should the guest accept {t}?")

        # 4) Requests for info: answer from FACTS or operator answers, else need_info
        def operator_answer_for(pattern):
            for a in reversed(ctx.operator_answers):
                m = re.search(pattern, a, re.I)
                if m:
                    return m.group(1).strip()
            return None

        if any(w in last for w in ("name", "surname", "under what name", "booking name")):
            name = f.get("BOOKING_NAME", "(not provided)")
            if name == "(not provided)":
                name = operator_answer_for(r"A:\s*(.+)") or ""
            if name and name != "(not provided)":
                return turn(f"Of course -- the booking is under the name {name}.",
                            "Manager asked for the booking name.",
                            f"Answered with name: {name}.", "negotiating")
            return turn("", "Manager asked for the booking name.",
                        "BOOKING_NAME is empty -> ask the operator.", "need_info",
                        "What name should the booking be under?")
        if any(w in last for w in ("phone", "number", "contact", "call you")):
            phone = f.get("BOOKING_PHONE", "(not provided)")
            if phone == "(not provided)":
                phone = operator_answer_for(r"(\d[\d\s+()-]{4,}\d)") or ""
            if phone and phone != "(not provided)":
                return turn(f"Certainly, you can reach us on {phone}.",
                            "Manager asked for a phone number.",
                            f"Answered with phone: {phone}.", "negotiating")
            return turn("", "Manager asked for a phone number.",
                        "BOOKING_PHONE is empty -> ask the operator.", "need_info",
                        "What phone number should we give the restaurant?")
        if any(w in last for w in ("allerg", "intoleran", "diet", "occasion", "birthday",
                                   "anniversary", "celebrat", "card", "payment")):
            ans = operator_answer_for(r"A:\s*(.+)")
            if ans:
                return turn(f"Thank you, I'll pass that on: {ans}.",
                            "Manager asked for extra guest details; operator provided them.",
                            f"Relayed operator's answer: {ans}.", "negotiating")
            return turn("", "Manager asked for extra guest details not in FACTS.",
                        "Not in FACTS -> say we will check and ask the operator.", "need_info",
                        f"The restaurant asked: {manager_msgs[-1][:120]} "
                        "What should I tell them?")

        # 6) Fallback: polite nudge restating the request
        return turn(f"Thank you! Just to make sure I understood correctly: you can offer a table "
                    f"for {size} at {restaurant} today, {date_str}, at {btime} -- is that right, please?",
                    "Manager replied but without a clear yes/no.",
                    "Politely restate the request and ask for confirmation.", "negotiating")


def make_llm(gemini_api_key: str, gemini_model: str):
    """Factory: real Gemini when a key is configured, stub otherwise."""
    if gemini_api_key:
        return GeminiLLM(gemini_api_key, gemini_model)
    return StubLLM()
