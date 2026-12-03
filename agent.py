"""The booking agent: state machine, prompt building, turn logic, validation.

State machine:  INIT -> ASKED -> NEGOTIATING -> (CONFIRMED | FAILED)
                plus a NEED_INFO sub-state (ask operator, then continue).

Every manager-facing message is written by the LLM (rule 1); the only
exception is a safe fallback if the LLM itself errors out.
"""
from __future__ import annotations

import re

from clock import london_now, today_london, format_date_human, format_datetime_human
from llm import TurnContext, LLMError
from transport import human_typing_delay

STATES = ("INIT", "ASKED", "NEGOTIATING", "CONFIRMED", "FAILED")

_TIME_RE = re.compile(r"\b([01]?\d|2[0-3]):([0-5]\d)\b")
# also catch "17.30" style; normalized to HH:MM
_ALT_TIME_RE = re.compile(r"\b([01]?\d|2[0-3])[.:]([0-5]\d)\b")


def _norm_time(h: str, m: str) -> str:
    return f"{int(h):02d}:{m}"
_APPROVE_RE = re.compile(r"\b(yes|accept|ok|okay|fine|agree|go ahead|approved|that works)\b", re.I)
_NEGATE_RE = re.compile(r"\b(no|not|don't|dont|do not|decline|reject)\b", re.I)
_PHONE_Q_RE = re.compile(r"\b(phone|number|contact|call you)\b", re.I)
_NAME_Q_RE = re.compile(r"\b(name|surname|under what)\b", re.I)
_EXTRA_Q_RE = re.compile(r"\b(allerg|intoleran|diet|occasion|birthday|anniversary|celebrat|card|payment)\b", re.I)

SYSTEM_PROMPT = """You are a polite, well-mannered British English assistant booking a
restaurant table on behalf of a guest. You chat with the restaurant manager in English.

HARD RULES:
1. Write every message yourself, naturally and politely (British manners). Never invent facts.
2. You may ONLY use facts from the FACTS block below. If the manager asks for anything
   not in FACTS (phone, name, allergies, occasion, card details, ...), reply honestly that
   you will check with the guest and come back shortly, set status "need_info" and put the
   exact question for the operator in "missing_info".
3. If the manager proposes a different time or conditions, do NOT accept and do NOT
   decline on your own. Set status "need_info", put the exact alternatives in
   "missing_info" (e.g. "Manager offers 17:30 or 18:00 instead of 17:00. Accept one, or
   decline?"), and write ONE short polite holding message as "reply" (thank them, say you
   will check with the guest and come straight back). Never mention internal config,
   "flexibility", rules or limits to the manager -- use natural phrasing like
   "let me check with my guest". If an AGREED_TIME is present in FACTS, that is the time
   the guest accepted; confirm THAT time.
4. If asked whether you are a bot/AI, answer honestly: you are an AI assistant booking on
   behalf of the guest.
5. Date and time are given to you in the prompt (computed in code, Europe/London). Never
   guess them. Booking time is BOOKING_TIME from FACTS, date is DATE below.
6. Only set status "confirmed" when the manager has CLEARLY agreed. When confirming, your
   final message MUST restate: restaurant name, date (e.g. "Wednesday 2 December"), time
   (e.g. "17:00") and number of people.
7. Do not loop forever; keep replies short and human.
8. If the manager's last message is a voice-note transcript marked unclear/empty, do NOT
   guess what was said: politely ask them to repeat it or type it instead.

Reply ONLY with JSON matching this schema:
{"reply": "message to send to the manager, or empty string if nothing to send",
 "understood": "what you understood from the manager's last message",
 "decided": "what you decided and why",
 "status": "negotiating | confirmed | failed | need_info",
 "missing_info": "the exact question for the operator, if status is need_info"}
"""


def build_user_prompt(ctx: TurnContext) -> str:
    facts_lines = "\n".join(f"- {k}: {v}" for k, v in ctx.facts.items())
    history_lines = "\n".join(
        f"{'AGENT' if m['role'] == 'agent' else 'MANAGER'}: {m['text']}" for m in ctx.history
    ) or "(no messages yet)"
    operator_lines = "\n".join(f"- {a}" for a in ctx.operator_answers) or "(none)"
    return f"""FACTS (the only facts you may use):
{facts_lines}

DATE (today, Europe/London, from code): {ctx.date_human}
CURRENT LONDON DATE/TIME (from code): {ctx.now_human}

CHAT HISTORY (oldest first):
{history_lines}

OPERATOR ANSWERS (info given by the human operator this session):
{operator_lines}

STATE: {ctx.state}   TURN: {ctx.turn_number}

Now decide the next turn and reply with the JSON only."""


def validate_confirmation(text: str, restaurant: str, date_human: str,
                          booking_time: str, party_size: int,
                          agreed_time: str | None = None) -> list[str]:
    """Return the list of missing required fields in a confirmation message.
    Empty list = valid. Checks: restaurant, date, AGREED time (falls back to
    BOOKING_TIME), party size."""
    time_to_check = agreed_time or booking_time
    missing = []
    low = text.lower()
    if restaurant.lower() not in low:
        missing.append("restaurant name")
    if date_human.lower() not in low:
        # also accept "2 December" style without the weekday
        day_month = " ".join(date_human.split()[1:])  # drop the weekday
        if day_month.lower() not in low:
            missing.append("date")
    if time_to_check not in text:
        missing.append(f"time ({time_to_check})")
    # party size must appear as an explicit party ("for 2"/"for two",
    # "2 people"/"two people", ...), not just any standalone digit
    # (the "2" in "2 December" is not a party size)
    word = _NUMBER_WORDS.get(party_size, "")
    size_alt = rf"{party_size}|{word}" if word else str(party_size)
    party_re = rf"(?:for|of)\s+(?:{size_alt})\b|\b(?:{size_alt})\s+(?:people|guests|persons|diners)\b"
    if not re.search(party_re, low):
        missing.append("party size")
    return missing


_NUMBER_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six",
                 7: "seven", 8: "eight", 9: "nine", 10: "ten", 11: "eleven", 12: "twelve"}


class BookingAgent:
    def __init__(self, cfg, llm, transport, operator, logger):
        self.cfg = cfg
        self.llm = llm
        self.transport = transport
        self.operator = operator
        self.logger = logger
        self.state = "INIT"
        self.turns = 0
        self.history: list[dict] = []
        self.operator_answers: list[str] = []
        self._extra_facts: dict[str, str] = {}
        self._followups_sent = 0
        self.last_batch_voice = False
        self.agreed_time: str | None = None   # set when the operator accepts an alternative

    # -- prompt helpers ----------------------------------------------------
    def _facts(self) -> dict[str, str]:
        from config import build_facts
        return build_facts(self.cfg, self._extra_facts)

    def _ctx(self) -> TurnContext:
        d = today_london()
        facts = self._facts()
        if self.agreed_time:
            facts["AGREED_TIME"] = self.agreed_time
        return TurnContext(
            facts=facts,
            date_human=format_date_human(d),
            time_human=self.cfg.booking_time,
            now_human=format_datetime_human(london_now()),
            history=list(self.history),
            operator_answers=list(self.operator_answers),
            state=self.state,
            turn_number=self.turns,
        )

    def _build_prompts(self, ctx: TurnContext) -> tuple[str, str]:
        return SYSTEM_PROMPT, build_user_prompt(ctx)

    # -- main loop ----------------------------------------------------------
    def run(self, persistent: bool = False) -> str:
        """persistent=True (bot mode): after FAILED the conversation re-opens when
        the manager writes again (history kept, no new opening); after CONFIRMED the
        run returns (the caller handles polite replies / a fresh /start)."""
        self._turn()  # opening message
        while True:
            if self.state in ("CONFIRMED", "FAILED") and not persistent:
                break
            msgs = self.transport.receive_batch(timeout=self.cfg.reply_timeout_s)
            self.last_batch_voice = getattr(self.transport, "last_batch_voice", False)
            start_flag = getattr(self.transport, "start_in_batch", False)
            if hasattr(self.transport, "start_in_batch"):
                self.transport.start_in_batch = False
            if persistent and self.state == "CONFIRMED":
                break  # caller decides: polite reply or fresh session on /start
            if not msgs and not start_flag:
                if self.transport.eof:
                    print("[agent] input closed; ending session.")
                    if self.state != "CONFIRMED":
                        self.state = "FAILED"
                        self.logger.log("sent", "(session ended by input close)",
                                        decided="Input closed before confirmation.", status="failed")
                    break
                if not self._handle_timeout(persistent):
                    break
                continue
            if persistent and self.state == "FAILED":
                # re-open the same conversation (unless the turn cap is reached)
                if self.turns >= self.cfg.max_turns:
                    self._closing_line()
                    break
                self.state = "NEGOTIATING"
                self.logger.log("received", msgs[-1] if msgs else "(manager wrote again after FAILED)",
                                understood="Manager contacted again after the session FAILED.",
                                decided="Re-opening the same conversation: history kept, "
                                        "no new opening message, status back to negotiating.",
                                status="negotiating")
                print("[agent] re-opened conversation after FAILED")
            for m in msgs:
                self.history.append({"role": "manager", "text": m})
            self._last_batch_size = len(msgs)
            self._turn()
            if persistent and self.state == "FAILED" and self.turns >= self.cfg.max_turns:
                self._closing_line()
                break
        print(f"\n[agent] session finished with status: {self.state}")
        return self.state

    def _closing_line(self) -> None:
        """One polite LLM-written closing line when the turn cap is reached."""
        ctx = self._ctx()
        system, user = self._build_prompts(ctx)
        system += ("\nThe conversation has reached its turn limit. Write ONE short polite "
                   "closing line to the manager (thank them, say you must go now).")
        try:
            data = self.llm.generate_json(system, build_user_prompt(ctx), ctx)
            text = data["reply"] or "Thank you very much for your time -- I must go now. Goodbye!"
        except LLMError:
            text = "Thank you very much for your time -- I must go now. Goodbye!"
        self._send(text)
        self.history.append({"role": "agent", "text": text})
        self.logger.log("sent", text, decided="Turn cap reached; polite closing line.",
                        status="failed")

    def answer_politely(self, msgs: list[str]) -> None:
        """After CONFIRMED: answer further manager messages with at most one short
        polite line (agreed facts only) or stay silent. Status never changes."""
        for m in msgs:
            self.history.append({"role": "manager", "text": m})
        self._last_batch_size = len(msgs)
        ctx = self._ctx()
        system, _ = self._build_prompts(ctx)
        system += ("\nThe booking is already CONFIRMED. Reply with at most ONE short polite "
                   "line using only the agreed facts, or an empty reply if no reply is needed.")
        try:
            data = self.llm.generate_json(system, build_user_prompt(ctx), ctx)
        except LLMError as e:
            print(f"[agent] LLM error in polite reply: {e}")
            return
        if data["reply"]:
            self._send(data["reply"])
            self.history.append({"role": "agent", "text": data["reply"]})
            self.logger.log("sent", data["reply"], understood=data["understood"],
                            decided=data["decided"], status="confirmed")

    def _handle_timeout(self, persistent: bool = False) -> bool:
        """No reply for reply_timeout_s: send ONE polite follow-up, then FAILED.
        In persistent mode keep listening afterwards (a later message re-opens)."""
        if self._followups_sent == 0:
            self._followups_sent += 1
            self._send("Hello, just a gentle follow-up in case my last message didn't come "
                       "through -- is the table still available, please?")
            self.state = "NEGOTIATING" if self.state == "ASKED" else self.state
            return True
        self.state = "FAILED"
        self.logger.log("sent", "(no reply after follow-up; giving up)",
                        decided="Manager silent after one follow-up.", status="failed")
        print("[agent] no reply after follow-up; marking failed.")
        return persistent  # persistent: keep listening for a re-open

    # -- code-side enforcement of rule 3 (counter-offers / flexibility) -----
    def _enforce_flexibility(self, data: dict) -> dict:
        """If the manager proposed alternative times, the agent must NEVER accept or
        decline on its own and must NEVER set failed: it must ask the operator
        (need_info). An alternative may only be confirmed if an operator answer
        EXPLICITLY approves it; that time then becomes the agreed time."""
        if self.state == "CONFIRMED":
            return data  # never re-negotiate a confirmed booking
        flex = self.cfg.allowed_flexibility_min
        base = self.agreed_time or self.cfg.booking_time
        bh, bm = map(int, base.split(":"))
        all_manager = [m["text"] for m in self.history if m["role"] == "manager"]
        if self.agreed_time and self._last_batch_size:
            # once a time is agreed, only NEW messages can propose alternatives
            scan = all_manager[-self._last_batch_size:]
        else:
            scan = all_manager
        manager_text = " ".join(scan)
        proposed = ({_norm_time(h, m) for h, m in _ALT_TIME_RE.findall(manager_text)}
                    - {base, self.cfg.booking_time})

        def within(t: str) -> bool:
            if flex is None:
                return False
            h, m = map(int, t.split(":"))
            return abs((h * 60 + m) - (bh * 60 + bm)) <= flex

        bad = sorted(t for t in proposed if not within(t))
        if not bad:
            return data
        answers_only = [a.split(" A: ", 1)[-1] for a in self.operator_answers]
        if any(_NEGATE_RE.search(a) for a in answers_only):
            return data  # operator explicitly declined -> LLM may end with FAILED
        for a in answers_only:
            for t in bad:
                if t in a and _APPROVE_RE.search(a):
                    self.agreed_time = t   # operator accepted an alternative
                    return data
        alts = ", ".join(bad)
        return {"reply": "", "understood": data["understood"],
                "decided": f"Code guard: manager offered {alts} instead of {base}; not "
                           f"operator-approved -> must ask the operator (need_info), "
                           f"never accept/decline/failed on its own.",
                "status": "need_info",
                "missing_info": f"Manager offers {alts} instead of {base}. "
                                f"Accept one of these, or decline?"}

    # -- code-side rule: no final confirmation while an info question in the
    #    latest manager batch is still unanswered (rule 2) ------------------
    def _unanswered_info_question(self) -> str | None:
        """Look at the LATEST batch of manager messages. If it contains a question
        about information not in FACTS (phone/name/allergies/occasion/card...)
        and no operator answer covers it, return the operator question."""
        facts = self._facts()
        msgs = [m["text"] for m in self.history if m["role"] == "manager"]
        if self._last_batch_size:
            msgs = msgs[-self._last_batch_size:]
        if not msgs:
            return None
        text = " ".join(msgs)

        def answered(pattern: str) -> bool:
            return any(re.search(pattern, a, re.I) for a in self.operator_answers)

        if _PHONE_Q_RE.search(text) \
                and facts.get("BOOKING_PHONE", "(not provided)") == "(not provided)" \
                and not answered(r"\d[\d\s+()-]{4,}\d"):
            return "What phone number should we give the restaurant?"
        if _NAME_Q_RE.search(text) \
                and facts.get("BOOKING_NAME", "(not provided)") == "(not provided)" \
                and not answered(r"A:\s*\w"):
            return "What name should the booking be under?"
        if _EXTRA_Q_RE.search(text) and not answered(r"A:\s*\S"):
            return f"The restaurant asked: {msgs[-1][:120]} What should I tell them?"
        return None

    # -- code-side rule: never confirm on an unclear voice note --------------
    def _enforce_unclear_voice(self, data: dict) -> dict:
        from voice import UNCLEAR_MARK, VOICE_PREFIX
        msgs = [m["text"] for m in self.history if m["role"] == "manager"]
        if self._last_batch_size:
            msgs = msgs[-self._last_batch_size:]
        if not msgs:
            return data
        unclear = [m for m in msgs if m.startswith(VOICE_PREFIX) and UNCLEAR_MARK in m]
        clear = [m for m in msgs if not (m.startswith(VOICE_PREFIX) and UNCLEAR_MARK in m)]
        if unclear and not clear and data["status"] == "confirmed":
            return {"reply": data["reply"], "understood": data["understood"],
                    "decided": "Code guard: last batch is an unclear voice note; must not "
                               "confirm on a guess, ask the manager to repeat or type.",
                    "status": "negotiating", "missing_info": ""}
        return data

    # -- one agent turn -----------------------------------------------------
    def _turn(self) -> None:
        self.turns += 1
        if self.turns > self.cfg.max_turns:
            self.state = "FAILED"
            self.logger.log("sent", "(max turns reached; giving up)",
                            decided=f"Exceeded {self.cfg.max_turns} agent turns.", status="failed")
            print(f"[agent] max turns ({self.cfg.max_turns}) reached; status=failed")
            return

        ctx = self._ctx()
        system, user = self._build_prompts(ctx)
        try:
            data = self.llm.generate_json(system, user, ctx)
        except LLMError as e:
            # safe fallback on LLM error (allowed by rule 1)
            print(f"[agent] LLM error: {e}")
            data = {"reply": "I'm sorry, I'm having a technical hiccup -- I'll come back to "
                             "you in a moment, please.",
                    "understood": "", "decided": f"LLM error fallback: {e}",
                    "status": "negotiating", "missing_info": ""}
        data = self._enforce_flexibility(data)
        data = self._enforce_unclear_voice(data)
        # code-side rule: a batch containing BOTH an agreement AND an unanswered
        # info question must NOT end in a bare confirmation -> ask the operator first
        q = self._unanswered_info_question()
        if q and data["status"] == "confirmed":
            print(f"[agent] code guard: batch has an unanswered info question; "
                  f"forcing need_info before confirming.")
            data = {"reply": "", "understood": data["understood"],
                    "decided": f"Code guard: unanswered info question in the same batch "
                               f"as the agreement -> ask the operator first.",
                    "status": "need_info", "missing_info": q}

        status = data["status"]
        if status == "need_info" and data["missing_info"]:
            # send ONE short polite holding message to the manager FIRST; if the LLM
            # returned an empty reply, regenerate once to get a holding message
            holding = data["reply"]
            if not holding.strip():
                ctx2 = self._ctx()
                sys2 = system + ("\nYour previous reply was empty. Write ONE short polite "
                                 "holding message to the manager now: thank them and say you "
                                 "will check with the guest and come straight back. Do not "
                                 "mention internal rules, flexibility or config.")
                try:
                    d2 = self.llm.generate_json(sys2, build_user_prompt(ctx2), ctx2)
                    holding = d2["reply"]
                except LLMError:
                    holding = ""
                if not holding.strip():
                    holding = ("Thank you, let me just check with the guest and "
                               "I'll come straight back to you.")  # safe fallback
            self._send(holding)
            self.history.append({"role": "agent", "text": holding})
            self.logger.log("sent", holding, understood=data["understood"],
                            decided=data["decided"] + " (holding message)",
                            status="need_info")
            answer = self.operator.ask(data["missing_info"])
            self.operator_answers.append(f"Q: {data['missing_info']} A: {answer}")
            self._extra_facts[f"OPERATOR_ANSWER_{len(self.operator_answers)}"] = answer
            self.logger.log("received", data["missing_info"],
                            understood=data["understood"], decided=data["decided"],
                            status="need_info")
            self._turn()  # continue the conversation with the new fact
            return

        if status == "confirmed":
            missing = validate_confirmation(
                data["reply"], self.cfg.restaurant_name,
                format_date_human(today_london()),
                self.cfg.booking_time, self.cfg.party_size,
                agreed_time=self.agreed_time)
            if missing:
                print(f"[agent] confirmation missing {missing}; regenerating once.")
                ctx2 = self._ctx()
                system2 = system + ("\nIMPORTANT: your previous confirmation was missing: "
                                    + ", ".join(missing) + ". Regenerate it including ALL of: "
                                    f"restaurant name, date ({ctx2.date_human}), time "
                                    f"({self.agreed_time or self.cfg.booking_time}), party size ({self.cfg.party_size}).")
                try:
                    data = self.llm.generate_json(system2, build_user_prompt(ctx2), ctx2)
                    status = data["status"]
                except LLMError as e:
                    print(f"[agent] regeneration failed: {e}")

        # log received messages from this batch (0 on the opening turn)
        if self._last_batch_size:
            batch = [m["text"] for m in self.history
                     if m["role"] == "manager"][-self._last_batch_size:]
        else:
            batch = []
        for m in batch:
            self.logger.log("received", m, understood=data["understood"],
                            decided=data["decided"], status=status)

        if data["reply"]:
            # voice rule: reply by voice ONLY if the manager's last batch was a
            # voice note and VOICE_ENABLED; the final confirmation is ALWAYS
            # also sent as text
            sent_voice = False
            if (self.cfg.voice_enabled and self.last_batch_voice
                    and hasattr(self.transport, "send_voice")):
                try:
                    self.transport.send_voice(data["reply"])
                    sent_voice = True
                    self.logger.log("sent", f"[voice note] {data['reply']}",
                                    understood=data["understood"],
                                    decided=data["decided"] + " (sent as voice note)",
                                    status=status)
                except Exception as e:
                    print(f"[agent] voice send failed, falling back to text: {e}")
            if not sent_voice or status == "confirmed":
                self._send(data["reply"])
            self.history.append({"role": "agent", "text": data["reply"]})
            if not sent_voice:
                self.logger.log("sent", data["reply"], understood=data["understood"],
                                decided=data["decided"], status=status)

        # state transitions
        if status == "confirmed":
            self.state = "CONFIRMED"
        elif status == "failed":
            self.state = "FAILED"
        elif self.state == "INIT":
            self.state = "ASKED" if data["reply"] else "NEGOTIATING"
        elif self.state == "ASKED":
            self.state = "NEGOTIATING"

    _last_batch_size = 0

    def _send(self, text: str) -> None:
        self.transport.send_typing(human_typing_delay())
        self.transport.send(text)
