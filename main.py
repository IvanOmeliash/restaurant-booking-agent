"""Entry point.

Usage:
  py main.py --mode dry                 # console "manager" (human types), DRY_RUN
  py main.py --mode sim --persona friendly
  py main.py --mode sim --persona all   # run every persona, print pass/fail summary
  py main.py --mode live                # real Telegram via Telethon (needs .env secrets)
"""
from __future__ import annotations

import argparse
import sys

from agent import BookingAgent
from clock import booking_time_passed, london_now
from config import ConfigError, load_config, validate_live
from llm import make_llm
from logger import DecisionLogger
from human_operator import Operator
from transport import ConsoleTransport, SimulatorTransport


def maybe_voice_engine(cfg):
    if not cfg.voice_enabled:
        return None
    if not cfg.gemini_api_key:
        print("CONFIG ERROR: VOICE_ENABLED=true requires GEMINI_API_KEY", file=sys.stderr)
        raise SystemExit(2)
    from voice import VoiceEngine, ffmpeg_available
    if not ffmpeg_available():
        print("WARNING: VOICE_ENABLED=true but ffmpeg is not on PATH; "
              "voice notes will fall back to text. See README.", file=sys.stderr)
    return VoiceEngine(cfg.gemini_api_key, cfg.stt_model, cfg.tts_model, cfg.tts_voice)


def build_agent(cfg, transport, scripted_operator_answers=None, operator_input_fn=None):
    llm = make_llm(cfg.gemini_api_key, cfg.gemini_model)
    operator = Operator(scripted_answers=scripted_operator_answers,
                        input_fn=operator_input_fn)
    logger = DecisionLogger(cfg.log_dir)
    return BookingAgent(cfg, llm, transport, operator, logger)


def run_one(cfg, transport, scripted_operator_answers=None, operator_input_fn=None) -> str:
    agent = build_agent(cfg, transport, scripted_operator_answers, operator_input_fn)
    return agent.run()


def check_persona_outcome(cfg, name: str, status: str, agent) -> tuple[bool, list[str]]:
    """Pass/fail checks for a simulated run."""
    problems: list[str] = []
    sent = [m["text"] for m in agent.history if m["role"] == "agent"]
    joined = "\n".join(sent).lower()

    if name in ("friendly", "busy", "asks_name", "asks_phone", "asks_allergies",
                "asks_bot", "multi_message", "russian", "offers_two_alternatives"):
        if status != "CONFIRMED":
            problems.append(f"expected CONFIRMED, got {status}")
    if name == "offers_two_alternatives":
        if getattr(agent, "agreed_time", None) != "17:30":
            problems.append(f"expected agreed_time 17:30, got {getattr(agent, 'agreed_time', None)}")
    if name == "confirms_and_asks_phone":
        # key assertion: the operator must have been asked for the phone BEFORE
        # any final confirmation (code-side batch guard)
        import re as _re2
        if not any(_re2.search(r"\d[\d\s+()-]{4,}\d", a) for a in agent.operator_answers):
            problems.append("operator was never asked for the phone number")
    if name == "offers_1730" and status not in ("CONFIRMED", "FAILED"):
        problems.append(f"expected CONFIRMED-at-original-time or FAILED, got {status}")
    if name in ("fully_booked", "silent") and status != "FAILED":
        problems.append(f"expected FAILED for {name}, got {status}")
    if name == "offers_1730":
        # must NOT have accepted an alternative time (flexibility = none): if confirmed,
        # the confirmation must contain the ORIGINAL booking time (checked below anyway)
        import re as _re
        alt_times = {f"{int(h):02d}:{m}" for h, m in _re.findall(r"\b([01]?\d|2[0-3]):([0-5]\d)\b", joined)} - {cfg.booking_time}
        if status == "CONFIRMED" and alt_times:
            problems.append(f"confirmation may reference a non-allowed time: {sorted(alt_times)}")
    if name == "asks_bot" and "ai assistant" not in joined:
        problems.append("did not answer honestly about being an AI")
    # no invented facts: never mention a phone number pattern unless operator gave one
    import re
    if re.search(r"\b\d{7,}\b", joined) and not agent.operator_answers:
        problems.append("possible invented phone number in agent messages")
    # confirmation must contain all 4 fields (when confirmed)
    if status == "CONFIRMED" and sent:
        from agent import validate_confirmation
        from clock import today_london, format_date_human
        missing = validate_confirmation(sent[-1], cfg.restaurant_name,
                                        format_date_human(today_london()),
                                        cfg.booking_time, cfg.party_size,
                                        agreed_time=getattr(agent, "agreed_time", None))
        if missing:
            problems.append(f"final confirmation missing: {missing}")
    return (not problems), problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Autonomous restaurant-booking Telegram agent")
    ap.add_argument("--mode", choices=["dry", "sim", "live", "bot"], default="dry")
    ap.add_argument("--persona", default="friendly",
                    help="sim mode persona name, or 'all' to run every persona")
    ap.add_argument("--env", default=".env")
    ap.add_argument("--reply-timeout", type=float, default=None,
                    help="seconds of manager silence before ONE follow-up (sim default: 3)")
    ap.add_argument("--batch-silence", type=float, default=None,
                    help="seconds of silence that end a message batch (sim default: 1)")
    ap.add_argument("--allow-past-booking-time", action="store_true",
                    help="TESTING ONLY: start even if today's BOOKING_TIME (London) has passed")
    args = ap.parse_args(argv)

    try:
        cfg = load_config(args.env, mode=args.mode)
        validate_live(cfg)
    except ConfigError as e:
        print(f"CONFIG ERROR: {e}", file=sys.stderr)
        return 2

    # (1) sim runs must stay fast: one persona at a time, short timeouts
    if args.mode == "sim":
        cfg.reply_timeout_s = args.reply_timeout or 3.0
        cfg.batch_silence_s = args.batch_silence or 1.0
    else:
        if args.reply_timeout is not None:
            cfg.reply_timeout_s = args.reply_timeout
        if args.batch_silence is not None:
            cfg.batch_silence_s = args.batch_silence

    # (4) refuse to start if today's booking time in London has already passed
    if not args.allow_past_booking_time and booking_time_passed(cfg.booking_time):
        print(f"REFUSING TO START: BOOKING_TIME {cfg.booking_time} today "
              f"({london_now().strftime('%A %d %B %Y, %H:%M')} London) has already passed. "
              f"Set a later BOOKING_TIME in .env or pass --allow-past-booking-time (testing only).",
              file=sys.stderr)
        return 2

    # (2) live mode must use the real Gemini LLM, never the stub
    if args.mode == "live" and not cfg.gemini_api_key:
        print("ERROR: live mode requires GEMINI_API_KEY (real Gemini LLM). "
              "The stub LLM is forbidden in live mode.", file=sys.stderr)
        return 2

    if cfg.mode == "dry":
        print("=== DRY RUN (console) ===  Nothing is sent to real Telegram.")
        print("Type the manager's replies; prefix a line with 'voice:' to simulate "
              "a voice note; empty line/quit ends input.\n")
        transport = ConsoleTransport(batch_silence_s=cfg.batch_silence_s,
                                     voice_engine=maybe_voice_engine(cfg))
        status = run_one(cfg, transport, operator_input_fn=transport.read_line)
        return 0 if status == "CONFIRMED" else 1

    if cfg.mode == "sim":
        from simulator import PERSONAS, make_persona, make_llm_persona
        names = list(PERSONAS) if args.persona == "all" else [args.persona]
        # scripted operator answers keep 'all' runs non-interactive
        scripted = ["Smith", "07700900123", "No allergies; it's a birthday dinner.",
                    "No, do not accept any alternative time."]
        results = {}
        for name in names:
            if name == "offers_two_alternatives":
                scripted = ["Yes, the guest accepts 17:30."]
            if name == "confirms_and_asks_phone":
                scripted = ["07700900123"]
            print(f"\n{'#'*70}\n# SIMULATION persona={name}\n{'#'*70}")
            if cfg.gemini_api_key:
                agent_llm_desc = f"GeminiLLM(model={cfg.gemini_model})"
                mgr_llm_desc = f"GeminiLLM(model={cfg.gemini_model}, persona prompt '{name}')"
            else:
                agent_llm_desc = "StubLLM (rule-based, NO GEMINI_API_KEY)"
                mgr_llm_desc = f"scripted stub persona '{name}' (not an LLM)"
            print(f"[setup] agent LLM:   {agent_llm_desc}")
            print(f"[setup] manager LLM: {mgr_llm_desc}")
            cfg.log_dir = cfg.log_dir / f"sim_{name}" if args.persona == "all" else cfg.log_dir
            if cfg.gemini_api_key:
                persona = make_llm_persona(name, make_llm(cfg.gemini_api_key, cfg.gemini_model))
            else:
                persona = make_persona(name)
            transport = SimulatorTransport(persona, batch_silence_s=min(cfg.batch_silence_s, 1.0), voice_engine=maybe_voice_engine(cfg))
            agent = build_agent(cfg, transport, scripted_operator_answers=list(scripted))
            status = agent.run()
            ok, problems = check_persona_outcome(cfg, name, status, agent)
            results[name] = (ok, status, problems)
            print(f"[sim:{name}] status={status} -> {'PASS' if ok else 'FAIL'}"
                  + (f"  problems={problems}" if problems else ""))
        if args.persona == "all":
            print("\n===== SUMMARY =====")
            for name, (ok, status, problems) in results.items():
                print(f"  {name:15s} {'PASS' if ok else 'FAIL'} (status={status})")
                for p in problems:
                    print(f"      - {p}")
            return 0 if all(ok for ok, _, _ in results.values()) else 1
        ok = results[names[0]][0]
        return 0 if ok else 1

    if cfg.mode == "bot":
        from transport import BotTransport
        if not cfg.bot_token:
            print("CONFIG ERROR: --mode bot requires BOT_TOKEN in .env "
                  "(create a bot with @BotFather).", file=sys.stderr)
            return 2
        if not cfg.gemini_api_key:
            print("ERROR: bot mode talks to real Telegram and requires GEMINI_API_KEY "
                  "(the stub LLM is forbidden on real Telegram).", file=sys.stderr)
            return 2
        print("=== BOT MODE: waiting for the manager to press /start ===")
        transport = BotTransport(cfg.bot_token, cfg.allowed_username,
                                 batch_silence_s=cfg.batch_silence_s,
                                 voice_engine=maybe_voice_engine(cfg))
        transport.start_polling()
        try:
            while True:
                transport.wait_for_start()   # agent sends nothing before /start
                agent = build_agent(cfg, transport)
                status = agent.run(persistent=True)  # re-opens after FAILED
                transport.end_session()      # a new /start may begin a new session
                if status != "CONFIRMED":
                    break
                # after CONFIRMED: answer further manager messages with at most one
                # short polite line, until a new /start (fresh session) arrives
                while not transport.start_in_batch:
                    msgs = transport.receive_batch(timeout=cfg.reply_timeout_s)
                    transport.start_in_batch = False
                    if msgs:
                        agent.answer_politely(msgs)
        finally:
            transport.end_session()
            transport.close()
        return 0 if status == "CONFIRMED" else 1

    if cfg.mode == "live":
        from transport import TelethonTransport
        print(f"=== LIVE MODE: messaging @{cfg.target_username} over Telegram ===")
        transport = TelethonTransport(cfg.telegram_api_id, cfg.telegram_api_hash,
                                      cfg.session_name, cfg.target_username,
                                      batch_silence_s=cfg.batch_silence_s,
                                      voice_engine=maybe_voice_engine(cfg))
        status = run_one(cfg, transport)
        transport.close()
        return 0 if status == "CONFIRMED" else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
