"""Transport interface with three implementations.

- ConsoleTransport:   DRY_RUN mode. Agent messages are printed, the human
                      types the manager's replies on stdin (batched: answers
                      are collected until ~4s of silence).
- SimulatorTransport: the "manager" is a persona (rule-based script, or an
                      LLM when a Gemini key is available -- see simulator.py).
- TelethonTransport:  LIVE mode over a real Telegram USER account (Telethon).
                      Never used when TARGET_USERNAME is empty (see main.py).
"""
from __future__ import annotations

import queue
import random
import tempfile
import threading
import time
from pathlib import Path
from typing import Protocol

from voice import UNCLEAR_MARK, format_voice_transcript


class Transport(Protocol):
    def send(self, text: str) -> None: ...
    def send_typing(self, seconds: float) -> None: ...
    def receive_batch(self, timeout: float) -> list[str]:
        """Wait up to `timeout` seconds; return all manager messages that
        arrived (batched after a short silence). Empty list = timeout."""
        ...
    @property
    def eof(self) -> bool: ...
    def close(self) -> None: ...


def human_typing_delay() -> float:
    """Short human-like pause before sending (1-3 s)."""
    return random.uniform(1.0, 3.0)


# ---------------------------------------------------------------------------
# Console (dry run)
# ---------------------------------------------------------------------------

class ConsoleTransport:
    """Dry run. A console line starting with 'voice:' simulates an incoming
    voice note (the rest of the line is its transcript)."""
    def __init__(self, batch_silence_s: float = 4.0, out=print, voice_engine=None):
        self.batch_silence_s = batch_silence_s
        self._out = out
        self._voice = voice_engine
        self.last_batch_voice = False
        self._q: queue.Queue[str | None] = queue.Queue()
        self._eof = False
        self._reader = threading.Thread(target=self._read_stdin, daemon=True)
        self._reader.start()

    def _read_stdin(self) -> None:
        try:
            for line in iter(input, None):  # type: ignore[arg-type]
                self._q.put(line)
        except (EOFError, KeyboardInterrupt):
            pass
        self._q.put(None)  # EOF marker

    @property
    def eof(self) -> bool:
        return self._eof

    def read_line(self, timeout: float | None = None) -> str | None:
        """Read one line from the same stdin queue (used by the operator, so
        there is only ever one consumer of stdin). None on EOF."""
        try:
            item = self._q.get(timeout=timeout) if timeout else self._q.get()
        except queue.Empty:
            return None
        if item is None:
            self._eof = True
            return None
        return item

    def send(self, text: str) -> None:
        self._out(f"\n>>> AGENT: {text}\n")

    def send_voice(self, text: str) -> None:
        """Dry/sim voice: print [voice]; with a real VoiceEngine also synthesize
        a local audio file so it can be played back."""
        self._out(f"\n>>> AGENT [voice note]: {text}\n")
        if self._voice is not None:
            try:
                wav = self._voice.synthesize(text)
                self._out(f"    (synthesized voice file: {wav})")
            except Exception as e:
                self._out(f"    (voice synthesis failed, text only: {e})")

    def send_typing(self, seconds: float) -> None:
        self._out(f"    (agent is typing for {seconds:.1f}s...)")
        time.sleep(seconds)

    def receive_batch(self, timeout: float) -> list[str]:
        msgs: list[str] = []
        voice_flags: list[bool] = []
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                item = self._q.get(timeout=remaining)
            except queue.Empty:
                break
            if item is None:
                self._eof = True
                break
            line = item.strip()
            if line.lower() in ("quit", "exit"):
                self._eof = True
                break
            if not line:
                continue
            msgs.append(self._maybe_voice(line, voice_flags))
            # batching: keep collecting until `batch_silence_s` of silence
            while True:
                try:
                    nxt = self._q.get(timeout=self.batch_silence_s)
                except queue.Empty:
                    break
                if nxt is None:
                    self._eof = True
                    break
                if nxt.strip():
                    msgs.append(self._maybe_voice(nxt.strip(), voice_flags))
            break
        self.last_batch_voice = any(voice_flags)
        return msgs

    def _maybe_voice(self, line: str, flags: list[bool]) -> str:
        if line.lower().startswith("voice:"):
            flags.append(True)
            self._out(f"<<< MANAGER [voice note] (transcript: {line[6:].strip()})")
            return format_voice_transcript(line[6:].strip())
        flags.append(False)
        return line

    def close(self) -> None:
        pass


# ---------------------------------------------------------------------------
# Simulator (LLM- or script-played manager)
# ---------------------------------------------------------------------------

class SimulatorTransport:
    """The manager is driven by a persona object with:
        persona.respond(agent_messages: list[str]) -> list[str]  (may be empty = silence)
    Sent manager messages are queued and returned by receive_batch after a
    short silence, mimicking a human typing several messages in a row."""

    def __init__(self, persona, batch_silence_s: float = 4.0, out=print, voice_engine=None):
        self.persona = persona
        self.batch_silence_s = batch_silence_s
        self._out = out
        self._voice = voice_engine
        self.last_batch_voice = False
        self._pending: list[str] = []
        self._eof = False

    @property
    def eof(self) -> bool:
        return self._eof

    def send(self, text: str) -> None:
        self._out(f"\n>>> AGENT: {text}\n")
        for reply in self.persona.respond([text]):
            self._pending.append(reply)

    def send_voice(self, text: str) -> None:
        """Simulated voice note: print [voice]; synthesize a local file if a
        VoiceEngine is available."""
        self._out(f"\n>>> AGENT [voice note]: {text}\n")
        if self._voice is not None:
            try:
                wav = self._voice.synthesize(text)
                self._out(f"    (synthesized voice file: {wav})")
            except Exception as e:
                self._out(f"    (voice synthesis failed, text only: {e})")
        for reply in self.persona.respond([f"[voice note]: {text}"]):
            self._pending.append(reply)

    def send_typing(self, seconds: float) -> None:
        time.sleep(min(seconds, 1.0))  # keep simulations fast

    def receive_batch(self, timeout: float) -> list[str]:
        if self._pending:
            time.sleep(min(self.batch_silence_s, 1.0))  # "silence" before batch
            pending, self._pending = self._pending, []
            msgs: list[str] = []
            voice = False
            for m in pending:
                if m.startswith("[voice]"):
                    voice = True
                    t = m[len("[voice]"):].strip()
                    self._out(f"<<< MANAGER [voice note] (transcript: {t})")
                    msgs.append(format_voice_transcript(t))
                else:
                    self._out(f"<<< MANAGER: {m}")
                    msgs.append(m)
            self.last_batch_voice = voice
            return msgs
        return []  # persona stays silent -> caller applies reply timeout

    def close(self) -> None:
        pass


# ---------------------------------------------------------------------------
# Telethon (live, real Telegram user account) -- imported lazily so that
# dry/sim modes work without telethon installed or credentials present.
# ---------------------------------------------------------------------------

class TelethonTransport:
    def __init__(self, api_id: str, api_hash: str, session_name: str,
                 target_username: str, batch_silence_s: float = 4.0, voice_engine=None):
        if not target_username:
            raise ValueError("TelethonTransport refuses to start: TARGET_USERNAME is empty")
        from telethon import TelegramClient
        self.target = target_username.lstrip("@")
        self.batch_silence_s = batch_silence_s
        self.client = TelegramClient(session_name, int(api_id), api_hash)
        self._last_id = 0
        self._voice = voice_engine
        self.last_batch_voice = False

    async def _start(self):
        await self.client.start()
        self._entity = await self.client.get_entity(self.target)

    def _run(self, coro):
        return self.client.loop.run_until_complete(coro)

    def send(self, text: str) -> None:
        self._run(self.client.send_message(self._entity, text))

    def send_voice(self, text: str) -> None:
        """TTS the exact text and send it as a Telegram voice note (OGG/Opus)."""
        if self._voice is None:
            raise RuntimeError("voice engine not configured")
        ogg = self._voice.synthesize_ogg(text)
        self._run(self.client.send_file(self._entity, str(ogg), voice_note=True))

    def send_typing(self, seconds: float) -> None:
        async def _t():
            async with self.client.action(self._entity, "typing"):
                await __import__("asyncio").sleep(seconds)
        self._run(_t())

    def receive_batch(self, timeout: float) -> list[str]:
        deadline = time.monotonic() + timeout
        msgs: list[str] = []
        voice = False
        while time.monotonic() < deadline:
            batch = self._run(self.client.get_messages(self._entity, limit=20))
            for m in batch:
                if m.id > self._last_id and not m.out:
                    self._last_id = max(self._last_id, m.id)
                    if m.voice and self._voice is not None:
                        voice = True
                        path = self._run(m.download_media(file=tempfile.mkdtemp(prefix="voice_in_")))
                        transcript = self._voice.transcribe(path)
                        if not transcript.strip():
                            transcript = UNCLEAR_MARK
                        msgs.append(format_voice_transcript(transcript))
                    elif m.text:
                        msgs.append(m.text)
            if msgs:
                # batching: wait for a short silence before answering
                end = time.monotonic() + self.batch_silence_s
                while time.monotonic() < end:
                    more = self._run(self.client.get_messages(self._entity, limit=5, min_id=self._last_id))
                    fresh = [m.text for m in more if m.id > self._last_id and m.text and not m.out]
                    if fresh:
                        msgs.extend(fresh)
                        self._last_id = max(m.id for m in more)
                        end = time.monotonic() + self.batch_silence_s
                    else:
                        break
                break
            time.sleep(2)
        self.last_batch_voice = voice
        return msgs

    @property
    def eof(self) -> bool:
        return False

    def close(self) -> None:
        self._run(self.client.disconnect())




# ---------------------------------------------------------------------------
# BotTransport (live mode as a Telegram BOT via python-telegram-bot).
#
# Why python-telegram-bot: it is the most mature asyncio library for bots on
# Python 3.11+ (handlers, polling, chat actions, voice notes) and much simpler
# for bot tokens than Telethon, which stays untouched for the user-account mode.
#
# A bot CANNOT message first: the manager must open the bot and press /start.
# Flow: /start -> wait_for_start() returns -> agent sends its LLM-written opening
# message -> normal conversation. /start itself is never passed to the agent.
# ---------------------------------------------------------------------------

BUSY_REPLY = ("Hello! A booking conversation is already in progress right now -- "
              "please try again in a little while. Thank you!")


class BotTransport:
    def __init__(self, bot_token: str, allowed_username: str = "",
                 batch_silence_s: float = 4.0, out=print, voice_engine=None):
        if not bot_token:
            raise ValueError("BotTransport refuses to start: BOT_TOKEN is empty")
        self.bot_token = bot_token          # NEVER printed or logged
        self.allowed_username = (allowed_username or "").lstrip("@")
        if not self.allowed_username:
            out("[bot] WARNING: ALLOWED_USERNAME is empty -- anyone who presses /start "
                "can start a booking session.")
        self.batch_silence_s = batch_silence_s
        self._out = out
        self._voice = voice_engine
        self._q: queue.Queue[tuple] = queue.Queue()
        self._active_chat_id: int | None = None
        self._app = None
        self._loop = None
        self._loop_ready = threading.Event()
        self._stop = threading.Event()
        self.last_batch_voice = False
        self.start_in_batch = False
        self.eof = False
        # observable side effects (also used by offline tests)
        self.sent_log: list[tuple[int, str]] = []
        self.busy_replies: list[int] = []
        self.rejected: list[tuple[int, str]] = []

    # -- incoming message handling (pure logic, unit-testable offline) -------
    @staticmethod
    def _is_start_command(text: str | None) -> bool:
        """'/start', '/start <payload>', '/start@BotName', '/start@BotName payload',
        any case -- all count as the start command. Payload is discarded."""
        t = (text or "").strip()
        if not t:
            return False
        first = t.split()[0].lower()
        return first == "/start" or first.startswith("/start@")

    def _handle_incoming(self, chat_id: int, username: str, text: str | None,
                         voice: bool = False) -> None:
        if self._is_start_command(text):
            if self._active_chat_id is not None:
                self.busy_replies.append(chat_id)
                self._safe_send_text(chat_id, BUSY_REPLY)
                return
            if self.allowed_username and username != self.allowed_username:
                self.rejected.append((chat_id, username))
                self._out(f"[bot] /start from @{username or chat_id} rejected "
                          f"(ALLOWED_USERNAME=@{self.allowed_username})")
                return
            self._active_chat_id = chat_id
            self._q.put(("start", chat_id))
            return
        if chat_id != self._active_chat_id:
            return  # only the active session chat is served
        self._q.put(("voice_msg" if voice else "msg", chat_id, text or ""))

    def wait_for_start(self, timeout: float | None = None) -> None:
        """Block until the manager presses /start. The agent sends nothing before."""
        self._out("[bot] waiting for /start from the manager... (the agent will begin "
                  "the conversation only after that)")
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                raise TimeoutError("no /start received")
            try:
                ev = self._q.get(timeout=remaining)
            except queue.Empty:
                raise TimeoutError("no /start received")
            if ev[0] == "start":
                self._out(f"[bot] /start received (chat {ev[1]}); conversation begins.")
                return
            # anything else before /start is ignored

    def end_session(self) -> None:
        self._active_chat_id = None

    # -- Transport interface --------------------------------------------------
    def send(self, text: str) -> None:
        self._safe_send_text(self._active_chat_id, text)

    def send_typing(self, seconds: float) -> None:
        self._safe_send_action(self._active_chat_id, "typing", seconds)

    def send_voice(self, text: str) -> None:
        if self._voice is None:
            raise RuntimeError("voice engine not configured")
        ogg = self._voice.synthesize_ogg(text)
        self._safe_send_voice(self._active_chat_id, str(ogg))

    def receive_batch(self, timeout: float) -> list[str]:
        msgs: list[str] = []
        voice = False
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                ev = self._q.get(timeout=remaining)
            except queue.Empty:
                break
            if ev[0] == "start":
                self.start_in_batch = True   # surfaced to the agent loop, never as text
                continue
            if ev[0] in ("msg", "voice_msg"):
                if ev[0] == "voice_msg":
                    voice = True
                msgs.append(ev[2])
                while True:  # batching: collect until short silence
                    try:
                        nxt = self._q.get(timeout=self.batch_silence_s)
                    except queue.Empty:
                        break
                    if nxt[0] in ("msg", "voice_msg"):
                        if nxt[0] == "voice_msg":
                            voice = True
                        msgs.append(nxt[2])
                break
        self.last_batch_voice = voice
        return msgs

    def close(self) -> None:
        self._stop.set()  # the polling loop polls this flag with asyncio.sleep

    # -- sending helpers (recorded for tests; sent for real when polling) -----
    def _safe_send_text(self, chat_id, text: str) -> None:
        if chat_id is None:
            return
        self.sent_log.append((chat_id, text))
        print(f"[bot] >>> sent to chat {chat_id}: {text}", flush=True)
        if self._loop is not None and self._app is not None:
            import asyncio
            asyncio.run_coroutine_threadsafe(
                self._app.bot.send_message(chat_id=chat_id, text=text), self._loop)

    def _safe_send_action(self, chat_id, action: str, seconds: float) -> None:
        if chat_id is None or self._loop is None or self._app is None:
            return
        import asyncio
        async def _t():
            await self._app.bot.send_chat_action(chat_id=chat_id, action=action)
            await asyncio.sleep(seconds)
        asyncio.run_coroutine_threadsafe(_t(), self._loop)

    def _safe_send_voice(self, chat_id, ogg_path: str) -> None:
        if chat_id is None:
            return
        self.sent_log.append((chat_id, f"[voice note file] {ogg_path}"))
        if self._loop is not None and self._app is not None:
            import asyncio
            asyncio.run_coroutine_threadsafe(
                self._app.bot.send_voice(chat_id=chat_id, voice=open(ogg_path, "rb")),
                self._loop)

    # -- real polling (only started in --mode bot) -----------------------------
    def start_polling(self) -> None:
        import asyncio
        from telegram.ext import Application, CommandHandler, MessageHandler, filters
        self._app = Application.builder().token(self.bot_token).build()

        async def _on_start(update, context):
            # CommandHandler("start") matches /start, /start <payload>, /start@Bot ...
            # the payload is deliberately NOT forwarded to the agent
            msg = update.message
            if msg is None or msg.chat is None:
                return
            username = msg.from_user.username if msg.from_user else ""
            print(f"[bot] update: chat={msg.chat_id} user=@{username} type=command "
                  f"text='/start'", flush=True)
            self._handle_incoming(msg.chat_id, username, "/start")

        async def _on_update(update, context):
            msg = update.message
            if msg is None or msg.chat is None:
                return
            username = msg.from_user.username if msg.from_user else ""
            mtype = "voice" if msg.voice else ("text" if msg.text else "other")
            snippet = (msg.text or "")[:30]
            # INFO log for every incoming update (never logs the token)
            print(f"[bot] update: chat={msg.chat_id} user=@{username} "
                  f"type={mtype} text={snippet!r}", flush=True)
            if msg.voice and self._voice is not None:
                f = await context.bot.get_file(msg.voice.file_id)
                path = await f.download_to_drive()
                transcript = self._voice.transcribe(str(path))
                if not transcript.strip():
                    transcript = UNCLEAR_MARK
                self._handle_incoming(msg.chat_id, username,
                                      format_voice_transcript(transcript), voice=True)
            else:
                self._handle_incoming(msg.chat_id, username, msg.text or "")

        async def _on_error(update, context):
            err = context.error
            name = type(err).__name__
            print(f"[bot] ERROR: {name}: {err}", flush=True)
            if name == "Conflict":
                print("[bot] FATAL: 409 Conflict -- another process is already polling "
                      "this bot token. Stop the other process.", flush=True)
            elif name == "Unauthorized":
                print("[bot] FATAL: 401 Unauthorized -- BOT_TOKEN is invalid/revoked.",
                      flush=True)

        self._app.add_handler(CommandHandler("start", _on_start))
        self._app.add_handler(MessageHandler(filters.VOICE, _on_update))
        self._app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, _on_update))
        self._app.add_error_handler(_on_error)

        def _run():
            async def _main():
                self._loop = asyncio.get_running_loop()
                await self._app.initialize()
                await self._app.start()
                me = await self._app.bot.get_me()   # confirms token + gets username
                # only printed AFTER initialize/start succeeded; never the token
                print(f"[bot] polling started as @{me.username} (id {me.id})",
                      flush=True)
                # drop_pending_updates=False: consume whatever Telegram already queued
                await self._app.updater.start_polling(
                    allowed_updates=["message"], drop_pending_updates=False)
                self._loop_ready.set()
                # MUST be a non-blocking async wait: threading.Event.wait() here
                # would freeze this event loop and polling would never consume
                while not self._stop.is_set():
                    await asyncio.sleep(0.2)
                await self._app.updater.stop()
                await self._app.stop()
                await self._app.shutdown()
            try:
                asyncio.run(_main())
            except Exception as e:
                # loud, never swallowed: Conflict / Unauthorized / network errors
                print(f"[bot] FATAL polling loop error: {type(e).__name__}: {e}",
                      flush=True)
                self._loop_ready.set()  # unblock waiters
                raise

        threading.Thread(target=_run, daemon=True).start()
        self._loop_ready.wait(timeout=30)
