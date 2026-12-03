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
