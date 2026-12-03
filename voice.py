"""Voice support (optional): speech-to-text and text-to-speech with the SAME
GEMINI_API_KEY -- no extra keys.

Model names were taken from the official docs (ai.google.dev) and verified
against the live API with this key:
- STT: `gemini-4-hydrogen` (audio understanding; the dedicated
  `gemini-3.5-transcribe` is NOT in this key's model list) via files.upload +
  generate_content.
- TTS: `gemini-3.8-flash-tts` via the v1beta interactions API (voice "Kore"),
  per the "Text-to-speech generation" docs page.
Both are overridable via STT_MODEL / TTS_MODEL / TTS_VOICE env vars.

Outgoing voice: the LLM writes the text; TTS only reads that exact text;
ffmpeg converts the WAV to OGG/Opus for Telegram voice notes.
"""
from __future__ import annotations

import base64
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

VOICE_PREFIX = "[voice message, transcribed]: "
UNCLEAR_MARK = "[unclear - could not transcribe]"


def format_voice_transcript(text: str) -> str:
    return f"{VOICE_PREFIX}{text}"


def is_unclear_transcript(text: str) -> bool:
    t = text.strip().lower()
    return (not t) or UNCLEAR_MARK in t or t in ("[unclear]", "[inaudible]", "...")


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


def ffmpeg_command(wav_path: str | Path, ogg_path: str | Path) -> list[str]:
    """WAV -> OGG/Opus (Telegram voice note format)."""
    return ["ffmpeg", "-y", "-i", str(wav_path),
            "-c:a", "libopus", "-b:a", "32k", str(ogg_path)]


def wav_to_ogg_opus(wav_path: str | Path, ogg_path: str | Path) -> Path:
    if not ffmpeg_available():
        raise RuntimeError("ffmpeg not found on PATH (see README for Windows install)")
    subprocess.run(ffmpeg_command(wav_path, ogg_path), check=True,
                   capture_output=True)
    return Path(ogg_path)


class VoiceEngine:
    def __init__(self, api_key: str, stt_model: str = "gemini-4-hydrogen",
                 tts_model: str = "gemini-3.8-flash-tts", voice: str = "Kore",
                 max_retries: int = 5):
        if not api_key:
            raise RuntimeError("VoiceEngine requires GEMINI_API_KEY")
        from google import genai
        self._genai = genai
        self.client = genai.Client(api_key=api_key)                       # v1
        self.client_beta = genai.Client(api_key=api_key,
                                        http_options={"api_version": "v1beta"})
        self.stt_model = stt_model
        self.tts_model = tts_model
        self.voice = voice
        self.max_retries = max_retries

    def _retry(self, fn):
        last = None
        for attempt in range(1, self.max_retries + 1):
            try:
                return fn()
            except Exception as e:
                last = e
                s = str(e).lower()
                if "429" in s or "resource_exhausted" in s or "quota" in s:
                    wait = min(15 * attempt, 60)
                    print(f"[voice] rate limited, waiting {wait}s...")
                    time.sleep(wait)
                    continue
            if attempt < self.max_retries:
                time.sleep(min(2 ** attempt, 8))
        raise RuntimeError(f"voice call failed after {self.max_retries} attempts: {last}")

    def transcribe(self, audio_path: str | Path, mime: str = "audio/ogg") -> str:
        """Speech-to-text. Returns the transcript (may be '' if unclear)."""
        def _call():
            up = self.client.files.upload(file=str(audio_path), config={"mimeType": mime})
            resp = self.client.models.generate_content(
                model=self.stt_model,
                contents=["Transcribe this audio exactly, in its original language. "
                          "Output ONLY the transcript text, nothing else. "
                          "If you cannot understand the audio, output: [unclear]", up])
            return (resp.text or "").strip()
        return self._retry(_call)

    def synthesize(self, text: str, out_dir: str | Path | None = None) -> Path:
        """Text-to-speech reading EXACTLY `text`. Returns path to a WAV file."""
        def _call():
            inter = self.client_beta.interactions.create(
                model=self.tts_model,
                input=[{"type": "user_input",
                        "content": [{"type": "text", "text": text}]}],
                response_format={"type": "audio"},
                generation_config={"speech_config": [{"voice": self.voice}]},
            )
            data = inter.output_audio.data
            if not data:
                raise RuntimeError("TTS returned no audio")
            return base64.b64decode(data)
        pcm = self._retry(_call)
        out_dir = Path(out_dir or tempfile.mkdtemp(prefix="voice_"))
        out_dir.mkdir(parents=True, exist_ok=True)
        wav = out_dir / f"tts_{int(time.time()*1000)}.wav"
        wav.write_bytes(pcm)
        return wav

    def synthesize_ogg(self, text: str, out_dir: str | Path | None = None) -> Path:
        """TTS + ffmpeg -> OGG/Opus ready for Telegram voice notes."""
        wav = self.synthesize(text, out_dir)
        return wav_to_ogg_opus(wav, wav.with_suffix(".ogg"))
