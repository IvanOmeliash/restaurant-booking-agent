# restaurant-booking-agent

An autonomous AI agent that books a restaurant table over Telegram. It chats with the
restaurant manager as a Telegram **user account** (Telethon), asks politely (British
manners) for a table for 2 at the configured time today in London, reacts to everything
the manager says, and confirms the booking in the chat. No agent frameworks (no
LangChain/LangGraph), no booking services — just the Gemini LLM, plain Python and a
small state machine that is meant to be explainable in an interview.

## Quick start (no Telegram needed)

```bash
py -m pip install -r requirements.txt
copy .env.example .env        # Windows; on Linux/macOS: cp .env.example .env
# edit .env and set only: GEMINI_API_KEY=...   (get one at https://aistudio.google.com/app/apikey)
py main.py --mode sim --persona friendly      # LLM agent vs LLM-played manager
py main.py --mode sim --persona all           # all personas + pass/fail summary
py main.py --mode dry                         # you type the manager's replies in the console
```

`GEMINI_MODEL` defaults to `gemini-2.5-flash`. Every sim run prints which LLM is used
for the agent and for the manager. Decision logs land in `logs/<run>/decision_log.md`
and `decision_log.jsonl`.

Without `GEMINI_API_KEY` the project runs on a deterministic stub LLM (testing only);
**live mode refuses to start without a real key**.

## How it works

```
main.py ──► agent.py (state machine: INIT→ASKED→NEGOTIATING→CONFIRMED|FAILED, +NEED_INFO)
                │  prompt = system rules + FACTS + London date/time (from code) + chat history
                ▼
             llm.py ── GeminiLLM (google-genai, structured JSON, polite 429 retries)
                │  returns {reply, understood, decided, status, missing_info}
                ▼
          transport.py ── ConsoleTransport (dry) | SimulatorTransport (sim) | TelethonTransport (live)
                │
          logger.py ── decision_log.jsonl + decision_log.md (one row per message)
          human_operator.py ── console Q&A when info is missing from FACTS
```

Rules enforced **in code** (not just in the prompt): only FACTS may be used (unknown
requests → `need_info` → operator console); alternative times accepted only within
`ALLOWED_FLEXIBILITY` and only with explicit operator approval (code guard); a batch
containing both an agreement and an unanswered info question must not end in a bare
confirmation (code guard); honest "I am an AI assistant" if asked; date/time computed
with `zoneinfo` Europe/London; final confirmation must contain restaurant, date, time
and party size (validated, regenerated once); refusal to start if today's `BOOKING_TIME`
in London has already passed; max 20 agent turns; one follow-up after `REPLY_TIMEOUT_SECONDS`
of silence, then `failed`; live mode refuses to run when `TARGET_USERNAME` is empty.

## Live mode (real Telegram)

1. Log in at https://my.telegram.org with the phone number of the **user account** the
   agent will use (not a bot). Under "API development tools" create an app and copy
   `api_id` / `api_hash` into `.env` as `TELEGRAM_API_ID` / `TELEGRAM_API_HASH`.
2. Set `TARGET_USERNAME` (the manager's username), `DRY_RUN=false`, `GEMINI_API_KEY`.
3. `py main.py --mode live` — Telethon asks for a login code on first run and creates
   `booking_agent.session` (gitignored). Test against a **second account you own**,
   never a real restaurant.

## Bot mode (no user account / phone number needed)

`--mode bot` runs the agent as a Telegram **bot** via `python-telegram-bot`
(chosen because it is the most mature asyncio bot library for Python 3.11+ and
simplest with bot tokens; the Telethon user-account mode above is untouched).

1. In Telegram, open **@BotFather**, send `/newbot`, pick a name, and copy the
   token into `.env` as `BOT_TOKEN` (never printed or logged by this project).
   Optionally set `ALLOWED_USERNAME` to restrict who may press Start (empty =
   anyone; a warning is printed).
2. `py main.py --mode bot` — prints `waiting for /start...` and sends nothing until
   then.
3. From a **second Telegram account** (the "manager"), open your bot and press
   **Start**. The agent then begins the conversation itself with its LLM-written
   opening message (table for 2 at `BOOKING_TIME` today, London).

**Limitation (honest):** a bot *cannot* message a user first — Telegram forbids it.
The manager must press Start; only then can the agent open the conversation. This
is the standard, documented workaround. While a session is active, another /start
gets a polite "already in progress" reply; after the session ends
(CONFIRMED/FAILED/timeout) a new /start starts a fresh one. All other rules are
unchanged: FACTS-only, need_info via the console operator, flexibility and
unanswered-question guards, 20-turn cap, one follow-up after the reply timeout,
batching, typing action, decision logs, passed-booking-time refusal, and the
optional voice notes (`VOICE_ENABLED=true`).

## Tests

```bash
py -m pytest tests/ -q        # 25 tests: date/time, guards, confirmation validation, config
```

## Optional: voice messages

Set `VOICE_ENABLED=true` in `.env`. Uses the **same `GEMINI_API_KEY`** for both
directions — no extra keys. Model names come from the official docs and were
verified live against this key:

- **STT** (incoming voice notes): `STT_MODEL=gemini-4-hydrogen` (audio understanding;
  the dedicated `gemini-3.5-transcribe` is not in this key's model list).
  The note is downloaded, transcribed, and fed to the agent as
  `[voice message, transcribed]: <text>`; the transcript is in the decision log.
  Empty/unclear transcripts are never guessed — a code guard blocks confirmation and
  the agent politely asks the manager to repeat or type.
- **TTS** (outgoing): `TTS_MODEL=gemini-3.8-flash-tts` via the v1beta interactions API,
  voice `TTS_VOICE=Kore`. The LLM still writes the text; TTS only reads that exact
  text. ffmpeg converts the WAV to OGG/Opus, sent via Telethon with `voice_note=True`.

Behaviour: the agent replies **by voice only if the manager sent a voice note first**
(otherwise text); the final confirmation (restaurant, date, time, party size) is
**always also sent as text**. In dry/sim modes, prefix a console line with `voice:` to
simulate an incoming voice note, or start a persona message with `[voice]`; outgoing
voice prints `[voice note]` and writes a local WAV.

### Installing ffmpeg on Windows

```powershell
winget install --id Gyan.FFmpeg --accept-source-agreements --accept-package-agreements
# then add to PATH (adjust version) and open a NEW terminal:
setx PATH "%PATH%;%LOCALAPPDATA%\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-9.1-full_build\bin"
ffmpeg -version    # verify
```

(Alternative: download a static build from https://ffmpeg.org/download.html and add
its `bin` folder to PATH.)

## Known limitations (honest)

- **Live Telethon mode has never been executed** in this environment (no Telegram
  credentials); the code is written and guarded but untested against the real API.
- All real-Gemini evidence so far comes from **short simulated chats** (≤ ~6 turns).
  Longer negotiations, very off-topic managers, or managers switching language mid-chat
  may still trip the LLM.
- The code-side guards cover time-flexibility and unanswered info questions; other
  rule violations (e.g. inventing a fact) rely on the prompt plus the FACTS block only.
- The stub LLM and scripted personas are keyword-based approximations — they prove the
  state machine and guards, not dialogue quality.
- Console dry mode shares one stdin between "manager" lines and operator answers; for
  scripted demos use `--mode sim` instead.
- Voice: STT/TTS round trip and WAV→OGG/Opus conversion were verified locally with the
  real key and real ffmpeg, and a voice-first dry run was executed; but **sending an
  actual Telegram voice note (`voice_note=True`) has never been tested** — live
  Telethon mode remains unrun (no Telegram credentials). Incoming real voice-note
  download+transcribe over Telegram is likewise untested.
