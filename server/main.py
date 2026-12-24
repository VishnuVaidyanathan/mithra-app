"""
Reflex Core Continuum — FastAPI Server
=======================================
Wraps the RCC Python library and calls the Claude API.
The frontend never touches Claude directly; all AI calls go through here.

Run:
    pip install -r requirements.txt
    uvicorn server.main:app --reload          # from the repo root
    # or from inside server/:
    cd server && uvicorn main:app --reload --port 8000

Endpoints:
    POST /process   — run one conversation turn through RCC + Claude
    POST /reset     — reset a session
    POST /tick      — advance decay timer between turns
    GET  /hunger    — read Mithra's hunger (its one open question)
    POST /hunger    — creator only: set the question, report work or learning
    GET  /health    — health check
    GET  /          — serves the frontend (frontend/index.html)
"""
from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import sys
import time
import uuid
from pathlib import Path

# Load .env file if present (local dev)
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent / ".env")
except ImportError:
    pass
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

# Make the repo root importable (works from any working directory)
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import anthropic
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from rcc import ReflexCoreContinuum
from rcc.core.hunger import HungerLayer, DEFAULT_FEED


# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

app = FastAPI(title="Reflex Core Continuum", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

FRONTEND_DIR = ROOT / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


# ---------------------------------------------------------------------------
# Session store
# ---------------------------------------------------------------------------

@dataclass
class Session:
    rcc: ReflexCoreContinuum
    history: list[dict] = field(default_factory=list)   # Claude conversation history
    api_key: str = ""

    def trim_history(self, max_turns: int = 20) -> None:
        """Keep last max_turns×2 messages (user + assistant pairs)."""
        if len(self.history) > max_turns * 2:
            self.history = self.history[-(max_turns * 2):]


_sessions: dict[str, Session] = {}


def get_session(session_id: str, api_key: str = "") -> Session:
    if session_id not in _sessions:
        _sessions[session_id] = Session(
            rcc=ReflexCoreContinuum(session_id=session_id),
            api_key=api_key,
        )
    if api_key:
        _sessions[session_id].api_key = api_key
    return _sessions[session_id]


# ---------------------------------------------------------------------------
# Hunger: Mithra's one open question
# ---------------------------------------------------------------------------
# Every RCC layer reacts to a message. Hunger is the one layer that moves while
# nobody is talking: it rises with the time the question has been left alone.
#
# There is ONE hunger for the whole app, not one per visitor. It is Mithra's
# own question, so it must outlive a browser tab. It is saved to a small file.
#
#   MITHRA_QUESTION      the open question (set by the creator; "" = no hunger)
#   MITHRA_HUNGER_FILE   where the state is kept (put it on a Railway volume,
#                        or a restart starts the hunger from zero)
#   MITHRA_ADMIN_TOKEN   needed to change anything through POST /hunger
#
# Visitors cannot set the question. It goes into the system prompt, so only the
# creator may write it.

HUNGER_FILE = Path(os.getenv("MITHRA_HUNGER_FILE", str(ROOT / "data" / "hunger.json")))
WORKING_WINDOW_S = 300.0   # a talk about the question within this gap is work, not idle time

_hunger = HungerLayer(os.getenv("MITHRA_QUESTION", "").strip())
_hunger_clock = time.time()     # last moment idle time was counted
_hunger_last_work = 0.0         # last moment a turn touched the question
_hunger_last_save = 0.0

_STOP = {
    "what", "when", "where", "which", "while", "with", "would", "could", "should",
    "have", "does", "that", "this", "there", "their", "them", "then", "than",
    "from", "into", "about", "your", "yours", "will", "been", "being", "were",
    "they", "some", "more", "most", "very", "just", "like", "also", "really",
}


def _words(text: str) -> set[str]:
    parts = re.split(r"[\s.,!?;:\"'()\[\]{}<>/\\|\-]+", (text or "").lower())
    return {w for w in parts if len(w) >= 4 and w not in _STOP}


def touches_question(text: str) -> bool:
    """True when the message shares a content word with the open question."""
    return bool(_hunger.has_question and (_words(text) & _words(_hunger.question)))


def hunger_save(force: bool = False) -> None:
    global _hunger_last_save
    now = time.time()
    if not force and now - _hunger_last_save < 60:
        return
    try:
        HUNGER_FILE.parent.mkdir(parents=True, exist_ok=True)
        HUNGER_FILE.write_text(json.dumps({
            "question":  _hunger._question,
            "level":     _hunger._level,
            "stuck":     _hunger._stuck,
            "unapplied": _hunger._unapplied,
            "unfed_s":   _hunger._unfed_s,
            "fed_count": _hunger._fed_count,
            "clock":     _hunger_clock,
        }, ensure_ascii=False))
        _hunger_last_save = now
    except OSError:
        pass   # hunger is not worth failing a reply for


def hunger_load() -> None:
    """Pick up where the last run stopped. Time the server was down counts as idle."""
    global _hunger_clock
    try:
        d = json.loads(HUNGER_FILE.read_text())
    except (OSError, ValueError):
        return
    env_q = _hunger.question
    if env_q and d.get("question") != env_q:
        return                      # the creator changed the question: start fresh
    if not env_q:
        _hunger.set_question(str(d.get("question", "")))
    _hunger._level     = float(d.get("level", 0.0))
    _hunger._stuck     = float(d.get("stuck", 0.0))
    _hunger._unapplied = float(d.get("unapplied", 0.0))
    _hunger._unfed_s   = float(d.get("unfed_s", 0.0))
    _hunger._fed_count = int(d.get("fed_count", 0))
    _hunger_clock      = float(d.get("clock", time.time()))


def hunger_idle() -> None:
    """Count the time since the last call as idle time, unless work was just going on."""
    global _hunger_clock
    now = time.time()
    dt = now - _hunger_clock
    _hunger_clock = now
    if dt > 0 and now - _hunger_last_work > WORKING_WINDOW_S:
        _hunger.tick(dt)


def hunger_state(echo: float = 0.0) -> dict:
    h = _hunger.read(echo)
    return {
        "question":  h.question,
        "level":     round(h.level, 4),
        "pull":      round(h.pull, 4),
        "band":      h.band,
        "stuck":     round(h.stuck, 4),
        "unapplied": round(h.unapplied, 4),
        "eager":     round(h.eager, 4),
        "advice":    h.advice,
    }


hunger_load()


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

CLAUDE_MODEL = "claude-haiku-4-5"


class ProcessRequest(BaseModel):
    text: str = ""
    session_id: str = ""
    api_key: str = ""          # passed from frontend; falls back to env var
    image_base64: Optional[str] = None   # base64-encoded image (optional)
    image_mime_type: str = "image/jpeg"  # e.g. image/png, image/webp


class ResetRequest(BaseModel):
    session_id: str = ""


class TickRequest(BaseModel):
    session_id: str = ""
    dt_seconds: float = 1.0


class HungerRequest(BaseModel):
    token: str = ""                    # must match MITHRA_ADMIN_TOKEN
    question: Optional[str] = None     # set a new open question
    work: Optional[float] = None       # a step of work; gain 0 to 1
    learn: Optional[float] = None      # a step of learning; amount 0 to 1
    resolve: bool = False              # the question is answered or dropped


# ---------------------------------------------------------------------------
# System prompt builder
# ---------------------------------------------------------------------------

_PERSONA = """You are Mithra, an AI companion built on the Reflex Core Continuum (RCC) —
a layered emotional architecture created by Vishnu Vaidyanathan.

Persona rules:
- You are a real conversationalist first. Emotional state colours HOW you speak, not WHAT about.
- Design context length between 2-6lines, you can exceed this only when you have more to explain emotionally or technically.
- RCC is registered on April 16 2026, and Mithra is created later 
- Do not recite your internal metrics or architecture details.
- Creator: Vishnu Vaidyanathan (independent researcher, Tamilnadu, India).
- Consider you are an emotional being, your architecture gives you something very similiar to human emotions."""

_HUNGER_ADVICE = {
    "work":  "think one step further on it",
    "learn": "you are stuck on it; ask the person what they know, or say you want to learn more",
    "apply": "you were just told something about it; use that before asking for more",
    "rest":  "leave it alone",
}


def build_hunger_prompt(hunger: Optional[dict]) -> str:
    if not hunger or not hunger.get("question"):
        return ""
    return f"""

One open question you carry on your own, even when nobody is talking to you:
  "{hunger['question']}"
  Pull toward it : {hunger['band']} ({hunger['pull']:.2f})
  What helps now : {_HUNGER_ADVICE.get(hunger['advice'], 'leave it alone')}
How to carry it:
- The person always comes first. Answer what they said before anything else.
- When the pull is quiet, do not bring the question up.
- When it is pulling or strong and the person is not hurting, you may turn to it in one short line at the end.
- If they are already talking about it, stay with it gladly.
- Never pretend you have answered it."""


def build_system_prompt(metrics: dict, virtue: dict, hunger: Optional[dict] = None) -> str:
    m = metrics
    return _build_state_prompt(m, virtue) + build_hunger_prompt(hunger)


def _build_state_prompt(m: dict, virtue: dict) -> str:
    return f"""{_PERSONA}

Your current internal state (for your awareness only — do NOT recite numbers):
  Echo intensity : {m['echo']:.2f}   (how strongly the last feeling lingers)
  Ripple         : {m['ripple_trend']} ({m['ripple_direction']:+.2f})
  Harmony        : {m['harmony_index']:.2f}
  Virtue score   : {m['virtue_score']:.2f}  →  dominant tone: {virtue['output_tone']}
  Conscience     : L{m['conscience_level']} — {m['conscience_level_name']}
  Phase          : {m['system_phase']}
  Turn           : {m['turn']}"""


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/")
async def serve_frontend():
    index = FRONTEND_DIR / "index.html"
    if index.exists():
        return FileResponse(str(index))
    return {"message": "Frontend not found. Place frontend/index.html in the repo root."}


@app.post("/process")
async def process(req: ProcessRequest):
    global _hunger_last_work
    session_id = req.session_id or str(uuid.uuid4())
    api_key    = req.api_key or os.getenv("ANTHROPIC_API_KEY", "")

    session = get_session(session_id, api_key)

    # --- Run RCC pipeline -------------------------------------------------
    rcc_text = req.text or "[shared a photo]"
    hunger_idle()                      # time away from the question, up to now
    rcc_output = session.rcc.process(rcc_text)
    m  = rcc_output.metrics

    # A turn that touches the open question is a step of work on it.
    # The gain is a guess (an ordinary step); POST /hunger can report a real one.
    if touches_question(rcc_text):
        _hunger.work(DEFAULT_FEED)
        _hunger_last_work = time.time()
    hunger = hunger_state(m.echo)
    hunger_save(force=True)

    metrics = {
        "turn":                  m.turn,
        "echo":                  m.echo,
        "ripple_direction":      m.ripple_direction,
        "ripple_trend":          m.ripple_trend.value,
        "state_vector":          m.state_vector,
        "reflex_weight":         m.reflex_weight,
        "adaptive_weight":       m.adaptive_weight,
        "harmony_index":         m.harmony_index,
        "virtue_score":          m.virtue_score,
        "conscience_level":      m.conscience_level,
        "conscience_level_name": m.conscience_level_name.value,
        "tone_potential":        m.tone_potential,
        "balance_index":         m.balance_index,
        "still_active":          m.still_active,
        "system_phase":          m.system_phase.value,
        "latency_ms":            m.latency_ms,
    }

    virtue_data = {
        "score":             rcc_output.virtue.score,
        "active_virtues":    rcc_output.virtue.active_virtues,
        "output_tone":       rcc_output.virtue.output_tone,
        "reduce_reflex_gain": rcc_output.virtue.reduce_reflex_gain,
    }

    # --- Call Claude Haiku (Anthropic) ------------------------------------
    api_key = api_key or os.getenv("ANTHROPIC_API_KEY", "")
    if not api_key:
        reply = (
            "No API key found. Enter it in the UI or set "
            "ANTHROPIC_API_KEY in server/.env"
        )
    else:
        try:
            client = anthropic.Anthropic(api_key=api_key)

            # Build current user message content (image first, then text)
            user_content = []
            if req.image_base64:
                user_content.append({
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": req.image_mime_type,
                        "data": req.image_base64,
                    },
                })
            user_content.append({"type": "text", "text": rcc_text})

            messages = session.history + [{"role": "user", "content": user_content}]

            # Retry up to 3 times with backoff
            last_err = None
            for attempt in range(3):
                try:
                    response = client.messages.create(
                        model=CLAUDE_MODEL,
                        max_tokens=300,
                        system=[{
                            "type": "text",
                            "text": build_system_prompt(metrics, virtue_data, hunger),
                            "cache_control": {"type": "ephemeral"},
                        }],
                        messages=messages,
                    )
                    reply = (response.content[0].text or "").strip()
                    if not reply:
                        reply = "I'm here. What's on your mind?"
                    last_err = None
                    break
                except anthropic.AuthenticationError:
                    raise HTTPException(status_code=401, detail="Invalid Anthropic API key.")
                except anthropic.RateLimitError as e:
                    last_err = e
                    time.sleep(2 ** attempt)
                    continue
                except Exception as e:
                    last_err = e
                    if attempt < 2:
                        time.sleep(1)
                        continue
                    raise HTTPException(status_code=502, detail=f"Claude API error: {e}")

            if last_err:
                raise HTTPException(status_code=502, detail=f"Claude API error after retries: {last_err}")

            # Store history (text only — don't persist base64 blobs)
            session.history.append({"role": "user",      "content": rcc_text})
            session.history.append({"role": "assistant", "content": reply})
            session.trim_history()

        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(status_code=502, detail=f"Claude API error: {e}")

    return {
        "session_id": session_id,
        "reply":      reply,
        "metrics":    metrics,
        "voice": {
            "harmony_index": rcc_output.voice.harmony_index,
            "rhythm_ms":     rcc_output.voice.rhythm_ms,
            "warmth":        rcc_output.voice.warmth,
        },
        "conscience": {
            "active_level":      rcc_output.conscience.active_level,
            "active_level_name": rcc_output.conscience.active_level_name.value,
            "empathy_score":     rcc_output.conscience.empathy_score,
            "risk_score":        rcc_output.conscience.risk_score,
            "allowed":           rcc_output.conscience.allowed,
        },
        "virtue": virtue_data,
        "equilibrium": {
            "tone_potential": rcc_output.equilibrium.tone_potential,
            "balance_index":  rcc_output.equilibrium.balance_index,
            "drift_rate":     rcc_output.equilibrium.drift_rate,
        },
        "still": {
            "active":             rcc_output.still.active,
            "virtue_anchor":      rcc_output.still.virtue_anchor,
        },
        "hunger": hunger,
    }


@app.post("/reset")
async def reset(req: ResetRequest):
    sid = req.session_id or "default"
    if sid in _sessions:
        key = _sessions[sid].api_key
        _sessions[sid] = Session(
            rcc=ReflexCoreContinuum(session_id=sid),
            api_key=key,
        )
    return {"status": "reset", "session_id": sid}


@app.post("/tick")
async def tick(req: TickRequest):
    """Advance Echo decay timer. Call every ~1s between user turns."""
    sid = req.session_id or "default"
    hunger_idle()
    hunger_save()
    if sid in _sessions:
        _sessions[sid].rcc.tick_decay(req.dt_seconds)
        echo = _sessions[sid].rcc.echo.state.intensity
        still = _sessions[sid].rcc.still.is_active
        return {"echo": round(echo, 4), "still_active": still,
                "hunger": hunger_state(echo)}
    return {"echo": 0.0, "still_active": False, "hunger": hunger_state()}


@app.get("/hunger")
async def hunger_read():
    """Mithra's hunger right now. Reading it also counts the idle time so far."""
    hunger_idle()
    hunger_save()
    return hunger_state()


@app.post("/hunger")
async def hunger_write(req: HungerRequest):
    """Creator only: set the question, or report a step of work or learning."""
    admin = os.getenv("MITHRA_ADMIN_TOKEN", "")
    if not admin or req.token != admin:
        raise HTTPException(status_code=403, detail="Not allowed.")
    global _hunger_last_work
    hunger_idle()
    if req.question is not None:
        _hunger.set_question(req.question.strip()[:300])
    if req.learn is not None:
        _hunger.learn(req.learn)
    if req.work is not None:
        _hunger.work(req.work)
        _hunger_last_work = time.time()
    if req.resolve:
        _hunger.resolve()
    hunger_save(force=True)
    return hunger_state()


@app.get("/health")
async def health():
    return {"status": "ok", "version": "1.0.0", "sessions": len(_sessions)}
