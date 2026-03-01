"""
main.py
=======
InterviewOS — Production FastAPI backend.

Endpoints
---------
GET  /health                        Liveness check
GET  /api/modes                     List supported communication modes
POST /api/token                     Generate a Stream Video user JWT
POST /api/questions                 Generate an adaptive interview question
WS   /ws/{call_id}/{user_id}        Real-time coaching session

WebSocket flow:
  1. Client connects to /ws/{call_id}/{user_id}?mode=interview
  2. Server creates VisionAgent + FeedbackGenerator for the session.
  3. VisionAgent joins the Stream call and analyses frames.
  4. Server pushes JSON messages:
       { "type": "metrics",  "data": { ...full BehaviorMetrics... } }
       { "type": "feedback", "data": { "text": "..." } }
       { "type": "question", "data": { "text": "..." } }
       { "type": "error",    "data": { "message": "..." } }
  5. Client can send:
       { "type": "ping" }               → { "type": "pong" }
       { "type": "set_mode", "mode": "speech" }  → mode switch
       { "type": "get_question" }        → adaptive question generated
  6. On disconnect the VisionAgent is stopped cleanly.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from contextlib import asynccontextmanager
from enum import Enum
from typing import Dict

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from stream_chat import StreamChat  # type: ignore

from behavior_analyzer import BehaviorMetrics
from feedback_generator import AdaptiveQuestionGenerator, FeedbackGenerator
from vision_agent import VisionAgent
from interview_orchestrator import InterviewOrchestrator

# ─────────────────────────────────────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

load_dotenv()

STREAM_API_KEY    = os.environ["STREAM_API_KEY"]
STREAM_API_SECRET = os.environ["STREAM_API_SECRET"]
OPENAI_API_KEY    = os.environ["OPENAI_API_KEY"]
GOOGLE_API_KEY    = os.environ.get("GOOGLE_API_KEY", "")
FRONTEND_ORIGIN   = os.environ.get("FRONTEND_ORIGIN", "http://localhost:3000")

# ─────────────────────────────────────────────────────────────────────────────
# Communication mode enum
# ─────────────────────────────────────────────────────────────────────────────

class CommunicationMode(str, Enum):
    interview    = "interview"
    speech       = "speech"
    anchoring    = "anchoring"
    presentation = "presentation"
    debate       = "debate"


MODES_METADATA = [
    {
        "id":          "interview",
        "label":       "Interview",
        "icon":        "💼",
        "description": "HR & technical interviews — posture, eye contact, answer clarity",
    },
    {
        "id":          "speech",
        "label":       "Public Speech",
        "icon":        "🎤",
        "description": "TED-style speeches — energy, body language, audience engagement",
    },
    {
        "id":          "anchoring",
        "label":       "Event Anchoring",
        "icon":        "🎬",
        "description": "Stage anchoring — presence, warmth, transitions, vocal confidence",
    },
    {
        "id":          "presentation",
        "label":       "Presentation",
        "icon":        "📊",
        "description": "Corporate decks — clarity, gesture alignment, pacing",
    },
    {
        "id":          "debate",
        "label":       "Debate",
        "icon":        "⚖️",
        "description": "Competitive debate — logical clarity, emotional control, assertiveness",
    },
]

# ─────────────────────────────────────────────────────────────────────────────
# Session model
# ─────────────────────────────────────────────────────────────────────────────

class CoachingSession:
    """Per-connection state: WebSocket + VisionAgent + FeedbackGenerator."""

    def __init__(self, websocket: WebSocket, mode: str = "interview") -> None:
        self.websocket       = websocket
        self._mode           = mode.lower()
        self.feedback_gen    = FeedbackGenerator(
            openai_api_key=OPENAI_API_KEY, mode=self._mode
        )
        self.agent           = VisionAgent(
            stream_api_key    = STREAM_API_KEY,
            stream_api_secret = STREAM_API_SECRET,
            google_api_key    = GOOGLE_API_KEY,
            on_metrics        = self._metrics_callback,
            mode              = self._mode,
        )
        self.orchestrator    = InterviewOrchestrator(
            openai_api_key=OPENAI_API_KEY,
            send_msg_callback=self._send
        )
        self._last_question  = ""

    # ── Lifecycle ──────────────────────────────────────────────────────

    async def start(self, call_id: str, user_id: str) -> None:
        await self.agent.start(call_id=call_id, user_id=user_id)

    async def stop(self) -> None:
        await self.agent.stop()

    # ── Mode switching ─────────────────────────────────────────────────

    def switch_mode(self, mode: str) -> None:
        self._mode = mode.lower()
        self.agent.update_mode(self._mode)
        self.feedback_gen.set_mode(self._mode)
        logger.info("Session mode → %s", self._mode)

    # ── Callbacks ──────────────────────────────────────────────────────

    async def _metrics_callback(self, metrics: BehaviorMetrics) -> None:
        """Push metrics → client; optionally push feedback."""
        self.orchestrator.update_metrics(metrics)
        await self._send({"type": "metrics", "data": metrics.to_dict()})

        logger.info("Main: Checking for GPT-4o feedback generation...")
        try:
            feedback_text = await self.feedback_gen.generate_feedback(metrics)
        except Exception as exc:
            logger.error("Main: FeedbackGenerator error: %s", exc)
            feedback_text = "Keep steady posture and maintain eye contact."

        if feedback_text:
            logger.info("Main: WebSocket sending feedback: %s", feedback_text)
            await self._send({"type": "feedback", "data": {"text": feedback_text}})

    async def send_question(self, metrics: BehaviorMetrics) -> None:
        """Generate and push an adaptive interview question."""
        try:
            question = await self.orchestrator.question_gen.generate_question(
                previous_score=self.orchestrator.last_answer_score, topic="general"
            )
            self._last_question = question
            await self._send({"type": "question", "data": {"text": question}})
        except Exception as exc:
            logger.error("QuestionGenerator error: %s", exc)

    async def _send(self, payload: dict) -> None:
        try:
            await self.websocket.send_text(json.dumps(payload))
        except Exception:
            pass


# Active sessions: key = "{call_id}/{user_id}"
_sessions: Dict[str, CoachingSession] = {}

# Track latest metrics per session for question generation
_latest_metrics: Dict[str, BehaviorMetrics] = {}


# ─────────────────────────────────────────────────────────────────────────────
# App lifecycle
# ─────────────────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("InterviewOS backend starting…")
    yield
    logger.info("Shutting down — stopping %d active session(s)…", len(_sessions))
    await asyncio.gather(
        *[s.stop() for s in _sessions.values()],
        return_exceptions=True,
    )
    _sessions.clear()


app = FastAPI(
    title="InterviewOS",
    version="2.0.0",
    description="Real-time multi-modal AI communication coaching via Vision AI",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        FRONTEND_ORIGIN,
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:5500",
        "http://127.0.0.1:5500",
        "null",  # file:// origin for local HTML
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────────────────────────────────────
# REST endpoints
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/health", tags=["ops"])
async def health():
    return {"status": "ok", "service": "InterviewOS", "version": "2.0.0"}


@app.get("/api/modes", tags=["modes"])
async def list_modes():
    """Return all supported communication modes with metadata."""
    return {"modes": MODES_METADATA}


class TokenRequest(BaseModel):
    user_id:   str
    user_name: str


@app.post("/api/token", tags=["auth"])
async def get_stream_token(body: TokenRequest):
    """Generate a short-lived Stream Video user token."""
    client = StreamChat(api_key=STREAM_API_KEY, api_secret=STREAM_API_SECRET)
    token  = client.create_token(body.user_id)
    logger.info("Token issued for user_id=%s", body.user_id)
    return {"token": token, "api_key": STREAM_API_KEY}


class QuestionRequest(BaseModel):
    session_key: str


@app.post("/api/questions", tags=["interview"])
async def generate_question(body: QuestionRequest):
    """Generate an adaptive interview question for a running session."""
    session = _sessions.get(body.session_key)
    if not session:
        return {"question": "Tell me about a recent project you're proud of."}
    question = await session.orchestrator.question_gen.generate_question(
        previous_score=session.orchestrator.last_answer_score
    )
    return {"question": question}


# ─────────────────────────────────────────────────────────────────────────────
# WebSocket endpoint
# ─────────────────────────────────────────────────────────────────────────────

@app.websocket("/ws/{call_id}/{user_id}")
async def coaching_websocket(
    websocket: WebSocket,
    call_id: str,
    user_id: str,
    mode: str = Query(default="interview"),
):
    """
    Real-time coaching WebSocket.

    Query params:
      mode=interview|speech|anchoring|presentation|debate

    Client → server:
      { "type": "ping" }
      { "type": "set_mode", "mode": "speech" }
      { "type": "get_question" }

    Server → client:
      { "type": "metrics",  "data": { ...BehaviorMetrics... } }
      { "type": "feedback", "data": { "text": "..." } }
      { "type": "question", "data": { "text": "..." } }
      { "type": "error",    "data": { "message": "..." } }
    """
    session_key = f"{call_id}/{user_id}"
    await websocket.accept()
    logger.info("WebSocket connected: %s (mode=%s)", session_key, mode)

    session = CoachingSession(websocket=websocket, mode=mode)
    _sessions[session_key] = session

    # Wrap metrics callback to also cache latest metrics
    original_cb = session._metrics_callback

    async def wrapped_cb(metrics: BehaviorMetrics) -> None:
        _latest_metrics[session_key] = metrics
        await original_cb(metrics)

    session.agent._on_metrics = wrapped_cb

    try:
        await session.start(call_id=call_id, user_id=user_id)
        
        # Start the autonomous interview automatically upon connection
        await session.orchestrator.start_interview()

        while True:
            try:
                raw = await asyncio.wait_for(
                    websocket.receive_text(), timeout=30.0
                )
                msg = json.loads(raw)

                msg_type = msg.get("type")

                if msg_type == "ping":
                    await websocket.send_text(json.dumps({"type": "pong"}))

                elif msg_type == "set_mode":
                    new_mode = msg.get("mode", "interview")
                    if new_mode in [m.value for m in CommunicationMode]:
                        session.switch_mode(new_mode)
                        await websocket.send_text(json.dumps({
                            "type": "mode_changed",
                            "data": {"mode": new_mode},
                        }))
                    else:
                        logger.warning("Unknown mode: %s", new_mode)

                elif msg_type == "get_question":
                    metrics = _latest_metrics.get(session_key)
                    if metrics:
                        await session.send_question(metrics)
                    else:
                        await websocket.send_text(json.dumps({
                            "type": "question",
                            "data": {"text": "Tell me about yourself and your background."},
                        }))

                elif msg_type == "confirm_and_next":
                    text = msg.get("data", {}).get("text", "")
                    logger.info("Main: 'confirm_and_next' received. Passing to orchestrator.")
                    asyncio.create_task(session.orchestrator.confirm_and_next(text))

                elif msg_type == "end_interview":
                    asyncio.create_task(session.orchestrator.generate_final_report())

            except asyncio.TimeoutError:
                # Server-side keepalive
                await websocket.send_text(json.dumps({"type": "pong"}))

            except json.JSONDecodeError:
                logger.warning("Malformed JSON from client %s", session_key)

    except WebSocketDisconnect:
        logger.info("Client disconnected: %s", session_key)

    except Exception as exc:
        logger.exception("WebSocket error (%s): %s", session_key, exc)
        try:
            await websocket.send_text(
                json.dumps({"type": "error", "data": {"message": str(exc)}})
            )
        except Exception:
            pass

    finally:
        if session_key in _sessions:
            await _sessions[session_key].stop()
            del _sessions[session_key]
        _latest_metrics.pop(session_key, None)
        logger.info("Session cleaned up: %s", session_key)


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    host = os.environ.get("BACKEND_HOST", "0.0.0.0")
    port = int(os.environ.get("BACKEND_PORT", 8000))
    uvicorn.run(
        "main:app",
        host=host,
        port=port,
        reload=True,
        log_level="info",
    )
