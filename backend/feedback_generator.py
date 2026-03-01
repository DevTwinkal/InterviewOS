"""
feedback_generator.py
=====================
Production-quality GPT-4o coaching feedback generator for InterviewOS.

Design rules:
  • 5-second debounce between any two feedback messages.
  • 10-second repeat-guard (rolling dedup window) — no repeated advice in 10s.
  • Mode-specific GPT-4o system prompt that changes the coaching persona.
  • Only fires when at least one score is below its threshold.
  • Async — never blocks the WebSocket event loop.
  • All OpenAI errors are caught and logged; returns None on failure.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
import os
from collections import deque
from typing import Optional

from openai import AsyncOpenAI

from behavior_analyzer import BehaviorMetrics

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Tuning constants
# ─────────────────────────────────────────────────────────────────────────────

DEBOUNCE_SECONDS = 5      # minimum gap between feedback messages
DEDUP_WINDOW     = 8      # number of recent message hashes to check (~10 s @ 5 s debounce)
GPT_MODEL        = "gpt-4o"
GPT_MAX_TOKENS   = 60     # ≈ 20-30 words max

# Score thresholds below which feedback is triggered
THRESHOLDS = {
    "posture":     70,
    "eye_contact": 65,
    "stability":   60,
    "attention":   65,
    "energy":      55,
    "clarity":     60,
}

# ─────────────────────────────────────────────────────────────────────────────
# Mode-specific system prompts
# ─────────────────────────────────────────────────────────────────────────────

MODE_PROMPTS: dict[str, str] = {
    "interview": (
        "You are a strict, professional HR interviewer giving real-time coaching. "
        "Give exactly ONE short, specific, actionable tip in 20 words or fewer. "
        "Be direct and formal. Focus only on the weakest signal right now. "
        "Never repeat advice. Never use filler phrases."
    ),
    "speech": (
        "You are a world-class TED-style public speaking coach giving live feedback. "
        "Give exactly ONE energetic, actionable tip in 20 words or fewer. "
        "Focus on energy, audience engagement, and body language expressiveness. "
        "Never repeat advice. Be encouraging but precise."
    ),
    "anchoring": (
        "You are a professional event anchor mentor coaching in real time. "
        "Give exactly ONE crisp tip in 20 words or fewer. "
        "Focus on stage presence, warmth, smooth transitions, and vocal confidence. "
        "Never repeat advice."
    ),
    "presentation": (
        "You are an executive presentation coach giving live feedback. "
        "Give exactly ONE clear, actionable tip in 20 words or fewer. "
        "Focus on clarity, structure, gestures, and confident delivery. "
        "Never repeat advice."
    ),
    "debate": (
        "You are an elite debate coach giving real-time tactical advice. "
        "Give exactly ONE precise tip in 20 words or fewer. "
        "Focus on logical clarity, emotional control, assertiveness, and rebuttal speed. "
        "Never repeat advice."
    ),
}

DEFAULT_PROMPT = MODE_PROMPTS["interview"]


# ─────────────────────────────────────────────────────────────────────────────
# Adaptive Question Generator
# ─────────────────────────────────────────────────────────────────────────────

class AdaptiveQuestionGenerator:
    """
    Generates contextual follow-up interview questions using GPT-4o,
    based on the candidate's previous answer score.
    """

    _SYSTEM = (
        "You are a professional HR interviewer. Generate one concise interview question."
    )

    def __init__(self, openai_api_key: str) -> None:
        self._client = AsyncOpenAI(api_key=openai_api_key)

    async def generate_question(self, previous_score: float, topic: str = "general", used_questions: list[str] = None) -> str:
        """Return a new interview question adapted to current performance. Ensure no repetition."""
        used_questions = used_questions or []
        if previous_score == 0.0:
            difficulty = "beginner-level"
            ctx = "The interview is just starting."
        elif previous_score < 5.0:
            difficulty = "easier conceptual"
            ctx = "The candidate struggled with the previous question."
        elif previous_score <= 8.0:
            difficulty = "moderate"
            ctx = "The candidate answered the previous question adequately."
        else:
            difficulty = "advanced or follow-up"
            ctx = "The candidate gave a strong answer previously."

        user_msg = (
            f"Topic: {topic}\n"
            f"Context: {ctx}\n"
        )
        if used_questions:
            user_msg += f"Previously asked questions (DO NOT REPEAT THESE): {used_questions}\n"
        user_msg += f"Ask a {difficulty} interview question. Keep the question under 25 words."

        try:
            response = await self._client.chat.completions.create(
                model=GPT_MODEL,
                messages=[
                    {"role": "system", "content": self._SYSTEM},
                    {"role": "user",   "content": user_msg},
                ],
                max_tokens=80,
                temperature=0.85,
            )
            content = response.choices[0].message.content
            return content.strip() if content else "Tell me about a challenge you overcame recently."
        except Exception as exc:
            logger.error("AdaptiveQuestionGenerator error: %s", exc)
            fallbacks = [
                "Describe a situation where you demonstrated leadership under pressure.",
                "Tell me about a time you had to overcome a significant challenge.",
                "What is your greatest professional achievement so far?",
                "How do you handle disagreements with team members?",
                "Where do you see your career going in the next five years?",
                "Can you describe your ideal work environment?"
            ]
            for f in fallbacks:
                if f not in used_questions:
                    return f
            return "Do you have any final thoughts to add before we conclude?"



# ─────────────────────────────────────────────────────────────────────────────
# Main Feedback Generator
# ─────────────────────────────────────────────────────────────────────────────

class FeedbackGenerator:
    """Async GPT-4o feedback generator with mode-awareness, debouncing, and deduplication."""

    def __init__(self, openai_api_key: str, mode: str = "interview") -> None:
        self._api_key = openai_api_key or os.getenv("OPENAI_API_KEY")
        if self._api_key:
            masked = self._api_key[:4] + "*" * 10 + self._api_key[-4:] if len(self._api_key) > 8 else "***"
            logger.info(f"Loaded OPENAI_API_KEY: {masked}")
        else:
            logger.error("OPENAI_API_KEY is not set!")
        
        self._client: AsyncOpenAI = AsyncOpenAI(api_key=self._api_key)
        self._mode: str = mode.lower()
        self._last_sent_at: float = 0.0
        self._recent_hashes: deque[str] = deque(maxlen=DEDUP_WINDOW)

    # ------------------------------------------------------------------ #
    # Mode management
    # ------------------------------------------------------------------ #

    def set_mode(self, mode: str) -> None:
        self._mode = mode.lower()
        logger.info("FeedbackGenerator mode → %s", self._mode)

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    async def generate_feedback(self, metrics: BehaviorMetrics) -> Optional[str]:
        """
        Generate a coaching tip based on current BehaviorMetrics.

        Returns
        -------
        str  — coaching tip ready to send to the client, or
        None — if debounced / deduplicated / metrics are too good to comment on.
        """
        if not metrics.is_valid:
            logger.debug("Metrics invalid — skipping feedback.")
            return None

        if not self._should_trigger(metrics):
            logger.debug("All scores above threshold — no feedback needed.")
            return None

        if not self._debounce_ok():
            logger.debug("Debounce active — skipping feedback.")
            return None

        user_prompt = self._build_prompt(metrics)
        
        if not self._api_key:
            logger.error("FeedbackGenerator error: OPENAI_API_KEY is missing!")
            feedback = "Keep steady posture and maintain eye contact."
        else:
            logger.info("FeedbackGenerator: Sending GPT-4o feedback request...")
            try:
                feedback = await self._call_gpt(user_prompt)
            except Exception as e:
                logger.error(f"Error during _call_gpt: {e}")
                feedback = None
            
            if feedback is None:
                logger.error("FeedbackGenerator error: GPT-4o request failed. Using fallback.")
                feedback = "Keep steady posture and maintain eye contact."

        if self._is_duplicate(feedback):
            logger.debug("Duplicate feedback suppressed.")
            return None

        self._record(feedback)
        logger.info("Feedback [%s] generated: %s", self._mode, feedback)
        return feedback

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def _should_trigger(m: BehaviorMetrics) -> bool:
        """Return True if any score is below its coaching threshold."""
        return (
            m.posture_score          < THRESHOLDS["posture"]     or
            m.eye_contact_score      < THRESHOLDS["eye_contact"] or
            m.stability_score        < THRESHOLDS["stability"]   or
            m.attention_score        < THRESHOLDS["attention"]   or
            m.energy_score           < THRESHOLDS["energy"]      or
            m.clarity_score          < THRESHOLDS["clarity"]
        )

    def _debounce_ok(self) -> bool:
        return (time.monotonic() - self._last_sent_at) >= DEBOUNCE_SECONDS

    def _is_duplicate(self, text: str) -> bool:
        digest = self._hash(text)
        return digest in self._recent_hashes

    def _record(self, text: str) -> None:
        self._recent_hashes.append(self._hash(text))
        self._last_sent_at = time.monotonic()

    @staticmethod
    def _hash(text: str) -> str:
        return hashlib.md5(text.lower().strip().encode()).hexdigest()

    def _build_prompt(self, m: BehaviorMetrics) -> str:
        """Build the user message for GPT-4o, surfaces weakest score first."""
        scores = {
            "Posture":          m.posture_score,
            "Eye contact":      m.eye_contact_score,
            "Stability":        m.stability_score,
            "Attention":        m.attention_score,
            "Energy":           m.energy_score,
            "Vocal confidence": m.vocal_confidence_score,
            "Clarity":          m.clarity_score,
        }
        sorted_scores = sorted(scores.items(), key=lambda kv: kv[1])
        lines = "\n".join(f"  {k}: {v}/100" for k, v in sorted_scores)
        hints = "; ".join(m.hints) if m.hints else "none"

        return (
            f"Mode: {self._mode.upper()}\n"
            f"Emotion: {m.emotion_state} | Persona: {m.persona}\n"
            f"Confidence prediction: {m.confidence_prediction}/100\n\n"
            f"Live scores (lowest first):\n{lines}\n"
            f"Detected issues: {hints}\n\n"
            "Give one specific, concise coaching tip in 20 words or fewer."
        )

    async def _call_gpt(self, user_prompt: str) -> Optional[str]:
        """Call GPT-4o with the mode-appropriate system prompt."""
        system = MODE_PROMPTS.get(self._mode, DEFAULT_PROMPT)
        try:
            response = await self._client.chat.completions.create(
                model=GPT_MODEL,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user",   "content": user_prompt},
                ],
                max_tokens=GPT_MAX_TOKENS,
                temperature=0.7,
            )
            content = response.choices[0].message.content
            logger.info(f"FeedbackGenerator: Raw GPT response: {content}")
            return content.strip() if content else None
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.error("GPT-4o API error: %s", exc)
            return None
