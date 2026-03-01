"""
vision_agent.py
===============
Production-quality Vision Agent for InterviewOS.

Now mode-aware: the active communication mode is threaded through to
BehaviorAnalyzer so mode-specific hints are generated per frame.

Responsibilities:
  1. Join a Stream Video call as a silent observer bot.
  2. Receive decoded video frames from the call.
  3. Forward each frame to BehaviorAnalyzer (in-thread) with the current mode.
  4. Push the resulting BehaviorMetrics to an async callback (on_metrics).

Class interface:
  agent = VisionAgent(api_key, api_secret, google_api_key, on_metrics, mode)
  await agent.start(call_id, user_id)
  agent.update_mode("speech")
  ...
  await agent.stop()
"""

from __future__ import annotations

import asyncio
import logging
import os
from typing import Awaitable, Callable, Optional

import numpy as np

from behavior_analyzer import BehaviorAnalyzer, BehaviorMetrics

logger = logging.getLogger(__name__)

# Type alias for the async callback
MetricsCallback = Callable[[BehaviorMetrics], Awaitable[None]]

# ─────────────────────────────────────────────────────────────────────────────
# Safe import of Vision Agents SDK
# ─────────────────────────────────────────────────────────────────────────────

try:
    from stream_vision_agents import Agent as StreamAgent          # type: ignore
    from stream_vision_agents.types import VideoFrame              # type: ignore
    _SDK_AVAILABLE = True
    logger.info("Stream Vision Agents SDK loaded successfully.")
except ImportError:
    _SDK_AVAILABLE = False
    logger.warning(
        "stream-vision-agents SDK not found. "
        "Install it with: pip install stream-vision-agents"
    )


# ─────────────────────────────────────────────────────────────────────────────
# VisionAgent
# ─────────────────────────────────────────────────────────────────────────────

class VisionAgent:
    """
    Wraps the Stream Vision Agents SDK.

    Mode propagation:
      Call update_mode(mode) at any time to switch the active coaching mode.
      The new mode takes effect on the very next analysed frame.

    Frame sampling:
      Requests 2 fps from the SDK to stay within compute / cost budget while
      still providing responsive feedback.
    """

    FRAMES_PER_SECOND = 2

    def __init__(
        self,
        stream_api_key: str,
        stream_api_secret: str,
        google_api_key: str,
        on_metrics: MetricsCallback,
        mode: str = "interview",
    ) -> None:
        self._api_key     = stream_api_key
        self._api_secret  = stream_api_secret
        self._google_key  = google_api_key
        self._on_metrics  = on_metrics
        self._mode        = mode.lower()
        self._analyzer    = BehaviorAnalyzer()
        self._task: Optional[asyncio.Task] = None
        self._running     = False

    # ------------------------------------------------------------------ #
    # Mode management
    # ------------------------------------------------------------------ #

    def update_mode(self, mode: str) -> None:
        """Switch the active coaching mode. Thread-safe (simple attribute write)."""
        self._mode = mode.lower()
        logger.info("VisionAgent mode → %s", self._mode)

    @property
    def current_mode(self) -> str:
        return self._mode

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #

    async def start(self, call_id: str, user_id: str = "ai-coach-bot") -> None:
        if self._running:
            logger.warning("VisionAgent.start() called while already running.")
            return

        logger.info(
            "Starting VisionAgent for call_id=%s user_id=%s mode=%s",
            call_id, user_id, self._mode,
        )
        self._running = True

        if not _SDK_AVAILABLE:
            logger.warning("SDK not found. Falling back to Simulation Mode.")
            self._task = asyncio.create_task(
                self._simulation_loop(call_id, user_id),
                name=f"vision-agent-sim-{call_id}",
            )
            return

        self._task = asyncio.create_task(
            self._frame_loop(call_id, user_id),
            name=f"vision-agent-{call_id}",
        )

    async def stop(self) -> None:
        """Disconnect from the call and cancel the frame loop."""
        logger.info("Stopping VisionAgent…")
        self._running = False

        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

        logger.info("VisionAgent stopped.")

    # ------------------------------------------------------------------ #
    # Frame loop
    # ------------------------------------------------------------------ #

    async def _simulation_loop(self, call_id: str, user_id: str) -> None:
        """Fallback loop that generates randomized metrics if the SDK is missing."""
        import random
        logger.info("Starting simulation loop for call_id=%s", call_id)
        
        scores = { "posture": 80, "eye_contact": 75, "stability": 85, "energy": 70, "vocal": 80, "clarity": 85 }
        
        try:
            while self._running:
                await asyncio.sleep(1.0 / self.FRAMES_PER_SECOND)
                if not self._running:
                    break
                
                for k in scores:
                    scores[k] = max(40, min(100, scores[k] + random.randint(-5, 5)))
                
                metrics = BehaviorMetrics(
                    posture_score=scores["posture"],
                    eye_contact_score=scores["eye_contact"],
                    stability_score=scores["stability"],
                    attention_score=int((scores["posture"] + scores["eye_contact"]) / 2),
                    energy_score=scores["energy"],
                    vocal_confidence_score=scores["vocal"],
                    clarity_score=scores["clarity"],
                    filler_word_frequency=random.choice([0, 0, 1]),
                    is_valid=True,
                    emotion_state=random.choice(["confident", "focused", "neutral", "excited"]),
                    communication_mode=self._mode,
                    confidence_prediction=int(sum(scores.values()) / len(scores)),
                    persona=random.choice(["Analytical", "Energetic", "Persuasive"]),
                    hints=[f"Simulated hint for {self._mode}"] if random.random() > 0.8 else [],
                )
                
                await self._on_metrics(metrics)
                
        except asyncio.CancelledError:
            logger.info("Simulation loop cancelled.")
            raise

    async def _frame_loop(self, call_id: str, user_id: str) -> None:
        """
        Main async loop:
          1. Connect to Stream call via SDK.
          2. Iterate over received video frames.
          3. Run YOLO pose analysis in a thread pool (non-blocking).
          4. Fire the on_metrics callback.
        """
        os.environ["GOOGLE_API_KEY"] = self._google_key
        loop = asyncio.get_running_loop()

        try:
            async with StreamAgent(
                api_key=self._api_key,
                api_secret=self._api_secret,
                user_id=user_id,
            ) as agent:
                logger.info("SDK agent context entered, joining call %s…", call_id)

                await agent.join_call(
                    call_type="default",
                    call_id=call_id,
                )
                logger.info("Joined Stream call %s. Starting frame loop…", call_id)

                async for frame in agent.frames(fps=self.FRAMES_PER_SECOND):
                    if not self._running:
                        logger.debug("Frame loop stopping (running=False).")
                        break

                    bgr_frame = await loop.run_in_executor(
                        None, self._decode_frame, frame
                    )
                    if bgr_frame is None:
                        continue

                    # Pass the current mode into the analyzer
                    current_mode = self._mode
                    metrics: BehaviorMetrics = await loop.run_in_executor(
                        None,
                        lambda: self._analyzer.analyze_frame(bgr_frame, mode=current_mode),
                    )

                    await self._on_metrics(metrics)

        except asyncio.CancelledError:
            logger.info("Frame loop cancelled.")
            raise
        except Exception as exc:
            logger.exception("Unexpected error in frame loop: %s", exc)
            raise

    # ------------------------------------------------------------------ #
    # Frame decoding
    # ------------------------------------------------------------------ #

    @staticmethod
    def _decode_frame(frame) -> Optional[np.ndarray]:
        """
        Convert a Stream VideoFrame object to a BGR uint8 numpy array.

        Strategy order:
          1. frame.bgr   — direct numpy array
          2. frame.to_ndarray() — method call
          3. frame.data  — raw bytes (JPEG / PNG)
        """
        try:
            if hasattr(frame, "bgr") and frame.bgr is not None:
                return np.asarray(frame.bgr, dtype=np.uint8)

            if hasattr(frame, "to_ndarray"):
                arr = frame.to_ndarray(format="bgr24")
                return np.asarray(arr, dtype=np.uint8)

            if hasattr(frame, "data") and frame.data:
                import cv2
                buf = np.frombuffer(frame.data, dtype=np.uint8)
                decoded = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                return decoded

        except Exception as exc:
            logger.error("Frame decode error: %s", exc)

        return None
