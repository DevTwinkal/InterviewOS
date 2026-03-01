"""
mode_engines/anchoring.py
=========================
Event Anchoring mode — coaching hint engine.

Focus areas:
  • Stage presence (posture + energy composite)
  • Smile consistency (approximated via face visibility + attention)
  • Energy stability (low variance over frames)
  • Transition smoothness
  • Tone modulation (clarity variance proxy)
"""

from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from behavior_analyzer import BehaviorMetrics


class AnchoringEngine:
    """Generate event-anchoring coaching hints from a metrics snapshot."""

    def generate_hints(self, metrics: "BehaviorMetrics") -> list[str]:
        hints: list[str] = []

        # Stage presence = posture + energy
        stage_presence = (metrics.posture_score + metrics.energy_score) // 2
        if stage_presence < 55:
            hints.append("Command the stage — stand tall, shoulders back, project energy outward")
        elif stage_presence < 72:
            hints.append("Good stage presence — add a little more warmth and openness")

        # Smile / warmth proxy (eye contact + attention as face engagement)
        warmth = (metrics.eye_contact_score + metrics.attention_score) // 2
        if warmth < 55:
            hints.append("Smile and make eye contact — anchors win audiences through warmth")

        # Energy stability: high energy but also stable movement
        if metrics.energy_score < 50:
            hints.append("Lift your energy — event anchors must sustain enthusiasm throughout")
        elif metrics.energy_score > 85 and metrics.stability_score < 45:
            hints.append("Channel your energy — too much restless movement distracts the audience")

        # Clarity / transition smoothness
        if metrics.clarity_score < 55:
            hints.append("Slow down transitions — speak clearly before moving to the next segment")

        # Vocal confidence
        if metrics.vocal_confidence_score < 60:
            hints.append("Project your voice confidently — the anchor sets the tone for the entire event")

        return hints
