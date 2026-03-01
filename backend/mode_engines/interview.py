"""
mode_engines/interview.py
=========================
Interview mode — coaching hint engine.

Focus areas:
  • Posture and shoulder alignment
  • Eye contact directness toward camera
  • Stability / nervous fidgeting
  • Confidence composite → selection probability advisory
"""

from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from behavior_analyzer import BehaviorMetrics


class InterviewEngine:
    """Generate interview-specific coaching hints from a metrics snapshot."""

    # ------------------------------------------------------------------
    # Selection probability text labels
    # ------------------------------------------------------------------
    _PROB_LABELS = [
        (85, "Excellent — very high selection probability"),
        (70, "Strong — above-average selection probability"),
        (55, "Moderate — improving will boost your chances"),
        (40, "Below average — focus on posture and eye contact"),
        (0,  "Low — significant improvements needed"),
    ]

    def generate_hints(self, metrics: "BehaviorMetrics") -> list[str]:
        hints: list[str] = []

        # Posture
        if metrics.posture_score < 55:
            hints.append("Straighten your back — slouching signals low confidence to interviewers")
        elif metrics.posture_score < 70:
            hints.append("Slightly adjust posture — keep shoulders level and spine tall")

        # Eye contact
        if metrics.eye_contact_score < 50:
            hints.append("Look directly into the camera — treat it as the interviewer's eyes")
        elif metrics.eye_contact_score < 68:
            hints.append("Maintain steadier eye contact to project confidence")

        # Stability
        if metrics.stability_score < 55:
            hints.append("Reduce movement — excessive fidgeting suggests nervousness")

        # Confidence prediction advisory
        prob = metrics.confidence_prediction
        for threshold, label in self._PROB_LABELS:
            if prob >= threshold:
                hints.append(f"Selection signal: {label}")
                break

        return hints
