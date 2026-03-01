"""
mode_engines/speech.py
======================
Public Speech mode — coaching hint engine.

Focus areas:
  • Body openness (wide shoulder line vs closed/hunched)
  • Hand movement expressiveness (wrist travel)
  • Vocal projection proxy (energy score)
  • Emotional engagement
  • Filler word frequency
  • Audience engagement simulation
"""

from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from behavior_analyzer import BehaviorMetrics


class SpeechEngine:
    """Generate public-speech coaching hints from a metrics snapshot."""

    _AUDIENCE_LEVELS = [
        (80, "Audience fully engaged — great energy!"),
        (65, "Audience moderately engaged — amplify your gestures"),
        (50, "Audience attention drifting — inject more energy"),
        (0,  "Low engagement — use a powerful story or pause for effect"),
    ]

    def generate_hints(self, metrics: "BehaviorMetrics") -> list[str]:
        hints: list[str] = []

        # Body openness (posture score as proxy for open stance)
        if metrics.posture_score < 60:
            hints.append("Open your body — spread your shoulders wide to command the stage")

        # Energy / vocal projection
        if metrics.energy_score < 55:
            hints.append("Project more energy — speak louder and move with conviction")
        elif metrics.energy_score < 70:
            hints.append("Good energy — push slightly further for a commanding presence")

        # Hand movement (stability inversion: low stability = high movement = expressive)
        if metrics.stability_score > 85:
            hints.append("Add hand gestures — static speakers lose audience attention quickly")
        elif metrics.stability_score < 40:
            hints.append("Control your movements — chaotic gestures distract the audience")

        # Filler words
        if metrics.filler_word_frequency > 5:
            hints.append(f"Filler words detected ({metrics.filler_word_frequency}/min) — pause instead of saying 'um'")

        # Audience engagement simulation
        engagement = (metrics.energy_score + metrics.eye_contact_score) // 2
        for threshold, label in self._AUDIENCE_LEVELS:
            if engagement >= threshold:
                hints.append(f"Audience signal: {label}")
                break

        return hints
