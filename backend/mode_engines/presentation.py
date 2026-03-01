"""
mode_engines/presentation.py
============================
Presentation mode — coaching hint engine.

Focus areas:
  • Slide explanation clarity (clarity score)
  • Gesture alignment (wrist movement correlated with speech energy)
  • Confidence tracking (posture + eye contact)
  • Speech pacing (stability as proxy for rushed delivery)
  • Structured explanation scoring
"""

from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from behavior_analyzer import BehaviorMetrics


class PresentationEngine:
    """Generate presentation coaching hints from a metrics snapshot."""

    _EXPLANATION_LEVELS = [
        (80, "Explanation clarity: Excellent — crisp and structured"),
        (65, "Explanation clarity: Good — slightly more structure will help"),
        (50, "Explanation clarity: Moderate — break ideas into clearer steps"),
        (0,  "Explanation clarity: Needs work — simplify and signpost your key points"),
    ]

    def generate_hints(self, metrics: "BehaviorMetrics") -> list[str]:
        hints: list[str] = []

        # Clarity
        if metrics.clarity_score < 55:
            hints.append("Speak more clearly — summarise each slide's main idea in one sentence first")
        elif metrics.clarity_score < 70:
            hints.append("Good clarity — add brief pauses between key points for emphasis")

        # Gesture alignment (use stability as inverse proxy)
        if metrics.stability_score > 88:
            hints.append("Use gestures to reinforce your points — static presenters lose attention")
        elif metrics.stability_score < 40:
            hints.append("Reduce random movement — gestures should emphasise words, not distract")

        # Confidence
        confidence = (metrics.posture_score + metrics.eye_contact_score) // 2
        if confidence < 55:
            hints.append("Project confidence — hold your posture and face the audience directly")

        # Pacing (high energy + low stability = rushing)
        if metrics.energy_score > 80 and metrics.stability_score < 45:
            hints.append("Slow down — you may be rushing; give the audience time to absorb each point")

        # Structured explanation score label
        for threshold, label in self._EXPLANATION_LEVELS:
            if metrics.clarity_score >= threshold:
                hints.append(label)
                break

        return hints
