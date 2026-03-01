"""
mode_engines/debate.py
======================
Debate mode — coaching hint engine.

Focus areas:
  • Response speed (energy as proxy for alertness)
  • Logical clarity (clarity score)
  • Emotional control (stability of emotion score)
  • Assertiveness vs aggression balance (eye contact + energy)
  • Interruption detection (rapid movement spike proxy)
"""

from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from behavior_analyzer import BehaviorMetrics


class DebateEngine:
    """Generate debate coaching hints from a metrics snapshot."""

    def generate_hints(self, metrics: "BehaviorMetrics") -> list[str]:
        hints: list[str] = []

        # Response speed / alertness
        if metrics.energy_score < 50:
            hints.append("Stay mentally alert — low energy signals slow response speed to judges")
        elif metrics.energy_score > 88:
            hints.append("Great energy — channel it through precise, logical arguments")

        # Logical clarity
        if metrics.clarity_score < 55:
            hints.append("Structure your rebuttal — state your point, give evidence, conclude firmly")

        # Emotional control
        if metrics.emotion_state in ("nervous", "excited") and metrics.stability_score < 50:
            hints.append("Control your emotions — calm body language strengthens your argument's credibility")

        # Assertiveness vs aggression
        assertiveness = (metrics.eye_contact_score + metrics.energy_score) // 2
        if assertiveness < 45:
            hints.append("Be more assertive — hold eye contact and speak with conviction")
        elif assertiveness > 85 and metrics.stability_score < 40:
            hints.append("Watch aggression — intense energy without control weakens your position")

        # Filler words in debate
        if metrics.filler_word_frequency > 3:
            hints.append(f"Eliminate fillers ({metrics.filler_word_frequency}/min) — precision matters in debate")

        return hints
