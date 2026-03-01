"""
mode_engines/__init__.py
========================
Mode-specific hint engines for InterviewOS.

Each engine receives a BehaviorMetrics-like snapshot and returns a list
of mode-appropriate coaching hints used by BehaviorAnalyzer and the
FeedbackGenerator.
"""

from mode_engines.interview    import InterviewEngine
from mode_engines.speech       import SpeechEngine
from mode_engines.anchoring    import AnchoringEngine
from mode_engines.presentation import PresentationEngine
from mode_engines.debate       import DebateEngine

__all__ = [
    "InterviewEngine",
    "SpeechEngine",
    "AnchoringEngine",
    "PresentationEngine",
    "DebateEngine",
]

# Registry: mode string → engine class (singleton-friendly)
ENGINE_REGISTRY: dict = {
    "interview":    InterviewEngine,
    "speech":       SpeechEngine,
    "anchoring":    AnchoringEngine,
    "presentation": PresentationEngine,
    "debate":       DebateEngine,
}


def get_engine(mode: str):
    """Return a fresh engine instance for the given mode string."""
    cls = ENGINE_REGISTRY.get(mode.lower(), InterviewEngine)
    return cls()
