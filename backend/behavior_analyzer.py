"""
behavior_analyzer.py
====================
Production-quality behavioral analysis module for InterviewOS.

Uses YOLOv8-pose (ultralytics) to extract 17 COCO skeleton keypoints from
a raw BGR video frame and converts them into normalised coaching scores (0-100)
for all 5 communication modes.

COCO 17-keypoint indices:
  0  nose           1  left_eye       2  right_eye
  3  left_ear       4  right_ear      5  left_shoulder
  6  right_shoulder 7  left_elbow     8  right_elbow
  9  left_wrist    10  right_wrist   11  left_hip
 12  right_hip     13  left_knee     14  right_knee
 15  left_ankle    16  right_ankle
"""

from __future__ import annotations

import logging
import math
import random
from collections import deque
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
from ultralytics import YOLO  # pip install ultralytics

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

MODEL_PATH      = "yolov8n-pose.pt"   # auto-downloaded on first run
CONF_THRESHOLD  = 0.40                # minimum keypoint confidence to trust a point
HISTORY_FRAMES  = 15                  # rolling window for stability calculation

# COCO keypoint index aliases
NOSE, L_EYE, R_EYE, L_EAR, R_EAR     = 0, 1, 2, 3, 4
L_SHOULDER, R_SHOULDER                = 5, 6
L_ELBOW, R_ELBOW                      = 7, 8
L_WRIST, R_WRIST                      = 9, 10
L_HIP, R_HIP                          = 11, 12


# ─────────────────────────────────────────────────────────────────────────────
# Data models
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class BehaviorMetrics:
    """Structured per-frame output of the behavior analyzer — full spec."""

    # ── Core visual scores (0-100) ──────────────────────────────────────
    posture_score:          int   # shoulder/spine alignment
    eye_contact_score:      int   # head yaw toward camera
    stability_score:        int   # stillness over recent frames
    attention_score:        int   # weighted composite of above three

    # ── Extended communication scores (0-100) ──────────────────────────
    energy_score:           int   # physical energy / expressiveness level
    vocal_confidence_score: int   # proxy derived from posture + energy
    clarity_score:          int   # proxy: attention + stability composite

    # ── Qualitative signals ────────────────────────────────────────────
    filler_word_frequency:  int   = 0        # count per minute (audio layer)
    emotion_state:          str   = "neutral" # confident|nervous|excited|dull
    persona:                str   = "Analytical"  # Analytical|Energetic|Reserved|Persuasive

    # ── Prediction ────────────────────────────────────────────────────
    confidence_prediction:  int   = 0   # overall communication success 0-100

    # ── Session context ──────────────────────────────────────────────
    communication_mode:     str   = "interview"

    # ── Hints for feedback generator ─────────────────────────────────
    hints: List[str] = field(default_factory=list)

    # False when person is not visible / not enough keypoints
    is_valid: bool = True

    def to_dict(self) -> dict:
        return {
            # Core
            "posture":            self.posture_score,
            "eye_contact":        self.eye_contact_score,
            "stability":          self.stability_score,
            "attention":          self.attention_score,
            # Extended
            "energy":             self.energy_score,
            "vocal_confidence":   self.vocal_confidence_score,
            "clarity":            self.clarity_score,
            # Qualitative
            "filler_word_freq":   self.filler_word_frequency,
            "emotion_state":      self.emotion_state,
            "persona":            self.persona,
            # Prediction
            "confidence_prediction": self.confidence_prediction,
            # Context
            "mode":               self.communication_mode,
            "hints":              self.hints,
            "is_valid":           self.is_valid,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Analyzer
# ─────────────────────────────────────────────────────────────────────────────

class BehaviorAnalyzer:
    """
    Stateful single-person pose analyser.

    Thread-safety: designed for single-threaded / async use only.
    """

    def __init__(self) -> None:
        logger.info("Loading YOLOv8 pose model…")
        self._model = YOLO(MODEL_PATH)
        # Per-keypoint rolling history: {kp_index: deque[(x_norm, y_norm)]}
        self._history: dict[int, deque] = {
            i: deque(maxlen=HISTORY_FRAMES) for i in range(17)
        }
        # Wrist travel accumulator for hand expressiveness
        self._prev_wrists: Optional[Tuple[Optional[Tuple], Optional[Tuple]]] = None
        self._wrist_travel: deque = deque(maxlen=HISTORY_FRAMES)
        logger.info("BehaviorAnalyzer ready.")

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def analyze_frame(
        self, frame: np.ndarray, mode: str = "interview"
    ) -> BehaviorMetrics:
        """
        Parameters
        ----------
        frame : BGR uint8 ndarray
        mode  : active communication mode string

        Returns
        -------
        BehaviorMetrics — full spec object
        """
        keypoints = self._run_yolo(frame)

        if keypoints is None:
            return BehaviorMetrics(
                posture_score=0,
                eye_contact_score=0,
                stability_score=0,
                attention_score=0,
                energy_score=0,
                vocal_confidence_score=0,
                clarity_score=0,
                filler_word_frequency=0,
                emotion_state="neutral",
                persona="Analytical",
                confidence_prediction=0,
                communication_mode=mode,
                hints=["No person detected — please move into frame"],
                is_valid=False,
            )

        self._update_history(keypoints, frame.shape)

        # ── Core scores ───────────────────────────────────────────────
        posture   = self._posture_score(keypoints, frame.shape)
        eye       = self._eye_contact_score(keypoints, frame.shape)
        stability = self._stability_score()
        attention = int(round(0.35 * posture + 0.40 * eye + 0.25 * stability))
        attention = min(100, max(0, attention))

        # ── Extended scores ───────────────────────────────────────────
        energy            = self._energy_score(keypoints)
        vocal_confidence  = self._vocal_confidence_score(posture, energy)
        clarity           = int(round(0.55 * attention + 0.45 * stability))
        clarity           = min(100, max(0, clarity))

        # ── Qualitative ───────────────────────────────────────────────
        emotion           = self._compute_emotion_state(posture, eye, energy, stability)
        persona           = self._compute_persona(energy, stability, eye)
        confidence_pred   = self._compute_confidence_prediction(
            posture, eye, stability, energy, vocal_confidence
        )

        # ── Mode-specific hints ───────────────────────────────────────
        hints = self._build_core_hints(posture, eye, stability)
        hints += self._build_mode_hints(
            mode=mode,
            posture=posture,
            eye=eye,
            stability=stability,
            energy=energy,
            clarity=clarity,
            vocal_confidence=vocal_confidence,
            confidence_pred=confidence_pred,
            emotion=emotion,
        )

        return BehaviorMetrics(
            posture_score=posture,
            eye_contact_score=eye,
            stability_score=stability,
            attention_score=attention,
            energy_score=energy,
            vocal_confidence_score=vocal_confidence,
            clarity_score=clarity,
            filler_word_frequency=0,   # populated by audio layer
            emotion_state=emotion,
            persona=persona,
            confidence_prediction=confidence_pred,
            communication_mode=mode,
            hints=hints,
        )

    # ------------------------------------------------------------------ #
    # YOLO inference
    # ------------------------------------------------------------------ #

    def _run_yolo(
        self, frame: np.ndarray
    ) -> Optional[List[Optional[Tuple[float, float, float]]]]:
        """
        Run YOLOv8-pose on one frame.

        Returns a list of 17 (x_px, y_px, confidence) tuples (or None per kp)
        for the highest-confidence detected person, or None if nobody found.
        """
        try:
            results = self._model(frame, verbose=False)
        except Exception as exc:
            logger.error("YOLO inference error: %s", exc)
            return None

        if not results or results[0].keypoints is None:
            return None

        kp_data = results[0].keypoints.data  # shape (N_persons, 17, 3)
        if kp_data is None or len(kp_data) == 0:
            return None

        # Pick person with highest mean keypoint confidence
        mean_conf = kp_data[:, :, 2].mean(dim=1)
        best_idx  = int(mean_conf.argmax())
        person_kps = kp_data[best_idx].cpu().numpy()  # (17, 3)

        h, w = frame.shape[:2]
        keypoints: List[Optional[Tuple[float, float, float]]] = []
        for kp in person_kps:
            x_px, y_px, conf = float(kp[0]), float(kp[1]), float(kp[2])
            if conf >= CONF_THRESHOLD:
                keypoints.append((x_px / w, y_px / h, conf))  # normalise to [0,1]
            else:
                keypoints.append(None)

        return keypoints

    # ------------------------------------------------------------------ #
    # Core score computation
    # ------------------------------------------------------------------ #

    def _posture_score(
        self,
        kps: List[Optional[Tuple[float, float, float]]],
        shape: Tuple,
    ) -> int:
        ls = kps[L_SHOULDER]
        rs = kps[R_SHOULDER]
        lh = kps[L_HIP]
        rh = kps[R_HIP]

        if not ls or not rs:
            return 50  # unknown

        # Shoulder tilt (0 = perfectly level)
        shoulder_tilt  = abs(ls[1] - rs[1])
        tilt_penalty   = min(int(shoulder_tilt * 400), 45)

        # Torso lateral lean
        lean_penalty = 0
        if lh and rh:
            sh_mid_x   = (ls[0] + rs[0]) / 2
            hip_mid_x  = (lh[0] + rh[0]) / 2
            lean       = abs(sh_mid_x - hip_mid_x)
            lean_penalty = min(int(lean * 300), 45)

        return max(0, 100 - tilt_penalty - lean_penalty)

    def _eye_contact_score(
        self,
        kps: List[Optional[Tuple[float, float, float]]],
        shape: Tuple,
    ) -> int:
        nose  = kps[NOSE]
        l_eye = kps[L_EYE]
        r_eye = kps[R_EYE]
        l_ear = kps[L_EAR]
        r_ear = kps[R_EAR]

        if nose is None:
            return 50

        yaw_penalty = 0
        if l_ear and r_ear:
            ear_mid_x   = (l_ear[0] + r_ear[0]) / 2
            yaw_delta   = abs(nose[0] - ear_mid_x)
            yaw_penalty = min(int(yaw_delta * 350), 50)

        pitch_penalty = 0
        if l_eye and r_eye:
            eye_mid_y       = (l_eye[1] + r_eye[1]) / 2
            expected_nose_y = eye_mid_y + 0.07
            pitch_delta     = abs(nose[1] - expected_nose_y)
            pitch_penalty   = min(int(pitch_delta * 300), 50)

        return max(0, 100 - yaw_penalty - pitch_penalty)

    def _stability_score(self) -> int:
        tracked_kps = [NOSE, L_SHOULDER, R_SHOULDER]
        variances: List[float] = []

        for idx in tracked_kps:
            hist = list(self._history[idx])
            if len(hist) < 3:
                continue
            xs  = [p[0] for p in hist]
            ys  = [p[1] for p in hist]
            variances.append(float(np.var(xs) + np.var(ys)))

        if not variances:
            return 80

        avg_var = float(np.mean(variances))
        penalty = min(int(avg_var * 10_000), 100)
        return max(0, 100 - penalty)

    # ------------------------------------------------------------------ #
    # Extended score computation
    # ------------------------------------------------------------------ #

    def _energy_score(
        self,
        kps: List[Optional[Tuple[float, float, float]]],
    ) -> int:
        """
        Energy = rate of wrist/hand movement + shoulder movement.
        High movement → high energy (good for speech/anchoring, moderate for interview).
        """
        lw = kps[L_WRIST]
        rw = kps[R_WRIST]

        travel = 0.0
        if lw and rw and self._prev_wrists:
            prev_lw, prev_rw = self._prev_wrists
            if prev_lw and lw:
                travel += math.hypot(lw[0] - prev_lw[0], lw[1] - prev_lw[1])
            if prev_rw and rw:
                travel += math.hypot(rw[0] - prev_rw[0], rw[1] - prev_rw[1])

        self._prev_wrists = (lw, rw)
        self._wrist_travel.append(travel)

        avg_travel = float(np.mean(self._wrist_travel)) if self._wrist_travel else 0.0

        # Empirical: avg_travel ~0.02 → high energy; ~0 → low
        # Add a base of 40 so a still person doesn't score 0
        raw = min(int(avg_travel * 1500) + 40, 100)
        return max(0, raw)

    @staticmethod
    def _vocal_confidence_score(posture: int, energy: int) -> int:
        """Proxy: strong posture + moderate energy → high vocal confidence."""
        score = int(0.60 * posture + 0.40 * energy)
        return min(100, max(0, score))

    # ------------------------------------------------------------------ #
    # Qualitative classification
    # ------------------------------------------------------------------ #

    @staticmethod
    def _compute_emotion_state(
        posture: int, eye: int, energy: int, stability: int
    ) -> str:
        """
        Rule-based heuristic → one of: confident | nervous | excited | dull
        """
        if posture >= 70 and eye >= 65 and stability >= 65:
            return "confident"
        if energy >= 75 and stability < 50:
            return "excited"
        if stability < 45 and eye < 55:
            return "nervous"
        if energy < 45 and posture < 55:
            return "dull"
        return "confident"  # default positive

    @staticmethod
    def _compute_persona(energy: int, stability: int, eye: int) -> str:
        """
        Classify communication style into one of four archetypes.
          Analytical  — low energy, high stability, high clarity
          Energetic   — high energy, lower stability
          Reserved    — low energy, high stability, lower eye contact
          Persuasive  — high energy, high eye contact
        """
        if energy >= 70 and eye >= 65:
            return "Persuasive"
        if energy >= 70 and stability < 55:
            return "Energetic"
        if energy < 50 and stability >= 65 and eye >= 60:
            return "Analytical"
        return "Reserved"

    @staticmethod
    def _compute_confidence_prediction(
        posture: int,
        eye: int,
        stability: int,
        energy: int,
        vocal_confidence: int,
    ) -> int:
        """Weighted composite of all five primary signals."""
        score = (
            posture          * 0.25 +
            eye              * 0.25 +
            stability        * 0.15 +
            energy           * 0.15 +
            vocal_confidence * 0.20
        )
        return min(100, max(0, int(round(score))))

    # ------------------------------------------------------------------ #
    # Hints
    # ------------------------------------------------------------------ #

    @staticmethod
    def _build_core_hints(posture: int, eye: int, stability: int) -> List[str]:
        hints: List[str] = []
        if posture < 60:
            hints.append("Sit up straight and level your shoulders")
        if eye < 60:
            hints.append("Look directly into the camera lens")
        if stability < 60:
            hints.append("Minimise unnecessary movement")
        return hints

    @staticmethod
    def _build_mode_hints(
        mode: str,
        posture: int,
        eye: int,
        stability: int,
        energy: int,
        clarity: int,
        vocal_confidence: int,
        confidence_pred: int,
        emotion: str,
    ) -> List[str]:
        """Delegate to the appropriate mode engine for additional hints."""
        # Import here to avoid circular dependency at module load time
        from mode_engines import get_engine

        # Build a lightweight namespace that the engine can consume
        class _Snapshot:
            pass

        snap = _Snapshot()
        snap.posture_score          = posture
        snap.eye_contact_score      = eye
        snap.stability_score        = stability
        snap.energy_score           = energy
        snap.clarity_score          = clarity
        snap.vocal_confidence_score = vocal_confidence
        snap.confidence_prediction  = confidence_pred
        snap.emotion_state          = emotion
        snap.attention_score        = int(0.35 * posture + 0.40 * eye + 0.25 * stability)
        snap.filler_word_frequency  = 0

        engine = get_engine(mode)
        return engine.generate_hints(snap)  # type: ignore[arg-type]

    # ------------------------------------------------------------------ #
    # History
    # ------------------------------------------------------------------ #

    def _update_history(
        self,
        kps: List[Optional[Tuple[float, float, float]]],
        shape: Tuple,
    ) -> None:
        for i, kp in enumerate(kps):
            if kp is not None:
                self._history[i].append((kp[0], kp[1]))
