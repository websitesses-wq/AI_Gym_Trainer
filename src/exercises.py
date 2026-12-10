"""Rule-based exercise analysis, 2D/3D joint angle geometry, and form checking."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

# MediaPipe BlazePose 33-landmark indices
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW = 13
RIGHT_ELBOW = 14
LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_KNEE = 25
RIGHT_KNEE = 26
LEFT_ANKLE = 27
RIGHT_ANKLE = 28

MIN_LANDMARK_VISIBILITY = 0.35

EXERCISES: dict[str, dict[str, Any]] = {
    "squat": {
        "name": "Squats",
        "camera_guide": "Stand 1.5–2 m back facing front, 45°, or side with full legs and torso visible.",
        "primary_metric": "Knee Angle",
        "secondary_metric": "Hip Angle",
        "thresholds": "Stand > 153°, full depth <= 114°",
        "common_errors": [
            "Shallow squat — bend knees deeper",
            "Torso leaning forward — keep chest up",
        ],
    },
    "pushup": {
        "name": "Push-ups",
        "camera_guide": "Place webcam low at a side or 45° angle showing shoulders, elbows, hips, and ankles.",
        "primary_metric": "Elbow Angle",
        "secondary_metric": "Body Alignment",
        "thresholds": "Top >= 148°, chest down <= 102°, plank hip >= 152°",
        "common_errors": [
            "Sagging hips — tighten core and lift hips",
            "Hips too high — lower into a straight plank",
            "Incomplete push-up — lower chest further",
        ],
    },
    "bicep_curl": {
        "name": "Bicep Curls",
        "camera_guide": "Face the camera or angle slightly so shoulders, elbows, wrists, and hips are visible.",
        "primary_metric": "Elbow Angle",
        "secondary_metric": "Shoulder Swing",
        "thresholds": "Extended >= 145°, curled <= 62°, shoulder swing <= 34°",
        "common_errors": [
            "Swinging elbows — keep upper arms pinned to your sides",
            "Incomplete curl — curl weight all the way up",
        ],
    },
}


@dataclass
class FrameAnalysis:
    """Result returned by analyzing a single pose frame."""

    exercise: str
    rep_count: int
    clean_reps: int
    stage: str
    primary_angle: float | None
    secondary_angle: float | None
    form_ok: bool
    status_message: str
    active_errors: list[str] = field(default_factory=list)
    error_counts: dict[str, int] = field(default_factory=dict)
    new_rep_completed: bool = False
    new_error_detected: str | None = None
    overlay_labels: list[tuple[tuple[float, float], str]] = field(default_factory=list)
    landmarks_visible: bool = False


def _lm_xyzvp(lm: Any) -> tuple[float, float, float, float, float]:
    """Extract (x, y, z, visibility, presence) from a landmark, dict, or tuple."""
    if isinstance(lm, dict):
        return (
            float(lm["x"]),
            float(lm["y"]),
            float(lm.get("z", 0.0)),
            float(lm.get("visibility", 1.0)),
            float(lm.get("presence", 1.0)),
        )
    if isinstance(lm, (tuple, list)):
        x = float(lm[0])
        y = float(lm[1])
        if len(lm) == 3:
            return x, y, 0.0, float(lm[2]), 1.0
        if len(lm) >= 4:
            return x, y, float(lm[2]), float(lm[3]), 1.0
        return x, y, 0.0, 1.0, 1.0
    return (
        float(lm.x),
        float(lm.y),
        float(getattr(lm, "z", 0.0)),
        float(getattr(lm, "visibility", 1.0)),
        float(getattr(lm, "presence", 1.0)),
    )


def calculate_angle(
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
    frame_width: int = 1,
    frame_height: int = 1,
) -> float:
    """Calculate interior 2D angle (0-180 deg) at vertex b formed by points a-b-c."""
    ax, ay = a[0] * frame_width, a[1] * frame_height
    bx, by = b[0] * frame_width, b[1] * frame_height
    cx, cy = c[0] * frame_width, c[1] * frame_height

    radians = math.atan2(cy - by, cx - bx) - math.atan2(ay - by, ax - bx)
    angle = abs(math.degrees(radians))
    if angle > 180.0:
        angle = 360.0 - angle
    return round(angle, 1)


def calculate_angle_3d(
    a: tuple[float, float, float],
    b: tuple[float, float, float],
    c: tuple[float, float, float],
) -> float:
    """Calculate view-invariant 3D interior angle (0-180 deg) at vertex b."""
    v1 = (a[0] - b[0], a[1] - b[1], a[2] - b[2])
    v2 = (c[0] - b[0], c[1] - b[1], c[2] - b[2])
    norm1 = math.sqrt(v1[0] * v1[0] + v1[1] * v1[1] + v1[2] * v1[2])
    norm2 = math.sqrt(v2[0] * v2[0] + v2[1] * v2[1] + v2[2] * v2[2])
    if norm1 < 1e-6 or norm2 < 1e-6:
        return 180.0
    cos_theta = (v1[0] * v2[0] + v1[1] * v2[1] + v1[2] * v2[2]) / (norm1 * norm2)
    cos_theta = max(-1.0, min(1.0, cos_theta))
    return round(math.degrees(math.acos(cos_theta)), 1)


def _select_best_side(
    landmarks: Sequence[Any],
    left_indices: tuple[int, ...],
    right_indices: tuple[int, ...],
    min_vis: float = MIN_LANDMARK_VISIBILITY,
) -> str | None:
    """Choose 'left' or 'right' based on visibility & presence, or None if occluded."""
    left_scores = [
        min(_lm_xyzvp(landmarks[i])[3], _lm_xyzvp(landmarks[i])[4])
        for i in left_indices
    ]
    right_scores = [
        min(_lm_xyzvp(landmarks[i])[3], _lm_xyzvp(landmarks[i])[4])
        for i in right_indices
    ]

    left_ok = min(left_scores) >= min_vis
    right_ok = min(right_scores) >= min_vis

    if left_ok and right_ok:
        return "left" if (sum(left_scores) >= sum(right_scores)) else "right"
    if left_ok:
        return "left"
    if right_ok:
        return "right"
    return None


@dataclass
class _CurlArmState:
    stage: str = "DOWN"  # DOWN -> CURLING -> UP -> DOWN
    min_elbow_angle: float = 180.0
    had_error_in_rep: bool = False
    smooth_elbow: float | None = None
    smooth_swing: float | None = None


class ExerciseAnalyzer:
    """Stateful rule-based analyzer and rep counter for squats, push-ups, and bicep curls."""

    def __init__(self, exercise: str = "squat", error_cooldown_sec: float = 2.5) -> None:
        if exercise not in EXERCISES:
            raise ValueError(f"Unsupported exercise: {exercise}")
        self.exercise = exercise
        self.error_cooldown_sec = error_cooldown_sec
        self.reset()

    def set_exercise(self, exercise: str) -> None:
        if exercise not in EXERCISES:
            raise ValueError(f"Unsupported exercise: {exercise}")
        if exercise != self.exercise:
            self.exercise = exercise
            self.reset()

    def reset(self) -> None:
        self.rep_count: int = 0
        self.clean_reps: int = 0
        self.stage: str = "READY"
        self.error_counts: dict[str, int] = {}
        self._last_error_ts: dict[str, float] = {}
        self.last_status: str = "Position yourself in front of the camera"
        self.started_at: float | None = None

        self._smooth_primary: float | None = None
        self._smooth_secondary: float | None = None
        self._attempt_min_angle: float = 180.0
        self._attempt_min_secondary: float = 180.0
        self._rep_had_error: bool = False

        self._left_arm = _CurlArmState()
        self._right_arm = _CurlArmState()
        self._last_curl_rep_ts: float = 0.0

    @staticmethod
    def _ema(prev: float | None, value: float, alpha: float = 0.68) -> float:
        if prev is None:
            return value
        return round((alpha * value) + ((1.0 - alpha) * prev), 1)

    def _record_error(self, label: str, now: float) -> bool:
        last = self._last_error_ts.get(label, 0.0)
        if (now - last) >= self.error_cooldown_sec:
            self.error_counts[label] = self.error_counts.get(label, 0) + 1
            self._last_error_ts[label] = now
            return True
        return False

    @staticmethod
    def _joint_angle(
        landmarks_2d: Sequence[Any],
        world_landmarks: Sequence[Any] | None,
        idx_a: int,
        idx_b: int,
        idx_c: int,
        width: int,
        height: int,
    ) -> float:
        """Compute view-invariant 3D angle from world landmarks when available, else 2D."""
        if world_landmarks is not None and len(world_landmarks) > max(idx_a, idx_b, idx_c):
            a3 = _lm_xyzvp(world_landmarks[idx_a])[:3]
            b3 = _lm_xyzvp(world_landmarks[idx_b])[:3]
            c3 = _lm_xyzvp(world_landmarks[idx_c])[:3]
            return calculate_angle_3d(a3, b3, c3)
        a2 = _lm_xyzvp(landmarks_2d[idx_a])[:2]
        b2 = _lm_xyzvp(landmarks_2d[idx_b])[:2]
        c2 = _lm_xyzvp(landmarks_2d[idx_c])[:2]
        return calculate_angle(a2, b2, c2, width, height)

    def process_landmarks(
        self,
        landmarks: Sequence[Any] | None,
        frame_width: int = 640,
        frame_height: int = 480,
        now: float | None = None,
        world_landmarks: Sequence[Any] | None = None,
    ) -> FrameAnalysis:
        """Analyze 33 BlazePose landmarks for one frame and update rep/form state."""
        ts = now if now is not None else time.monotonic()

        if not landmarks or len(landmarks) < 29:
            return FrameAnalysis(
                exercise=self.exercise,
                rep_count=self.rep_count,
                clean_reps=self.clean_reps,
                stage=self.stage,
                primary_angle=None,
                secondary_angle=None,
                form_ok=True,
                status_message="No person detected — step into camera view",
                error_counts=dict(self.error_counts),
                landmarks_visible=False,
            )

        if self.started_at is None:
            self.started_at = ts

        if self.exercise == "squat":
            return self._analyze_squat(
                landmarks, world_landmarks, frame_width, frame_height, ts
            )
        if self.exercise == "pushup":
            return self._analyze_pushup(
                landmarks, world_landmarks, frame_width, frame_height, ts
            )
        return self._analyze_bicep_curl(
            landmarks, world_landmarks, frame_width, frame_height, ts
        )

    def _analyze_squat(
        self,
        landmarks: Sequence[Any],
        world_landmarks: Sequence[Any] | None,
        width: int,
        height: int,
        ts: float,
    ) -> FrameAnalysis:
        side = _select_best_side(
            landmarks,
            (LEFT_SHOULDER, LEFT_HIP, LEFT_KNEE, LEFT_ANKLE),
            (RIGHT_SHOULDER, RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE),
        )
        if side is None:
            return FrameAnalysis(
                exercise="squat",
                rep_count=self.rep_count,
                clean_reps=self.clean_reps,
                stage=self.stage,
                primary_angle=self._smooth_primary,
                secondary_angle=self._smooth_secondary,
                form_ok=True,
                status_message="Move back so shoulder, hip, knee, and ankle are visible",
                error_counts=dict(self.error_counts),
                landmarks_visible=False,
            )

        idx = (
            (LEFT_SHOULDER, LEFT_HIP, LEFT_KNEE, LEFT_ANKLE)
            if side == "left"
            else (RIGHT_SHOULDER, RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE)
        )
        hip_2d = _lm_xyzvp(landmarks[idx[1]])[:2]
        knee_2d = _lm_xyzvp(landmarks[idx[2]])[:2]

        raw_knee = self._joint_angle(
            landmarks, world_landmarks, idx[1], idx[2], idx[3], width, height
        )
        raw_hip = self._joint_angle(
            landmarks, world_landmarks, idx[0], idx[1], idx[2], width, height
        )
        knee_angle = self._ema(self._smooth_primary, raw_knee)
        hip_angle = self._ema(self._smooth_secondary, raw_hip)
        self._smooth_primary = knee_angle
        self._smooth_secondary = hip_angle

        if self.stage == "READY" and knee_angle >= 148.0:
            self.stage = "UP"

        active_errors: list[str] = []
        new_rep = False
        new_error: str | None = None
        status = "Good form"

        if knee_angle < 135.0 and hip_angle < 55.0:
            err = "Torso leaning forward — keep chest up"
            active_errors.append(err)
            self._rep_had_error = True
            if self._record_error(err, ts):
                new_error = err

        if self.stage in ("READY", "UP"):
            if knee_angle < 142.0:
                self.stage = "DESCENDING"
                self._attempt_min_angle = knee_angle
                self._attempt_min_secondary = hip_angle
                self._rep_had_error = bool(active_errors)
                status = "Lowering into squat"
            else:
                status = "Ready — bend knees to start squat"

        elif self.stage == "DESCENDING":
            self._attempt_min_angle = min(self._attempt_min_angle, knee_angle)
            self._attempt_min_secondary = min(self._attempt_min_secondary, hip_angle)

            if knee_angle <= 114.0:
                self.stage = "DOWN"
                status = "Good depth — drive back up"
            elif knee_angle >= 153.0:
                if self._attempt_min_angle <= 138.0:
                    err = "Shallow squat — bend knees deeper"
                    active_errors.append(err)
                    if self._record_error(err, ts):
                        new_error = err
                    status = err
                self.stage = "UP"
                self._attempt_min_angle = 180.0
                self._attempt_min_secondary = 180.0
                self._rep_had_error = False
            else:
                status = "Squat lower for full depth"

        elif self.stage == "DOWN":
            self._attempt_min_angle = min(self._attempt_min_angle, knee_angle)
            self._attempt_min_secondary = min(self._attempt_min_secondary, hip_angle)

            if knee_angle >= 153.0:
                self.rep_count += 1
                new_rep = True
                if not self._rep_had_error:
                    self.clean_reps += 1
                    status = f"Rep {self.rep_count} completed — great depth!"
                else:
                    status = f"Rep {self.rep_count} counted — watch torso posture"
                self.stage = "UP"
                self._attempt_min_angle = 180.0
                self._attempt_min_secondary = 180.0
                self._rep_had_error = False
            else:
                status = "Good depth — stand back up"

        if active_errors and not new_rep:
            status = active_errors[0]

        self.last_status = status
        return FrameAnalysis(
            exercise="squat",
            rep_count=self.rep_count,
            clean_reps=self.clean_reps,
            stage=self.stage,
            primary_angle=knee_angle,
            secondary_angle=hip_angle,
            form_ok=(len(active_errors) == 0),
            status_message=status,
            active_errors=active_errors,
            error_counts=dict(self.error_counts),
            new_rep_completed=new_rep,
            new_error_detected=new_error,
            overlay_labels=[
                (knee_2d, f"Knee: {int(round(knee_angle))} deg"),
                (hip_2d, f"Hip: {int(round(hip_angle))} deg"),
            ],
            landmarks_visible=True,
        )

    def _analyze_pushup(
        self,
        landmarks: Sequence[Any],
        world_landmarks: Sequence[Any] | None,
        width: int,
        height: int,
        ts: float,
    ) -> FrameAnalysis:
        side = _select_best_side(
            landmarks,
            (LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST, LEFT_HIP, LEFT_ANKLE),
            (RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST, RIGHT_HIP, RIGHT_ANKLE),
        )
        if side is None:
            return FrameAnalysis(
                exercise="pushup",
                rep_count=self.rep_count,
                clean_reps=self.clean_reps,
                stage=self.stage,
                primary_angle=self._smooth_primary,
                secondary_angle=self._smooth_secondary,
                form_ok=True,
                status_message="Position camera so shoulder, elbow, hip, and ankle are visible",
                error_counts=dict(self.error_counts),
                landmarks_visible=False,
            )

        idx = (
            (LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST, LEFT_HIP, LEFT_ANKLE)
            if side == "left"
            else (RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST, RIGHT_HIP, RIGHT_ANKLE)
        )
        el_2d = _lm_xyzvp(landmarks[idx[1]])[:2]
        hip_2d = _lm_xyzvp(landmarks[idx[3]])[:2]

        # Use 3D world coords when available for plank orientation & sag vs pike check
        if world_landmarks is not None and len(world_landmarks) > idx[4]:
            sh_p = _lm_xyzvp(world_landmarks[idx[0]])[:3]
            hip_p = _lm_xyzvp(world_landmarks[idx[3]])[:3]
            ank_p = _lm_xyzvp(world_landmarks[idx[4]])[:3]
            horiz = math.hypot(sh_p[0] - ank_p[0], sh_p[2] - ank_p[2])
            dy = abs(sh_p[1] - ank_p[1])
            body_tilt_deg = math.degrees(math.atan2(dy, max(horiz, 1e-5)))
            sag_margin = 0.03
        else:
            sh_2d = _lm_xyzvp(landmarks[idx[0]])[:2]
            ank_2d = _lm_xyzvp(landmarks[idx[4]])[:2]
            sh_p = (sh_2d[0], sh_2d[1], 0.0)
            hip_p = (hip_2d[0], hip_2d[1], 0.0)
            ank_p = (ank_2d[0], ank_2d[1], 0.0)
            dx = abs(sh_2d[0] - ank_2d[0]) * width
            dy = abs(sh_2d[1] - ank_2d[1]) * height
            body_tilt_deg = math.degrees(math.atan2(dy, max(dx, 1e-5)))
            sag_margin = 0.025

        raw_elbow = self._joint_angle(
            landmarks, world_landmarks, idx[0], idx[1], idx[2], width, height
        )
        raw_hip = self._joint_angle(
            landmarks, world_landmarks, idx[0], idx[3], idx[4], width, height
        )
        elbow_angle = self._ema(self._smooth_primary, raw_elbow)
        hip_angle = self._ema(self._smooth_secondary, raw_hip)
        self._smooth_primary = elbow_angle
        self._smooth_secondary = hip_angle

        if body_tilt_deg > 48.0:
            return FrameAnalysis(
                exercise="pushup",
                rep_count=self.rep_count,
                clean_reps=self.clean_reps,
                stage="READY",
                primary_angle=elbow_angle,
                secondary_angle=hip_angle,
                form_ok=True,
                status_message="Get into plank position to begin push-ups",
                error_counts=dict(self.error_counts),
                overlay_labels=[
                    (el_2d, f"Elbow: {int(round(elbow_angle))} deg"),
                    (hip_2d, f"Body: {int(round(hip_angle))} deg"),
                ],
                landmarks_visible=True,
            )

        if self.stage == "READY" and elbow_angle >= 148.0:
            self.stage = "UP"

        active_errors: list[str] = []
        new_rep = False
        new_error: str | None = None
        status = "Good plank form"

        if hip_angle < 152.0:
            vec = (ank_p[0] - sh_p[0], ank_p[2] - sh_p[2])
            norm_sq = vec[0] * vec[0] + vec[1] * vec[1]
            if norm_sq > 1e-6:
                t = ((hip_p[0] - sh_p[0]) * vec[0] + (hip_p[2] - sh_p[2]) * vec[1]) / norm_sq
                t = max(0.0, min(1.0, t))
                line_y = sh_p[1] + t * (ank_p[1] - sh_p[1])
            else:
                line_y = (sh_p[1] + ank_p[1]) / 2.0

            if hip_p[1] > line_y + sag_margin:
                err = "Sagging hips — tighten core and lift hips"
            else:
                err = "Hips too high — lower into a straight plank"

            active_errors.append(err)
            self._rep_had_error = True
            if self._record_error(err, ts):
                new_error = err

        if self.stage in ("READY", "UP"):
            if elbow_angle < 140.0:
                self.stage = "DESCENDING"
                self._attempt_min_angle = elbow_angle
                self._rep_had_error = bool(active_errors)
                status = "Lowering chest"
            else:
                status = "Plank ready — lower chest to begin"

        elif self.stage == "DESCENDING":
            self._attempt_min_angle = min(self._attempt_min_angle, elbow_angle)

            if elbow_angle <= 102.0:
                self.stage = "DOWN"
                status = "Good depth — push back up"
            elif elbow_angle >= 148.0:
                if self._attempt_min_angle <= 135.0:
                    err = "Incomplete push-up — lower chest further"
                    active_errors.append(err)
                    if self._record_error(err, ts):
                        new_error = err
                    status = err
                self.stage = "UP"
                self._attempt_min_angle = 180.0
                self._rep_had_error = False
            else:
                status = "Lower chest closer to floor"

        elif self.stage == "DOWN":
            self._attempt_min_angle = min(self._attempt_min_angle, elbow_angle)

            if elbow_angle >= 148.0:
                self.rep_count += 1
                new_rep = True
                if not self._rep_had_error:
                    self.clean_reps += 1
                    status = f"Push-up {self.rep_count} completed — solid form!"
                else:
                    status = f"Push-up {self.rep_count} counted — keep body straight"
                self.stage = "UP"
                self._attempt_min_angle = 180.0
                self._rep_had_error = False
            else:
                status = "Push all the way up"

        if active_errors and not new_rep:
            status = active_errors[0]

        self.last_status = status
        return FrameAnalysis(
            exercise="pushup",
            rep_count=self.rep_count,
            clean_reps=self.clean_reps,
            stage=self.stage,
            primary_angle=elbow_angle,
            secondary_angle=hip_angle,
            form_ok=(len(active_errors) == 0),
            status_message=status,
            active_errors=active_errors,
            error_counts=dict(self.error_counts),
            new_rep_completed=new_rep,
            new_error_detected=new_error,
            overlay_labels=[
                (el_2d, f"Elbow: {int(round(elbow_angle))} deg"),
                (hip_2d, f"Hip: {int(round(hip_angle))} deg"),
            ],
            landmarks_visible=True,
        )

    def _update_curl_arm(
        self,
        state: _CurlArmState,
        landmarks: Sequence[Any],
        world_landmarks: Sequence[Any] | None,
        sh_idx: int,
        el_idx: int,
        wr_idx: int,
        hip_idx: int,
        hip_visible: bool,
        width: int,
        height: int,
        ts: float,
    ) -> tuple[float, float | None, list[str], bool, str | None]:
        raw_elbow = self._joint_angle(
            landmarks, world_landmarks, sh_idx, el_idx, wr_idx, width, height
        )
        elbow_angle = self._ema(state.smooth_elbow, raw_elbow)
        state.smooth_elbow = elbow_angle

        swing_angle: float | None = None
        if hip_visible:
            raw_swing = self._joint_angle(
                landmarks, world_landmarks, hip_idx, sh_idx, el_idx, width, height
            )
            swing_angle = self._ema(state.smooth_swing, raw_swing)
            state.smooth_swing = swing_angle

        arm_errors: list[str] = []
        new_error: str | None = None
        completed = False

        if swing_angle is not None and elbow_angle < 138.0 and swing_angle > 34.0:
            err = "Swinging elbows — keep upper arms pinned to your sides"
            arm_errors.append(err)
            state.had_error_in_rep = True
            if self._record_error(err, ts):
                new_error = err

        if state.stage == "DOWN":
            if elbow_angle < 135.0:
                state.stage = "CURLING"
                state.min_elbow_angle = elbow_angle
                state.had_error_in_rep = bool(arm_errors)
        elif state.stage == "CURLING":
            state.min_elbow_angle = min(state.min_elbow_angle, elbow_angle)
            if elbow_angle <= 62.0:
                state.stage = "UP"
            elif elbow_angle >= 145.0:
                if state.min_elbow_angle <= 115.0:
                    err = "Incomplete curl — curl weight all the way up"
                    arm_errors.append(err)
                    if self._record_error(err, ts):
                        new_error = err
                state.stage = "DOWN"
                state.min_elbow_angle = 180.0
                state.had_error_in_rep = False
        elif state.stage == "UP":
            state.min_elbow_angle = min(state.min_elbow_angle, elbow_angle)
            if elbow_angle >= 145.0:
                completed = True
                state.stage = "DOWN"
                state.min_elbow_angle = 180.0

        return elbow_angle, swing_angle, arm_errors, completed, new_error

    def _analyze_bicep_curl(
        self,
        landmarks: Sequence[Any],
        world_landmarks: Sequence[Any] | None,
        width: int,
        height: int,
        ts: float,
    ) -> FrameAnalysis:
        left_vis = min(
            min(_lm_xyzvp(landmarks[i])[3], _lm_xyzvp(landmarks[i])[4])
            for i in (LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST)
        )
        right_vis = min(
            min(_lm_xyzvp(landmarks[i])[3], _lm_xyzvp(landmarks[i])[4])
            for i in (RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST)
        )
        left_hip_ok = min(_lm_xyzvp(landmarks[LEFT_HIP])[3], _lm_xyzvp(landmarks[LEFT_HIP])[4]) >= MIN_LANDMARK_VISIBILITY
        right_hip_ok = min(_lm_xyzvp(landmarks[RIGHT_HIP])[3], _lm_xyzvp(landmarks[RIGHT_HIP])[4]) >= MIN_LANDMARK_VISIBILITY

        left_ok = left_vis >= MIN_LANDMARK_VISIBILITY
        right_ok = right_vis >= MIN_LANDMARK_VISIBILITY

        if not left_ok and not right_ok:
            return FrameAnalysis(
                exercise="bicep_curl",
                rep_count=self.rep_count,
                clean_reps=self.clean_reps,
                stage=self.stage,
                primary_angle=None,
                secondary_angle=None,
                form_ok=True,
                status_message="Step back so shoulders, elbows, and wrists are visible",
                error_counts=dict(self.error_counts),
                landmarks_visible=False,
            )

        active_errors: list[str] = []
        overlay_labels: list[tuple[tuple[float, float], str]] = []
        new_error: str | None = None
        completed_flags: list[bool] = []
        arm_clean_flags: list[bool] = []
        angles_primary: list[float] = []
        angles_secondary: list[float] = []

        if left_ok:
            l_el_2d = _lm_xyzvp(landmarks[LEFT_ELBOW])[:2]
            l_elb, l_swg, l_errs, l_done, l_new_err = self._update_curl_arm(
                self._left_arm,
                landmarks,
                world_landmarks,
                LEFT_SHOULDER,
                LEFT_ELBOW,
                LEFT_WRIST,
                LEFT_HIP,
                left_hip_ok,
                width,
                height,
                ts,
            )
            angles_primary.append(l_elb)
            if l_swg is not None:
                angles_secondary.append(l_swg)
            overlay_labels.append((l_el_2d, f"L: {int(round(l_elb))} deg"))
            active_errors.extend(l_errs)
            if l_new_err and not new_error:
                new_error = l_new_err
            if l_done:
                completed_flags.append(True)
                arm_clean_flags.append(not self._left_arm.had_error_in_rep)
                self._left_arm.had_error_in_rep = False

        if right_ok:
            r_el_2d = _lm_xyzvp(landmarks[RIGHT_ELBOW])[:2]
            r_elb, r_swg, r_errs, r_done, r_new_err = self._update_curl_arm(
                self._right_arm,
                landmarks,
                world_landmarks,
                RIGHT_SHOULDER,
                RIGHT_ELBOW,
                RIGHT_WRIST,
                RIGHT_HIP,
                right_hip_ok,
                width,
                height,
                ts,
            )
            angles_primary.append(r_elb)
            if r_swg is not None:
                angles_secondary.append(r_swg)
            overlay_labels.append((r_el_2d, f"R: {int(round(r_elb))} deg"))
            for e in r_errs:
                if e not in active_errors:
                    active_errors.append(e)
            if r_new_err and not new_error:
                new_error = r_new_err
            if r_done:
                completed_flags.append(True)
                arm_clean_flags.append(not self._right_arm.had_error_in_rep)
                self._right_arm.had_error_in_rep = False

        new_rep = False
        if completed_flags and (ts - self._last_curl_rep_ts) >= 0.50:
            self.rep_count += 1
            new_rep = True
            self._last_curl_rep_ts = ts
            if all(arm_clean_flags):
                self.clean_reps += 1

        primary_angle = min(angles_primary) if angles_primary else None
        secondary_angle = max(angles_secondary) if angles_secondary else None

        stages = []
        if left_ok:
            stages.append(self._left_arm.stage)
        if right_ok:
            stages.append(self._right_arm.stage)
        if "UP" in stages:
            self.stage = "UP"
        elif "CURLING" in stages:
            self.stage = "CURLING"
        else:
            self.stage = "DOWN"

        if active_errors:
            status = active_errors[0]
        elif new_rep:
            status = f"Curl {self.rep_count} completed — steady control!"
        elif self.stage == "UP":
            status = "Peak squeeze — lower slowly"
        elif self.stage == "CURLING":
            status = "Keep elbow tucked as you curl"
        else:
            status = "Arm extended — curl weight up"

        self.last_status = status
        return FrameAnalysis(
            exercise="bicep_curl",
            rep_count=self.rep_count,
            clean_reps=self.clean_reps,
            stage=self.stage,
            primary_angle=primary_angle,
            secondary_angle=secondary_angle,
            form_ok=(len(active_errors) == 0),
            status_message=status,
            active_errors=active_errors,
            error_counts=dict(self.error_counts),
            new_rep_completed=new_rep,
            new_error_detected=new_error,
            overlay_labels=overlay_labels,
            landmarks_visible=True,
        )
