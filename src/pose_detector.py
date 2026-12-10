"""MediaPipe BlazePose landmarker and high-speed OpenCV skeleton/HUD overlay."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import cv2
import mediapipe as mp
import numpy as np
import requests
from mediapipe.tasks.python import core, vision

from src.exercises import FrameAnalysis

MODEL_URLS: dict[str, str] = {
    "lite": (
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
    ),
    "full": (
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        "pose_landmarker_full/float16/latest/pose_landmarker_full.task"
    ),
}
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
DEFAULT_MODEL_VARIANT = "full"

_MODEL_DOWNLOAD_LOCK = threading.Lock()

# Keep body skeleton connections (shoulders, arms, torso, legs) cleanly visible
# while omitting dense facial mesh lines.
BODY_CONNECTIONS: tuple[tuple[int, int], ...] = tuple(
    (conn.start, conn.end)
    for conn in vision.PoseLandmarksConnections.POSE_LANDMARKS
    if conn.start >= 11 and conn.end >= 11
)
KEY_JOINTS = (11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28)


@dataclass
class SmoothPoint:
    """Lightweight smoothed 2D normalized landmark."""

    x: float
    y: float
    z: float
    visibility: float
    presence: float


def get_model_path(variant: str = DEFAULT_MODEL_VARIANT) -> Path:
    safe_variant = variant if variant in MODEL_URLS else DEFAULT_MODEL_VARIANT
    return MODELS_DIR / f"pose_landmarker_{safe_variant}.task"


def ensure_pose_model(
    model_path: Path | None = None,
    variant: str = DEFAULT_MODEL_VARIANT,
) -> Path:
    """Ensure the requested BlazePose .task model exists locally, downloading if missing."""
    safe_variant = variant if variant in MODEL_URLS else DEFAULT_MODEL_VARIANT
    target = model_path or get_model_path(safe_variant)
    if target.exists() and target.stat().st_size > 100_000:
        return target

    with _MODEL_DOWNLOAD_LOCK:
        if target.exists() and target.stat().st_size > 100_000:
            return target
        target.parent.mkdir(parents=True, exist_ok=True)
        resp = requests.get(MODEL_URLS[safe_variant], timeout=60)
        resp.raise_for_status()
        tmp_path = target.with_suffix(".tmp")
        tmp_path.write_bytes(resp.content)
        tmp_path.replace(target)
    return target


def smooth_pose_landmarks(
    previous: list[SmoothPoint] | None,
    current: Sequence[Any] | None,
) -> list[SmoothPoint] | None:
    """Adaptive velocity-based smoothing to remove BlazePose jitter without lag."""
    if current is None:
        return None

    smoothed: list[SmoothPoint] = []
    for idx, lm in enumerate(current):
        cx = float(lm.x)
        cy = float(lm.y)
        cz = float(getattr(lm, "z", 0.0))
        vis = float(getattr(lm, "visibility", 1.0))
        pres = float(getattr(lm, "presence", 1.0))

        if previous is not None and idx < len(previous):
            px = previous[idx].x
            py = previous[idx].y
            pz = previous[idx].z
            speed = abs(cx - px) + abs(cy - py)
            # Fast motion -> high alpha for instant tracking; steady -> stronger damping
            alpha = 0.78 if speed > 0.035 else (0.55 if speed > 0.012 else 0.35)
            cx = alpha * cx + (1.0 - alpha) * px
            cy = alpha * cy + (1.0 - alpha) * py
            cz = alpha * cz + (1.0 - alpha) * pz

        smoothed.append(SmoothPoint(x=cx, y=cy, z=cz, visibility=vis, presence=pres))
    return smoothed


class PoseDetector:
    """Wrapper around MediaPipe PoseLandmarker (33 BlazePose 2D + 3D world landmarks)."""

    def __init__(
        self,
        model_path: Path | None = None,
        variant: str = DEFAULT_MODEL_VARIANT,
        video_mode: bool = True,
        min_detection_confidence: float = 0.45,
        min_presence_confidence: float = 0.45,
        min_tracking_confidence: float = 0.50,
    ) -> None:
        self.variant = variant if variant in MODEL_URLS else DEFAULT_MODEL_VARIANT
        resolved_model = ensure_pose_model(model_path, variant=self.variant)
        self.video_mode = video_mode
        running_mode = (
            vision.RunningMode.VIDEO if video_mode else vision.RunningMode.IMAGE
        )
        options = vision.PoseLandmarkerOptions(
            base_options=core.base_options.BaseOptions(
                model_asset_path=str(resolved_model)
            ),
            running_mode=running_mode,
            num_poses=1,
            min_pose_detection_confidence=min_detection_confidence,
            min_pose_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = vision.PoseLandmarker.create_from_options(options)
        self._last_ts_ms: int = 0
        self._lock = threading.Lock()

    def detect_pose(
        self,
        frame_bgr: np.ndarray,
        is_rgb: bool = False,
    ) -> tuple[list[Any] | None, list[Any] | None]:
        """Detect 33 2D image landmarks and 33 3D metric world landmarks."""
        if frame_bgr is None or frame_bgr.size == 0:
            return None, None

        rgb = frame_bgr if is_rgb else cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        if not rgb.flags["C_CONTIGUOUS"]:
            rgb = np.ascontiguousarray(rgb)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        with self._lock:
            if self.video_mode:
                now_ms = int(time.monotonic() * 1000)
                ts_ms = max(self._last_ts_ms + 1, now_ms)
                self._last_ts_ms = ts_ms
                result = self._landmarker.detect_for_video(mp_image, ts_ms)
            else:
                result = self._landmarker.detect(mp_image)

        if not result.pose_landmarks:
            return None, None
        landmarks_2d = list(result.pose_landmarks[0])
        landmarks_3d = (
            list(result.pose_world_landmarks[0])
            if getattr(result, "pose_world_landmarks", None)
            else None
        )
        return landmarks_2d, landmarks_3d

    def detect(self, frame_bgr: np.ndarray) -> list[Any] | None:
        """Detect 33 2D body landmarks in a BGR OpenCV frame."""
        landmarks_2d, _ = self.detect_pose(frame_bgr)
        return landmarks_2d

    def close(self) -> None:
        with self._lock:
            self._landmarker.close()


def draw_pose_overlay(
    frame_bgr: np.ndarray,
    landmarks: Sequence[Any] | None,
    analysis: FrameAnalysis,
    exercise_label: str,
    in_place: bool = False,
) -> np.ndarray:
    """Draw resolution-scaled skeleton landmarks, joint angles, and HUD banner."""
    annotated = frame_bgr if in_place else frame_bgr.copy()
    height, width = annotated.shape[:2]
    scale = max(1.0, height / 480.0)
    line_thick = max(2, round(2.2 * scale))
    joint_r_in = max(4, round(4.5 * scale))
    joint_r_out = joint_r_in + max(1, round(1.5 * scale))
    font_scale_lbl = 0.48 * scale
    font_scale_hud = 0.52 * scale
    font_scale_msg = 0.44 * scale
    font_thick = max(1, round(1.3 * scale))

    # Colors in BGR
    line_color = (128, 175, 16) if analysis.form_ok else (58, 68, 228)
    joint_fill = (255, 255, 255)
    joint_ring = (110, 118, 15) if analysis.form_ok else (45, 50, 210)

    if landmarks and len(landmarks) >= 29:
        points: dict[int, tuple[int, int]] = {}
        for idx in range(11, min(len(landmarks), 33)):
            lm = landmarks[idx]
            vis = float(getattr(lm, "visibility", 1.0))
            pres = float(getattr(lm, "presence", 1.0))
            if vis >= 0.35 and pres >= 0.35:
                px = int(max(0, min(width - 1, lm.x * width)))
                py = int(max(0, min(height - 1, lm.y * height)))
                points[idx] = (px, py)

        for start_idx, end_idx in BODY_CONNECTIONS:
            if start_idx in points and end_idx in points:
                cv2.line(
                    annotated,
                    points[start_idx],
                    points[end_idx],
                    line_color,
                    line_thick,
                    cv2.LINE_AA,
                )

        for idx in KEY_JOINTS:
            if idx in points:
                pt = points[idx]
                cv2.circle(annotated, pt, joint_r_in, joint_fill, -1, cv2.LINE_AA)
                cv2.circle(annotated, pt, joint_r_out, joint_ring, max(1, round(1.8 * scale)), cv2.LINE_AA)

    bar_h = min(int(46 * scale), height)

    # Joint angle callouts near vertices
    for (nx, ny), label in analysis.overlay_labels:
        pad = int(6 * scale)
        px = int(max(12, min(width - int(150 * scale), nx * width + 10 * scale)))
        py = int(max(bar_h + int(16 * scale), min(height - int(14 * scale), ny * height - 10 * scale)))
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale_lbl, font_thick)
        cv2.rectangle(
            annotated,
            (px - pad, py - th - pad),
            (px + tw + pad, py + pad),
            (24, 34, 48),
            -1,
        )
        cv2.putText(
            annotated,
            label,
            (px, py),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale_lbl,
            (255, 255, 255),
            font_thick,
            cv2.LINE_AA,
        )

    # Blend only the top HUD ROI strip instead of copying the entire frame
    roi = annotated[:bar_h, :]
    dark_strip = np.full_like(roi, (20, 30, 42))
    cv2.addWeighted(dark_strip, 0.78, roi, 0.22, 0, roi)

    hud_left = f"{exercise_label.upper()}  |  REPS: {analysis.rep_count}  |  STAGE: {analysis.stage}"
    cv2.putText(
        annotated,
        hud_left,
        (int(14 * scale), int(20 * scale)),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale_hud,
        (248, 250, 252),
        font_thick,
        cv2.LINE_AA,
    )

    msg_color = (167, 243, 208) if analysis.form_ok else (132, 148, 255)
    cv2.putText(
        annotated,
        analysis.status_message[:68],
        (int(14 * scale), int(39 * scale)),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale_msg,
        msg_color,
        font_thick,
        cv2.LINE_AA,
    )

    return annotated
