"""Zero-lag thread-safe workout engine decoupling 30 FPS display from pose inference."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any

import av
import cv2
import numpy as np

cv2.setNumThreads(2)

from src.exercises import EXERCISES, ExerciseAnalyzer, FrameAnalysis
from src.pose_detector import (
    DEFAULT_MODEL_VARIANT,
    PoseDetector,
    SmoothPoint,
    draw_pose_overlay,
    smooth_pose_landmarks,
)


@dataclass
class EngineSnapshot:
    exercise: str
    rep_count: int
    clean_reps: int
    stage: str
    primary_angle: float | None
    secondary_angle: float | None
    form_ok: bool
    status_message: str
    error_counts: dict[str, int]
    duration_seconds: int
    landmarks_visible: bool
    frames_processed: int
    pose_fps: float
    video_fps: float
    video_width: int
    video_height: int


class TrainerEngine:
    """Coordinates live WebRTC video pass-through with decoupled MediaPipe inference."""

    def __init__(
        self,
        exercise: str = "squat",
        model_variant: str = DEFAULT_MODEL_VARIANT,
    ) -> None:
        self._lock = threading.Lock()
        self._slot_lock = threading.Lock()
        self._detector_lock = threading.Lock()
        self._infer_event = threading.Event()
        self._stop_event = threading.Event()

        self.analyzer = ExerciseAnalyzer(exercise=exercise)
        self._model_variant = model_variant
        self._detector: PoseDetector | None = None
        self._detector_error: str | None = None
        self._pending_detector_variant: str | None = model_variant

        self._started_at: float | None = None
        self._frames_processed: int = 0
        self._pose_frames_processed: int = 0
        self._fps_window_start: float = time.monotonic()
        self._fps_video_count: int = 0
        self._fps_pose_count: int = 0
        self._video_fps: float = 0.0
        self._pose_fps: float = 0.0
        self._video_width: int = 0
        self._video_height: int = 0

        self._latest_landmarks: list[SmoothPoint] | None = None
        self._latest_analysis: FrameAnalysis | None = None
        self._pending_cue: dict[str, Any] | None = None
        self._last_cue_ts: float = 0.0
        self._cue_cooldown_sec: float = 9.0

        # Single-slot mailbox: always keeps only the newest camera frame
        self._pending_frame: tuple[np.ndarray, int, int] | None = None

        self._worker_thread = threading.Thread(
            target=self._inference_loop,
            name="pose_inference_worker",
            daemon=True,
        )
        self._worker_thread.start()

    def _ensure_detector_locked(self) -> PoseDetector | None:
        with self._lock:
            target_variant = self._pending_detector_variant
            self._pending_detector_variant = None

        if target_variant is not None:
            if self._detector is not None and self._detector.variant != target_variant:
                self._detector.close()
                self._detector = None
            if self._detector is None:
                try:
                    self._detector = PoseDetector(variant=target_variant, video_mode=True)
                    with self._lock:
                        self._detector_error = None
                except Exception as exc:
                    with self._lock:
                        self._detector_error = str(exc)
        return self._detector

    def set_model_variant(self, variant: str) -> None:
        with self._lock:
            if variant != self._model_variant:
                self._model_variant = variant
                self._pending_detector_variant = variant
        self._infer_event.set()

    def set_exercise(self, exercise: str) -> None:
        with self._slot_lock:
            self._pending_frame = None
        with self._lock:
            if exercise != self.analyzer.exercise:
                self.analyzer.set_exercise(exercise)
                self._started_at = None
                self._latest_analysis = None
                self._pending_cue = None
                self._frames_processed = 0
                self._pose_frames_processed = 0

    def reset_session(self) -> None:
        with self._slot_lock:
            self._pending_frame = None
        with self._lock:
            self.analyzer.reset()
            self._started_at = None
            self._latest_analysis = None
            self._pending_cue = None
            self._frames_processed = 0
            self._pose_frames_processed = 0

    def _run_pose_step(self, img_bgr: np.ndarray, width: int, height: int) -> None:
        with self._detector_lock:
            detector = self._ensure_detector_locked()
            if detector is None:
                return
            landmarks_2d, landmarks_3d = detector.detect_pose(img_bgr, is_rgb=False)
        now = time.monotonic()

        with self._lock:
            if self._started_at is None:
                self._started_at = now
            self._pose_frames_processed += 1
            self._fps_pose_count += 1

            smoothed_2d = smooth_pose_landmarks(self._latest_landmarks, landmarks_2d)
            self._latest_landmarks = smoothed_2d

            analysis = self.analyzer.process_landmarks(
                smoothed_2d,
                frame_width=width,
                frame_height=height,
                now=now,
                world_landmarks=landmarks_3d,
            )
            self._latest_analysis = analysis

            should_queue_cue = False
            cue_reason = ""
            if analysis.new_error_detected:
                should_queue_cue = True
                cue_reason = "form_error"
            elif (
                analysis.new_rep_completed
                and analysis.rep_count > 0
                and analysis.rep_count % 5 == 0
            ):
                should_queue_cue = True
                cue_reason = "milestone"

            if should_queue_cue and (now - self._last_cue_ts) >= self._cue_cooldown_sec:
                self._last_cue_ts = now
                self._pending_cue = {
                    "reason": cue_reason,
                    "exercise": self.analyzer.exercise,
                    "rep_count": analysis.rep_count,
                    "clean_reps": analysis.clean_reps,
                    "error_counts": dict(analysis.error_counts),
                    "duration_seconds": int(now - self._started_at),
                    "latest_error": analysis.new_error_detected,
                }

    def _inference_loop(self) -> None:
        # Warm up PoseLandmarker immediately in background so first frame has zero stall
        with self._detector_lock:
            self._ensure_detector_locked()
        while not self._stop_event.is_set():
            triggered = self._infer_event.wait(timeout=0.25)
            if self._stop_event.is_set():
                break
            if not triggered:
                if self._pending_detector_variant is not None:
                    with self._detector_lock:
                        self._ensure_detector_locked()
                continue
            self._infer_event.clear()

            with self._slot_lock:
                item = self._pending_frame
                self._pending_frame = None
            if item is None:
                if self._pending_detector_variant is not None:
                    with self._detector_lock:
                        self._ensure_detector_locked()
                continue

            frame_bgr, width, height = item
            self._run_pose_step(frame_bgr, width, height)
            # Brief yield so asyncio WebRTC packetization/encoding keeps smooth 60 FPS
            time.sleep(0.002)

    def process_video_frame(self, frame: av.VideoFrame) -> av.VideoFrame:
        """Non-blocking frame callback: sends downscaled copy to pose worker, returns full-res frame."""
        img_bgr = cv2.flip(frame.to_ndarray(format="bgr24"), 1)
        height, width = img_bgr.shape[:2]

        # Downscale only the inference copy to 640px width for crisp landmark localization
        # while keeping full native sensor sharpness for display.
        if width > 640:
            infer_h = max(2, int(round(640 * height / width)))
            infer_frame = cv2.resize(
                img_bgr, (640, infer_h), interpolation=cv2.INTER_LINEAR
            )
        else:
            infer_frame = img_bgr.copy()

        with self._slot_lock:
            self._pending_frame = (infer_frame, width, height)
        self._infer_event.set()

        now = time.monotonic()
        with self._lock:
            if self._started_at is None:
                self._started_at = now
            self._frames_processed += 1
            self._video_width = width
            self._video_height = height
            self._fps_video_count += 1
            elapsed = now - self._fps_window_start
            if elapsed >= 1.0:
                self._video_fps = round(self._fps_video_count / elapsed, 1)
                self._pose_fps = round(self._fps_pose_count / elapsed, 1)
                self._fps_video_count = 0
                self._fps_pose_count = 0
                self._fps_window_start = now

            landmarks = self._latest_landmarks
            analysis = self._latest_analysis
            ex_key = self.analyzer.exercise
            ex_label = EXERCISES[ex_key]["name"]

            if analysis is None:
                analysis = FrameAnalysis(
                    exercise=ex_key,
                    rep_count=self.analyzer.rep_count,
                    clean_reps=self.analyzer.clean_reps,
                    stage=self.analyzer.stage,
                    primary_angle=None,
                    secondary_angle=None,
                    form_ok=True,
                    status_message="Initializing pose tracker...",
                    error_counts=dict(self.analyzer.error_counts),
                    landmarks_visible=False,
                )

        draw_pose_overlay(img_bgr, landmarks, analysis, ex_label, in_place=True)
        return av.VideoFrame.from_ndarray(img_bgr, format="bgr24")

    def process_frame_sync(self, frame_bgr: np.ndarray) -> FrameAnalysis:
        """Synchronous single-frame helper for offline testing/verification."""
        height, width = frame_bgr.shape[:2]
        self._run_pose_step(frame_bgr, width, height)
        with self._lock:
            assert self._latest_analysis is not None
            return self._latest_analysis

    def get_snapshot(self) -> EngineSnapshot:
        with self._lock:
            now = time.monotonic()
            duration = int(now - self._started_at) if self._started_at else 0
            if self._latest_analysis is None:
                return EngineSnapshot(
                    exercise=self.analyzer.exercise,
                    rep_count=self.analyzer.rep_count,
                    clean_reps=self.analyzer.clean_reps,
                    stage=self.analyzer.stage,
                    primary_angle=None,
                    secondary_angle=None,
                    form_ok=True,
                    status_message=self.analyzer.last_status,
                    error_counts=dict(self.analyzer.error_counts),
                    duration_seconds=duration,
                    landmarks_visible=False,
                    frames_processed=self._frames_processed,
                    pose_fps=self._pose_fps,
                    video_fps=self._video_fps,
                    video_width=self._video_width,
                    video_height=self._video_height,
                )

            a = self._latest_analysis
            return EngineSnapshot(
                exercise=a.exercise,
                rep_count=a.rep_count,
                clean_reps=a.clean_reps,
                stage=a.stage,
                primary_angle=a.primary_angle,
                secondary_angle=a.secondary_angle,
                form_ok=a.form_ok,
                status_message=a.status_message,
                error_counts=dict(a.error_counts),
                duration_seconds=duration,
                landmarks_visible=a.landmarks_visible,
                frames_processed=self._frames_processed,
                pose_fps=self._pose_fps,
                video_fps=self._video_fps,
                video_width=self._video_width,
                video_height=self._video_height,
            )

    def pop_pending_cue(self) -> dict[str, Any] | None:
        with self._lock:
            cue = self._pending_cue
            self._pending_cue = None
            return cue

    def get_detector_error(self) -> str | None:
        with self._lock:
            return self._detector_error

    def close(self) -> None:
        self._stop_event.set()
        self._infer_event.set()
        if self._worker_thread.is_alive():
            self._worker_thread.join(timeout=1.5)
        with self._detector_lock:
            if self._detector is not None:
                self._detector.close()
                self._detector = None
