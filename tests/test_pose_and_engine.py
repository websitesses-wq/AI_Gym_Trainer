"""Integration tests for MediaPipe PoseDetector, OpenCV overlay, and TrainerEngine."""

from __future__ import annotations

import unittest

import av
import numpy as np

from src.engine import TrainerEngine
from src.exercises import FrameAnalysis
from src.pose_detector import PoseDetector, draw_pose_overlay
from src.webrtc_tuning import apply_high_fps_webrtc_tuning


class PoseAndEngineTests(unittest.TestCase):
    def test_pose_detector_and_overlay_on_bgr_frame(self) -> None:
        detector = PoseDetector(video_mode=True)
        try:
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            landmarks = detector.detect(frame)
            self.assertIsNone(landmarks)

            analysis = FrameAnalysis(
                exercise="squat",
                rep_count=2,
                clean_reps=2,
                stage="UP",
                primary_angle=165.0,
                secondary_angle=170.0,
                form_ok=True,
                status_message="Good form",
                overlay_labels=[((0.5, 0.6), "Knee: 165 deg")],
            )
            annotated = draw_pose_overlay(frame, landmarks, analysis, "Squats")
            self.assertEqual(annotated.shape, frame.shape)
            self.assertEqual(annotated.dtype, np.uint8)
            self.assertGreater(int(annotated.sum()), 0)
        finally:
            detector.close()

    def test_trainer_engine_processes_av_frame(self) -> None:
        engine = TrainerEngine(exercise="bicep_curl", model_variant="lite")
        try:
            raw = np.zeros((480, 640, 3), dtype=np.uint8)
            av_frame = av.VideoFrame.from_ndarray(raw, format="bgr24")
            out_frame = engine.process_video_frame(av_frame)
            self.assertEqual(out_frame.width, 640)
            self.assertEqual(out_frame.height, 480)

            sync_res = engine.process_frame_sync(raw)
            self.assertEqual(sync_res.exercise, "bicep_curl")

            snap = engine.get_snapshot()
            self.assertEqual(snap.exercise, "bicep_curl")
            self.assertEqual(snap.frames_processed, 1)
            self.assertEqual(snap.video_width, 640)
            self.assertEqual(snap.video_height, 480)
            self.assertEqual(snap.rep_count, 0)

            engine.set_exercise("pushup")
            self.assertEqual(engine.get_snapshot().exercise, "pushup")
            engine.reset_session()
            self.assertEqual(engine.get_snapshot().frames_processed, 0)
        finally:
            engine.close()

    def test_webrtc_tuning_sets_60fps_and_high_bitrate(self) -> None:
        import aiortc.codecs as codecs_pkg
        import aiortc.codecs.h264 as h264_mod
        import aiortc.codecs.vpx as vpx_mod
        import aiortc.rtcpeerconnection as pc_mod

        apply_high_fps_webrtc_tuning()
        self.assertEqual(h264_mod.MAX_FRAME_RATE, 60)
        self.assertEqual(vpx_mod.MAX_FRAME_RATE, 60)
        self.assertGreaterEqual(h264_mod.MAX_BITRATE, 35_000_000)
        self.assertGreaterEqual(vpx_mod.MAX_BITRATE, 25_000_000)
        self.assertEqual(codecs_pkg.CODECS["video"][0].name.upper(), "H264")
        # Verify find_common_codecs puts H264 first even if remote offer lists VP8 first
        vp8 = next(c for c in codecs_pkg.CODECS["video"] if c.name.upper() == "VP8")
        h264 = next(c for c in codecs_pkg.CODECS["video"] if c.name.upper() == "H264")
        common = pc_mod.find_common_codecs(codecs_pkg.CODECS["video"], [vp8, h264])
        self.assertEqual(common[0].name.upper(), "H264")


if __name__ == "__main__":
    unittest.main()
