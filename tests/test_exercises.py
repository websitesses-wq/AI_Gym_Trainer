"""Tests for joint angle calculations and rule-based exercise state machines."""

from __future__ import annotations

import math
import unittest

from src.exercises import (
    LEFT_ANKLE,
    LEFT_ELBOW,
    LEFT_HIP,
    LEFT_KNEE,
    LEFT_SHOULDER,
    LEFT_WRIST,
    RIGHT_ANKLE,
    RIGHT_ELBOW,
    RIGHT_HIP,
    RIGHT_KNEE,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
    ExerciseAnalyzer,
    calculate_angle,
    calculate_angle_3d,
)


def _blank_landmarks(vis: float = 0.95) -> list[tuple[float, float, float]]:
    return [(0.5, 0.5, vis) for _ in range(33)]


def _point_at_angle(
    origin: tuple[float, float],
    length: float,
    angle_deg: float,
) -> tuple[float, float]:
    rad = math.radians(angle_deg)
    return (origin[0] + length * math.cos(rad), origin[1] + length * math.sin(rad))


def _make_squat_landmarks(knee_deg: float, hip_deg: float = 85.0) -> list[tuple[float, float, float]]:
    """Construct side-view squat landmarks with exact pixel-space knee and hip angles."""
    lms = _blank_landmarks(0.1)
    ankle = (0.50, 0.85)
    # Shin leans slightly forward (upward -75 deg from ankle)
    knee = (0.52, 0.65)
    # Vector knee -> ankle
    v_ka = (ankle[0] - knee[0], ankle[1] - knee[1])
    base_ang = math.degrees(math.atan2(v_ka[1], v_ka[0]))
    # Hip placed so angle(hip, knee, ankle) == knee_deg
    hip = _point_at_angle(knee, 0.22, base_ang - knee_deg)
    # Vector hip -> knee
    v_hk = (knee[0] - hip[0], knee[1] - hip[1])
    hk_ang = math.degrees(math.atan2(v_hk[1], v_hk[0]))
    # Shoulder placed so angle(shoulder, hip, knee) == hip_deg
    shoulder = _point_at_angle(hip, 0.24, hk_ang + hip_deg)

    for idx, pt in (
        (LEFT_SHOULDER, shoulder),
        (LEFT_HIP, hip),
        (LEFT_KNEE, knee),
        (LEFT_ANKLE, ankle),
    ):
        lms[idx] = (pt[0], pt[1], 0.96)
    return lms


def _make_pushup_landmarks(elbow_deg: float, sag_offset_y: float = 0.0) -> list[tuple[float, float, float]]:
    """Construct horizontal side-view push-up plank landmarks with exact elbow_deg."""
    lms = _blank_landmarks(0.1)
    shoulder = (0.35, 0.55)
    ankle = (0.80, 0.55)
    hip = (0.57, 0.55 + sag_offset_y)
    half_rad = math.radians(elbow_deg / 2.0)
    upper_len = 0.14
    offset_x = -upper_len * math.cos(half_rad) if elbow_deg < 179.0 else 0.0
    offset_y = upper_len * math.sin(half_rad)
    elbow = (shoulder[0] + offset_x, shoulder[1] + offset_y)
    wrist = (shoulder[0], shoulder[1] + 2.0 * offset_y)

    for idx, pt in (
        (LEFT_SHOULDER, shoulder),
        (LEFT_ELBOW, elbow),
        (LEFT_WRIST, wrist),
        (LEFT_HIP, hip),
        (LEFT_ANKLE, ankle),
    ):
        lms[idx] = (pt[0], pt[1], 0.96)
    return lms


def _make_curl_landmarks(
    left_elbow_deg: float,
    right_elbow_deg: float = 170.0,
    left_swing_deg: float = 10.0,
) -> list[tuple[float, float, float]]:
    """Construct upright bicep curl landmarks."""
    lms = _blank_landmarks(0.1)
    l_sh = (0.40, 0.30)
    l_hip = (0.40, 0.60)
    # Upper arm angle relative to downward hip vector (90 deg down)
    sh_ang = 90.0 - left_swing_deg
    l_el = _point_at_angle(l_sh, 0.16, sh_ang)
    # Forearm angle from elbow
    el_to_sh_ang = sh_ang + 180.0
    l_wr = _point_at_angle(l_el, 0.16, el_to_sh_ang - left_elbow_deg)

    r_sh = (0.60, 0.30)
    r_hip = (0.60, 0.60)
    r_el = _point_at_angle(r_sh, 0.16, 95.0)
    r_wr = _point_at_angle(r_el, 0.16, 95.0 + 180.0 - right_elbow_deg)

    for idx, pt in (
        (LEFT_SHOULDER, l_sh),
        (LEFT_ELBOW, l_el),
        (LEFT_WRIST, l_wr),
        (LEFT_HIP, l_hip),
        (RIGHT_SHOULDER, r_sh),
        (RIGHT_ELBOW, r_el),
        (RIGHT_WRIST, r_wr),
        (RIGHT_HIP, r_hip),
    ):
        lms[idx] = (pt[0], pt[1], 0.96)
    return lms


class ExerciseAnalyzerTests(unittest.TestCase):
    def test_calculate_angle_geometry(self) -> None:
        self.assertAlmostEqual(calculate_angle((0.0, 1.0), (0.0, 0.0), (1.0, 0.0), 100, 100), 90.0, places=1)
        self.assertAlmostEqual(calculate_angle((0.0, 0.0), (0.5, 0.0), (1.0, 0.0), 640, 480), 180.0, places=1)
        # Aspect-ratio invariance on 16:9 frame
        ang = calculate_angle((0.5, 0.5 - 9 / 16 * 0.2), (0.5, 0.5), (0.7, 0.5), 1280, 720)
        self.assertAlmostEqual(ang, 90.0, places=1)
        # 3D world-space angle invariance (orthogonal axes including Z depth)
        self.assertAlmostEqual(calculate_angle_3d((0.0, 1.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)), 90.0, places=1)

    def test_squat_rep_counting_and_shallow_detection(self) -> None:
        analyzer = ExerciseAnalyzer("squat", error_cooldown_sec=0.1)
        t = 1.0
        # Clean rep: stand -> descend -> bottom (85 deg) -> stand
        for knee_ang in [170, 168, 130, 105, 85, 85, 110, 140, 165, 170, 170]:
            res = analyzer.process_landmarks(_make_squat_landmarks(knee_ang, 85), 500, 500, now=t)
            t += 0.2
        self.assertEqual(res.rep_count, 1)
        self.assertEqual(res.clean_reps, 1)
        self.assertEqual(res.error_counts, {})

        # Shallow rep: bends to ~124 deg and stands back up -> flagged, not counted
        for knee_ang in [168, 135, 124, 124, 140, 168, 170, 170]:
            res = analyzer.process_landmarks(_make_squat_landmarks(knee_ang, 85), 500, 500, now=t)
            t += 0.2
        self.assertEqual(res.rep_count, 1)
        self.assertIn("Shallow squat — bend knees deeper", res.error_counts)

    def test_pushup_plank_check_and_sagging_hips(self) -> None:
        analyzer = ExerciseAnalyzer("pushup", error_cooldown_sec=0.1)
        t = 1.0
        # Clean push-up cycle
        for elb in [170, 165, 130, 90, 88, 125, 165, 170, 170]:
            res = analyzer.process_landmarks(_make_pushup_landmarks(elb, sag_offset_y=0.0), 500, 500, now=t)
            t += 0.2
        self.assertEqual(res.rep_count, 1)
        self.assertEqual(res.clean_reps, 1)

        # Sagging hips during plank (hip drops well below shoulder-ankle line)
        res = analyzer.process_landmarks(_make_pushup_landmarks(130, sag_offset_y=0.14), 500, 500, now=t)
        self.assertFalse(res.form_ok)
        self.assertIn("Sagging hips — tighten core and lift hips", res.error_counts)

    def test_bicep_curl_reps_and_elbow_swing(self) -> None:
        analyzer = ExerciseAnalyzer("bicep_curl", error_cooldown_sec=0.1)
        t = 1.0
        # Simultaneous two-arm curl should count as 1 rep
        for elb in [168, 165, 120, 50, 48, 48, 115, 165, 170, 170]:
            res = analyzer.process_landmarks(_make_curl_landmarks(elb, elb, left_swing_deg=12.0), 500, 500, now=t)
            t += 0.2
        self.assertEqual(res.rep_count, 1)
        self.assertEqual(res.clean_reps, 1)

        # Swinging elbows during curl
        res = analyzer.process_landmarks(_make_curl_landmarks(90, 170, left_swing_deg=48.0), 500, 500, now=t + 1.0)
        self.assertFalse(res.form_ok)
        self.assertIn("Swinging elbows — keep upper arms pinned to your sides", res.error_counts)

    def test_low_visibility_pauses_counting(self) -> None:
        analyzer = ExerciseAnalyzer("squat")
        res = analyzer.process_landmarks(_blank_landmarks(vis=0.1), 640, 480, now=1.0)
        self.assertFalse(res.landmarks_visible)
        self.assertEqual(res.rep_count, 0)

    def test_bicep_curl_works_when_hips_out_of_frame(self) -> None:
        analyzer = ExerciseAnalyzer("bicep_curl")
        t = 1.0
        for elb in [165, 160, 110, 52, 50, 115, 160, 165]:
            lms = _make_curl_landmarks(elb, 170.0, left_swing_deg=10.0)
            # Hide hips below frame edge
            lms[LEFT_HIP] = (0.4, 0.99, 0.1)
            lms[RIGHT_HIP] = (0.6, 0.99, 0.1)
            res = analyzer.process_landmarks(lms, 640, 480, now=t)
            t += 0.2
        self.assertTrue(res.landmarks_visible)
        self.assertEqual(res.rep_count, 1)


if __name__ == "__main__":
    unittest.main()
