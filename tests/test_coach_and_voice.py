"""Tests for LLM coaching feedback and gTTS voice synthesis."""

from __future__ import annotations

import os
import unittest
from unittest.mock import MagicMock, patch

from src.coach import generate_coaching_feedback, resolve_coaching_config
from src.voice import synthesize_speech


class CoachAndVoiceTests(unittest.TestCase):
    def test_default_resolves_to_rule_when_no_env_keys(self) -> None:
        clean_env = {
            k: v
            for k, v in os.environ.items()
            if k not in {"GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY", "GROQ_API_KEY", "LLM_API_KEY", "LLM_PROVIDER"}
        }
        with patch.dict(os.environ, clean_env, clear=True):
            cfg = resolve_coaching_config()
            self.assertEqual(cfg.provider, "rule")
            text, source = generate_coaching_feedback(
                exercise="squat",
                rep_count=6,
                clean_reps=4,
                error_counts={"Shallow squat — bend knees deeper": 2},
                duration_seconds=32,
                mode="summary",
            )
            self.assertIn("6 squats", text)
            self.assertIn("shallow squat", text.lower())
            self.assertIn("Rule-based", source)

    def test_gemini_api_path_with_mocked_response(self) -> None:
        mock_resp = MagicMock()
        mock_resp.raise_for_status.return_value = None
        mock_resp.json.return_value = {
            "candidates": [
                {"content": {"parts": [{"text": "Great depth on those squats! Keep your chest lifted."}]}}
            ]
        }
        with patch("src.coach.requests.post", return_value=mock_resp) as post_mock:
            text, source = generate_coaching_feedback(
                exercise="squat",
                rep_count=10,
                clean_reps=10,
                error_counts={},
                duration_seconds=40,
                mode="summary",
                override_config={"provider": "gemini", "api_key": "fake-key", "model": "gemini-2.5-flash"},
            )
        post_mock.assert_called_once()
        self.assertIn("Great depth", text)
        self.assertEqual(source, "Gemini (gemini-2.5-flash)")

    def test_voice_synthesis_handles_empty_and_output(self) -> None:
        self.assertIsNone(synthesize_speech("   "))
        with patch("src.voice.gTTS") as mock_gtts:
            instance = mock_gtts.return_value
            instance.write_to_fp.side_effect = lambda buf: buf.write(b"ID3testmp3")
            audio = synthesize_speech("Keep your back straight")
        self.assertEqual(audio, b"ID3testmp3")


if __name__ == "__main__":
    unittest.main()
