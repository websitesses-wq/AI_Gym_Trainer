"""End-to-end UI flow test using Streamlit AppTest against a fresh temporary DB."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from streamlit.testing.v1 import AppTest


class AppUiTests(unittest.TestCase):
    def test_fresh_app_auth_navigation_and_history_flow(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "ui_test.db"
            app_path = Path(__file__).resolve().parent.parent / "app.py"
            fake_ctx = SimpleNamespace(state=SimpleNamespace(playing=False))

            with (
                patch.dict(os.environ, {"DB_PATH": str(db_path)}),
                patch("streamlit_webrtc.webrtc_streamer", return_value=fake_ctx),
            ):
                at = AppTest.from_file(str(app_path), default_timeout=20)
                at.run()
                self.assertFalse(at.exception)

                tab_labels = [t.label for t in at.tabs]
                self.assertEqual(tab_labels, ["Sign In", "Create Account"])

                # Register a fresh user through the Create Account form
                at.text_input[2].set_value("Sumukh Test")
                at.text_input[3].set_value("sumukh_fresh")
                at.text_input[4].set_value("pass1234")
                at.text_input[5].set_value("pass1234")
                at.button[1].click()
                at.run()
                self.assertFalse(at.exception)
                self.assertIsNotNone(at.session_state["user"])
                self.assertEqual(at.session_state["user"]["username"], "sumukh_fresh")

                # Verify Live Workout controls rendered
                self.assertEqual(at.selectbox[0].value, "squat")

                # Switch to Workout History -> should show empty fresh state
                at.sidebar.radio[0].set_value("Workout History")
                at.run()
                self.assertFalse(at.exception)
                self.assertTrue(
                    any("No workout sessions recorded yet" in info.value for info in at.info)
                )

                # Switch to Coaching & Setup and click Test Coach
                at.sidebar.radio[0].set_value("Coaching & Setup")
                at.run()
                self.assertFalse(at.exception)
                test_btn = [b for b in at.button if b.label == "Test Coach"][0]
                test_btn.click()
                at.run()
                self.assertFalse(at.exception)
                self.assertTrue(any("Rule-based" in info.value for info in at.info))

                # Sign out returns cleanly to auth screen
                at.sidebar.button[0].click()
                at.run()
                self.assertFalse(at.exception)
                self.assertIsNone(at.session_state["user"])


if __name__ == "__main__":
    unittest.main()
