"""Tests for SQLite user authentication and workout session history."""

from __future__ import annotations

import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from src.db import (
    authenticate_user,
    delete_session,
    get_connection,
    get_user_sessions,
    get_user_summary,
    init_db,
    register_user,
    save_workout_session,
)


class DatabaseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "test_gym.db"
        init_db(self.db_path)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_fresh_database_has_no_pre_stored_users_or_sessions(self) -> None:
        with closing(get_connection(self.db_path)) as conn:
            users_count = conn.execute("SELECT COUNT(*) FROM users;").fetchone()[0]
            sessions_count = conn.execute("SELECT COUNT(*) FROM workout_sessions;").fetchone()[0]
        self.assertEqual(users_count, 0)
        self.assertEqual(sessions_count, 0)

    def test_register_and_authenticate_user(self) -> None:
        ok, _, user = register_user("alex_fit", "Alex Kumar", "secret123", self.db_path)
        self.assertTrue(ok)
        self.assertIsNotNone(user)

        # Duplicate username rejected (case-insensitive)
        dup_ok, dup_msg, dup_user = register_user("ALEX_FIT", "Alex Two", "secret123", self.db_path)
        self.assertFalse(dup_ok)
        self.assertIsNone(dup_user)
        self.assertIn("already registered", dup_msg)

        # Password is hashed, not stored plaintext
        with closing(get_connection(self.db_path)) as conn:
            stored = conn.execute("SELECT password_hash FROM users WHERE id = ?;", (user["id"],)).fetchone()[0]
        self.assertTrue(stored.startswith("pbkdf2_sha256$"))
        self.assertNotIn("secret123", stored)

        # Wrong password rejected, valid password accepted
        bad_ok, _, _ = authenticate_user("alex_fit", "wrongpass", self.db_path)
        self.assertFalse(bad_ok)
        good_ok, _, auth_user = authenticate_user("alex_fit", "secret123", self.db_path)
        self.assertTrue(good_ok)
        self.assertEqual(auth_user["id"], user["id"])

    def test_workout_session_crud_and_summary(self) -> None:
        _, _, u1 = register_user("user_one", "User One", "password12", self.db_path)
        _, _, u2 = register_user("user_two", "User Two", "password12", self.db_path)
        assert u1 and u2

        s1 = save_workout_session(
            user_id=u1["id"],
            exercise="squat",
            rep_count=10,
            clean_reps=8,
            form_errors={"Shallow squat": 2},
            duration_seconds=45,
            coaching_feedback="Good set overall.",
            db_path=self.db_path,
        )
        save_workout_session(
            user_id=u1["id"],
            exercise="pushup",
            rep_count=5,
            clean_reps=5,
            form_errors={},
            duration_seconds=30,
            coaching_feedback="Clean push-ups.",
            db_path=self.db_path,
        )

        sessions = get_user_sessions(u1["id"], db_path=self.db_path)
        self.assertEqual(len(sessions), 2)
        squat_only = get_user_sessions(u1["id"], exercise_filter="squat", db_path=self.db_path)
        self.assertEqual(len(squat_only), 1)
        self.assertEqual(squat_only[0]["form_errors"], {"Shallow squat": 2})

        summary = get_user_summary(u1["id"], db_path=self.db_path)
        self.assertEqual(summary["total_sessions"], 2)
        self.assertEqual(summary["total_reps"], 15)
        self.assertEqual(summary["total_clean_reps"], 13)
        self.assertEqual(summary["top_exercise"], "squat")
        self.assertAlmostEqual(summary["form_accuracy_pct"], 86.7, places=1)

        # Other user cannot delete user_one's session
        self.assertFalse(delete_session(s1, u2["id"], db_path=self.db_path))
        self.assertTrue(delete_session(s1, u1["id"], db_path=self.db_path))
        self.assertEqual(len(get_user_sessions(u1["id"], db_path=self.db_path)), 1)


if __name__ == "__main__":
    unittest.main()
