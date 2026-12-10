"""SQLite persistence for user accounts and workout history."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "gym_trainer.db"
PBKDF2_ITERATIONS = 200_000


def get_db_path() -> Path:
    """Return the configured SQLite database path."""
    configured = os.getenv("DB_PATH", "").strip()
    return Path(configured) if configured else DEFAULT_DB_PATH


def get_connection(db_path: Path | None = None) -> sqlite3.Connection:
    """Open a SQLite connection with foreign keys and row factory enabled."""
    target = db_path or get_db_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


@contextmanager
def _open_db(db_path: Path | None = None) -> Iterator[sqlite3.Connection]:
    """Open a SQLite connection, manage transaction, and always close it."""
    conn = get_connection(db_path)
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def init_db(db_path: Path | None = None) -> None:
    """Initialize empty users and workout_sessions tables if they do not exist."""
    with _open_db(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                full_name TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS workout_sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                exercise TEXT NOT NULL,
                rep_count INTEGER NOT NULL DEFAULT 0,
                clean_reps INTEGER NOT NULL DEFAULT 0,
                form_errors TEXT NOT NULL DEFAULT '{}',
                error_count INTEGER NOT NULL DEFAULT 0,
                duration_seconds INTEGER NOT NULL DEFAULT 0,
                coaching_feedback TEXT NOT NULL DEFAULT '',
                session_date TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
            );
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_sessions_user_date
            ON workout_sessions (user_id, session_date DESC);
            """
        )
        conn.commit()


def _hash_password(password: str, salt: str | None = None) -> str:
    salt_hex = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt_hex.encode("utf-8"),
        PBKDF2_ITERATIONS,
    ).hex()
    return f"pbkdf2_sha256${PBKDF2_ITERATIONS}${salt_hex}${digest}"


def _verify_password(password: str, stored_hash: str) -> bool:
    try:
        scheme, iter_str, salt_hex, expected_hex = stored_hash.split("$", 3)
        if scheme != "pbkdf2_sha256":
            return False
        iterations = int(iter_str)
    except ValueError:
        return False

    actual_hex = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt_hex.encode("utf-8"),
        iterations,
    ).hex()
    return hmac.compare_digest(actual_hex, expected_hex)


def register_user(
    username: str,
    full_name: str,
    password: str,
    db_path: Path | None = None,
) -> tuple[bool, str, dict[str, Any] | None]:
    """Create a new user account. Returns (ok, message, user_dict)."""
    clean_username = username.strip()
    clean_name = full_name.strip()

    if len(clean_username) < 3:
        return False, "Username must be at least 3 characters long.", None
    if not clean_username.replace("_", "").replace("-", "").isalnum():
        return False, "Username may contain only letters, numbers, '-' and '_'.", None
    if len(clean_name) < 2:
        return False, "Please enter your full name.", None
    if len(password) < 6:
        return False, "Password must be at least 6 characters long.", None

    init_db(db_path)
    now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
    pw_hash = _hash_password(password)

    try:
        with _open_db(db_path) as conn:
            cursor = conn.execute(
                """
                INSERT INTO users (username, full_name, password_hash, created_at)
                VALUES (?, ?, ?, ?);
                """,
                (clean_username, clean_name, pw_hash, now_iso),
            )
            conn.commit()
            user_id = cursor.lastrowid
    except sqlite3.IntegrityError:
        return False, "That username is already registered. Please choose another.", None

    user = {
        "id": user_id,
        "username": clean_username,
        "full_name": clean_name,
        "created_at": now_iso,
    }
    return True, "Account created successfully.", user


def authenticate_user(
    username: str,
    password: str,
    db_path: Path | None = None,
) -> tuple[bool, str, dict[str, Any] | None]:
    """Authenticate an existing user by username and password."""
    clean_username = username.strip()
    if not clean_username or not password:
        return False, "Enter both username and password.", None

    init_db(db_path)
    with _open_db(db_path) as conn:
        row = conn.execute(
            """
            SELECT id, username, full_name, password_hash, created_at
            FROM users
            WHERE username = ?;
            """,
            (clean_username,),
        ).fetchone()

    if row is None or not _verify_password(password, row["password_hash"]):
        return False, "Invalid username or password.", None

    user = {
        "id": row["id"],
        "username": row["username"],
        "full_name": row["full_name"],
        "created_at": row["created_at"],
    }
    return True, "Signed in successfully.", user


def save_workout_session(
    user_id: int,
    exercise: str,
    rep_count: int,
    clean_reps: int,
    form_errors: dict[str, int],
    duration_seconds: int,
    coaching_feedback: str = "",
    db_path: Path | None = None,
) -> int:
    """Persist a completed workout session for the user and return session ID."""
    init_db(db_path)
    error_total = int(sum(form_errors.values())) if form_errors else 0
    errors_json = json.dumps(form_errors or {}, ensure_ascii=False)
    now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")

    with _open_db(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO workout_sessions (
                user_id,
                exercise,
                rep_count,
                clean_reps,
                form_errors,
                error_count,
                duration_seconds,
                coaching_feedback,
                session_date
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                user_id,
                exercise,
                int(rep_count),
                int(clean_reps),
                errors_json,
                error_total,
                max(0, int(duration_seconds)),
                coaching_feedback.strip(),
                now_iso,
            ),
        )
        conn.commit()
        return int(cursor.lastrowid)


def get_user_sessions(
    user_id: int,
    exercise_filter: str | None = None,
    limit: int = 100,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Return workout sessions for a user ordered newest first."""
    init_db(db_path)
    query = """
        SELECT id, user_id, exercise, rep_count, clean_reps, form_errors,
               error_count, duration_seconds, coaching_feedback, session_date
        FROM workout_sessions
        WHERE user_id = ?
    """
    params: list[Any] = [user_id]
    if exercise_filter and exercise_filter != "all":
        query += " AND exercise = ?"
        params.append(exercise_filter)

    query += " ORDER BY session_date DESC, id DESC LIMIT ?;"
    params.append(int(limit))

    with _open_db(db_path) as conn:
        rows = conn.execute(query, params).fetchall()

    sessions: list[dict[str, Any]] = []
    for row in rows:
        try:
            parsed_errors = json.loads(row["form_errors"] or "{}")
        except json.JSONDecodeError:
            parsed_errors = {}
        sessions.append(
            {
                "id": row["id"],
                "user_id": row["user_id"],
                "exercise": row["exercise"],
                "rep_count": row["rep_count"],
                "clean_reps": row["clean_reps"],
                "form_errors": parsed_errors,
                "error_count": row["error_count"],
                "duration_seconds": row["duration_seconds"],
                "coaching_feedback": row["coaching_feedback"],
                "session_date": row["session_date"],
            }
        )
    return sessions


def get_user_summary(user_id: int, db_path: Path | None = None) -> dict[str, Any]:
    """Compute aggregate workout metrics for a user."""
    sessions = get_user_sessions(user_id, limit=500, db_path=db_path)
    if not sessions:
        return {
            "total_sessions": 0,
            "total_reps": 0,
            "total_clean_reps": 0,
            "total_errors": 0,
            "form_accuracy_pct": 0.0,
            "top_exercise": None,
        }

    total_reps = sum(s["rep_count"] for s in sessions)
    total_clean = sum(s["clean_reps"] for s in sessions)
    total_errors = sum(s["error_count"] for s in sessions)

    counts_by_ex: dict[str, int] = {}
    for s in sessions:
        ex = s["exercise"]
        counts_by_ex[ex] = counts_by_ex.get(ex, 0) + s["rep_count"]

    top_ex = max(counts_by_ex.items(), key=lambda item: item[1])[0] if counts_by_ex else None
    accuracy = round((total_clean / total_reps) * 100.0, 1) if total_reps > 0 else 0.0

    return {
        "total_sessions": len(sessions),
        "total_reps": total_reps,
        "total_clean_reps": total_clean,
        "total_errors": total_errors,
        "form_accuracy_pct": accuracy,
        "top_exercise": top_ex,
    }


def delete_session(session_id: int, user_id: int, db_path: Path | None = None) -> bool:
    """Delete one workout session owned by user_id."""
    init_db(db_path)
    with _open_db(db_path) as conn:
        cursor = conn.execute(
            "DELETE FROM workout_sessions WHERE id = ? AND user_id = ?;",
            (int(session_id), int(user_id)),
        )
        conn.commit()
        return cursor.rowcount > 0
