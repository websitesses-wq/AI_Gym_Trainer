"""One-command launcher for Real-Time AI Gym Trainer (for VS Code or terminal)."""

from __future__ import annotations

import os
import subprocess
import sys
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _venv_python() -> Path:
    if os.name == "nt":
        return ROOT / ".venv" / "Scripts" / "python.exe"
    return ROOT / ".venv" / "bin" / "python"


def _ensure_environment() -> Path:
    py = _venv_python()
    if py.exists():
        return py

    print("Virtual environment not found. Creating .venv and installing dependencies...")
    venv.create(ROOT / ".venv", with_pip=True)
    subprocess.check_call([str(py), "-m", "pip", "install", "--upgrade", "pip"])
    subprocess.check_call([str(py), "-m", "pip", "install", "-r", str(ROOT / "requirements.txt")])
    return py


def main() -> int:
    os.chdir(ROOT)
    py = _ensure_environment()
    port = os.getenv("PORT", "8501")

    print("\nStarting Real-Time AI Gym Trainer...")
    print(f"Open in browser: http://localhost:{port}")
    print("Press Ctrl+C in this terminal to stop the server.\n")

    cmd = [
        str(py),
        "-m",
        "streamlit",
        "run",
        str(ROOT / "app.py"),
        "--server.port",
        port,
    ]
    try:
        return subprocess.call(cmd)
    except KeyboardInterrupt:
        print("\nServer stopped.")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
