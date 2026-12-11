# Real-Time AI Gym Trainer

A web-based virtual fitness coach built with **Streamlit**, **WebRTC (`streamlit-webrtc`)**, **OpenCV**, **MediaPipe BlazePose**, **SQLite**, **gTTS**, and an **LLM API**.

## Features

- **User Authentication & History (SQLite)**: Fresh account registration and login with salted PBKDF2 password hashing and per-user workout history tracking (no pre-seeded user data).
- **Live Webcam Pose Tracking**: Browser-based WebRTC streaming with unbuffered 60 FPS H.264/VP8 tuning and real-time 33-landmark BlazePose skeleton rendering (2D overlay + 3D world-landmark angles) via OpenCV and MediaPipe.
- **Rule-Based Exercise Analysis & Rep Counting**:
  - **Squats**: Knee and hip angle state machine with shallow-squat and forward-lean detection.
  - **Push-ups**: Plank orientation check, elbow rep counting, sagging/piking hip detection, and depth validation.
  - **Bicep Curls**: Dual-arm/single-arm curl tracking with elbow-swing and incomplete-curl alerts.
- **AI Coaching & Voice Feedback**: Generates personalised live cues and session summaries using Google Gemini, OpenAI, Groq, or an OpenAI-compatible endpoint (with a built-in rule-based coach fallback when no API key is set) and converts feedback to speech using `gTTS`.

## Quick Start (VS Code & Local)

1. Open the folder `c:\Users\websi\Desktop\AntiGravity\Gym` in **VS Code** (`File -> Open Folder...`).
2. Run the app using any one of these methods:
   - **Press `F5`** (Run and Debug -> `Run AI Gym Trainer (Streamlit)`).
   - Or open `run.py` and click the **Run Python File (`▶`)** button in the top-right.
   - Or open the VS Code terminal (``Ctrl + ` ``) and run:
     ```powershell
     python run.py
     ```
   - Or double-click `start_app.bat` in Windows Explorer.

If running manually without `run.py`:

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

Copy `.env.example` to `.env` if you want to configure an LLM API key (`GEMINI_API_KEY`, `OPENAI_API_KEY`, or `GROQ_API_KEY`).

## Running Tests

```bash
python -m unittest discover -s tests -v
```

## Deploy to Streamlit Community Cloud

1. Open [share.streamlit.io](https://share.streamlit.io) and click **New app**.
2. Select repository **`websitesses-wq/AI_Gym_Trainer`**, branch **`main`**, and main file path **`app.py`**.
3. Under **Advanced settings**, choose **Python 3.12**.
4. *(Optional)* In **Secrets**, add your LLM API key (otherwise the built-in rule-based coach runs automatically):
   ```toml
   GEMINI_API_KEY = "your-key-here"
   ```
5. Click **Deploy**. `packages.txt` installs the required Linux OpenCV libraries and `requirements.txt` installs all Python dependencies.

## Docker Deployment

Use the included `Dockerfile`. Set `PORT` (default `8501`) and optional LLM environment variables.

> **WebRTC Note**: Browsers allow webcam access over `localhost` or `HTTPS` (Streamlit Community Cloud serves over HTTPS automatically). For restrictive NAT networks in cloud deployments, configure `WEBRTC_ICE_SERVERS` with TURN credentials in Secrets or environment variables.
