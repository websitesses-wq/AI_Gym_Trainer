"""Text-to-speech voice output using gTTS."""

from __future__ import annotations

import io

from gtts import gTTS


def synthesize_speech(text: str, lang: str = "en") -> bytes | None:
    """Convert feedback text to MP3 bytes via gTTS. Returns None if unavailable/offline."""
    clean_text = (text or "").strip()
    if not clean_text:
        return None

    try:
        tts = gTTS(text=clean_text, lang=lang, slow=False)
        buffer = io.BytesIO()
        tts.write_to_fp(buffer)
        buffer.seek(0)
        return buffer.read()
    except Exception:
        return None
