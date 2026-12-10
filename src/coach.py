"""LLM coaching feedback generator with clean fallback when no API key is configured."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import requests

from src.exercises import EXERCISES


@dataclass
class CoachingConfig:
    provider: str = "auto"  # auto | gemini | openai | groq | custom | rule
    api_key: str = ""
    model: str = ""
    base_url: str = ""


def resolve_coaching_config(override: dict[str, str] | None = None) -> CoachingConfig:
    """Resolve LLM provider settings from explicit override or environment variables."""
    override = override or {}
    provider = (override.get("provider") or os.getenv("LLM_PROVIDER", "auto")).strip().lower()
    explicit_key = (override.get("api_key") or os.getenv("LLM_API_KEY", "")).strip()
    explicit_model = (override.get("model") or os.getenv("LLM_MODEL", "")).strip()
    explicit_base = (override.get("base_url") or os.getenv("LLM_BASE_URL", "")).strip()

    if provider == "rule":
        return CoachingConfig(provider="rule")

    gemini_key = explicit_key if provider == "gemini" else os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY", "")
    openai_key = explicit_key if provider == "openai" else os.getenv("OPENAI_API_KEY", "")
    groq_key = explicit_key if provider == "groq" else os.getenv("GROQ_API_KEY", "")

    if provider == "auto":
        if explicit_key and explicit_base:
            return CoachingConfig(
                provider="custom",
                api_key=explicit_key,
                model=explicit_model or "gpt-4o-mini",
                base_url=explicit_base,
            )
        if gemini_key:
            return CoachingConfig(
                provider="gemini",
                api_key=gemini_key.strip(),
                model=explicit_model or "gemini-2.5-flash",
            )
        if openai_key:
            return CoachingConfig(
                provider="openai",
                api_key=openai_key.strip(),
                model=explicit_model or "gpt-4o-mini",
                base_url="https://api.openai.com/v1",
            )
        if groq_key:
            return CoachingConfig(
                provider="groq",
                api_key=groq_key.strip(),
                model=explicit_model or "llama-3.1-8b-instant",
                base_url="https://api.groq.com/openai/v1",
            )
        return CoachingConfig(provider="rule")

    if provider == "gemini" and gemini_key:
        return CoachingConfig(
            provider="gemini",
            api_key=gemini_key.strip(),
            model=explicit_model or "gemini-2.5-flash",
        )
    if provider == "openai" and (explicit_key or openai_key):
        return CoachingConfig(
            provider="openai",
            api_key=(explicit_key or openai_key).strip(),
            model=explicit_model or "gpt-4o-mini",
            base_url=explicit_base or "https://api.openai.com/v1",
        )
    if provider == "groq" and (explicit_key or groq_key):
        return CoachingConfig(
            provider="groq",
            api_key=(explicit_key or groq_key).strip(),
            model=explicit_model or "llama-3.1-8b-instant",
            base_url=explicit_base or "https://api.groq.com/openai/v1",
        )
    if provider == "custom" and explicit_key and explicit_base:
        return CoachingConfig(
            provider="custom",
            api_key=explicit_key,
            model=explicit_model or "gpt-4o-mini",
            base_url=explicit_base,
        )

    return CoachingConfig(provider="rule")


def _call_gemini(prompt: str, cfg: CoachingConfig) -> str:
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{cfg.model}:generateContent?key={cfg.api_key}"
    )
    payload: dict[str, Any] = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.4, "maxOutputTokens": 120},
    }
    resp = requests.post(url, json=payload, timeout=8)
    resp.raise_for_status()
    data = resp.json()
    candidates = data.get("candidates") or []
    if not candidates:
        raise ValueError("Empty Gemini response")
    parts = candidates[0].get("content", {}).get("parts", [])
    text = " ".join(part.get("text", "") for part in parts).strip()
    if not text:
        raise ValueError("No text returned by Gemini")
    return text


def _call_openai_compatible(prompt: str, cfg: CoachingConfig) -> str:
    endpoint = cfg.base_url.rstrip("/") + "/chat/completions"
    headers = {
        "Authorization": f"Bearer {cfg.api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": cfg.model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a concise, supportive certified fitness trainer. "
                    "Respond in 1 to 2 short spoken sentences with actionable form cues."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.4,
        "max_tokens": 110,
    }
    resp = requests.post(endpoint, headers=headers, json=payload, timeout=8)
    resp.raise_for_status()
    data = resp.json()
    choices = data.get("choices") or []
    if not choices:
        raise ValueError("Empty LLM response")
    text = (choices[0].get("message", {}).get("content") or "").strip()
    if not text:
        raise ValueError("No content returned by LLM")
    return text


def _build_rule_fallback(
    exercise: str,
    rep_count: int,
    clean_reps: int,
    error_counts: dict[str, int],
    duration_seconds: int,
    mode: str,
) -> str:
    ex_name = EXERCISES.get(exercise, {}).get("name", exercise).lower()
    if error_counts:
        top_error, top_count = max(error_counts.items(), key=lambda item: item[1])
        if mode == "live":
            return f"You are on rep {rep_count}. Focus on fixing: {top_error.lower()}."
        return (
            f"You completed {rep_count} {ex_name} in {duration_seconds} seconds with "
            f"{clean_reps} clean reps. Watch out for {top_error.lower()}, detected {top_count} time"
            f"{'s' if top_count != 1 else ''}."
        )

    if rep_count == 0:
        return f"Step into frame and perform your {ex_name} with steady, controlled movement."

    if mode == "live":
        return f"Nice pace — {rep_count} {ex_name} completed with solid form. Keep it steady."
    return (
        f"Great session! You finished {rep_count} {ex_name} in {duration_seconds} seconds "
        f"with clean form throughout."
    )


def generate_coaching_feedback(
    exercise: str,
    rep_count: int,
    clean_reps: int,
    error_counts: dict[str, int],
    duration_seconds: int = 0,
    mode: str = "summary",
    override_config: dict[str, str] | None = None,
) -> tuple[str, str]:
    """Generate personalised coaching feedback.

    Returns (feedback_text, source_label).
    """
    cfg = resolve_coaching_config(override_config)
    ex_name = EXERCISES.get(exercise, {}).get("name", exercise)
    error_summary = (
        ", ".join(f"{err} ({cnt}x)" for err, cnt in error_counts.items())
        if error_counts
        else "None"
    )

    if mode == "live":
        prompt = (
            f"During a live {ex_name} workout, the user has completed {rep_count} reps "
            f"({clean_reps} with clean form). Detected form issues: {error_summary}. "
            "Give one short, encouraging coaching cue (max 22 words) they can listen to mid-set."
        )
    else:
        prompt = (
            f"The user finished a {ex_name} workout session: {rep_count} total reps, "
            f"{clean_reps} clean reps, duration {duration_seconds} seconds, "
            f"form errors: {error_summary}. "
            "Write a short, personalised 2-sentence post-workout summary and one next-session tip."
        )

    if cfg.provider == "gemini":
        try:
            text = _call_gemini(prompt, cfg)
            return text, f"Gemini ({cfg.model})"
        except Exception:
            pass
    elif cfg.provider in ("openai", "groq", "custom"):
        try:
            text = _call_openai_compatible(prompt, cfg)
            return text, f"{cfg.provider.title()} ({cfg.model})"
        except Exception:
            pass

    fallback = _build_rule_fallback(
        exercise=exercise,
        rep_count=rep_count,
        clean_reps=clean_reps,
        error_counts=error_counts,
        duration_seconds=duration_seconds,
        mode=mode,
    )
    return fallback, "Rule-based Coach (set API key for LLM)"
