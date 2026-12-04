"""Thin, failure-tolerant wrapper around the Google Gen AI SDK (Gemini).

Every public method either returns a value or raises ``LLMUnavailable`` — callers catch that one
exception and fall back to their offline path, recording a ``fallback`` event in the agent trace.
"""

from __future__ import annotations

import io
import os
import wave
from pathlib import Path
from typing import TypeVar

from dotenv import load_dotenv
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)

MIME = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".pdf": "application/pdf"}


class LLMUnavailable(RuntimeError):
    """The LLM could not be used (no key, offline mode, network/quota error, invalid response)."""


def resolve_mode(override: str | None = None) -> str:
    load_dotenv()
    mode = (override or os.getenv("DUCO_MODE", "auto")).lower()
    if mode not in {"auto", "online", "offline"}:
        raise ValueError(f"DUCO_MODE must be auto, online or offline (got {mode!r})")
    if mode == "auto":
        return "online" if os.getenv("GEMINI_API_KEY") else "offline"
    return mode


class GeminiClient:
    def __init__(self, api_key: str, model: str, tts_model: str) -> None:
        from google import genai

        self.model = model
        self.tts_model = tts_model
        self._client = genai.Client(api_key=api_key)

    @classmethod
    def from_env(cls, mode: str | None = None) -> GeminiClient | None:
        """Return a client when running online with a key, else ``None`` (offline)."""
        load_dotenv()
        mode = mode or resolve_mode()
        key = os.getenv("GEMINI_API_KEY", "").strip()
        if mode == "offline" or not key:
            if mode == "online" and not key:
                raise LLMUnavailable("DUCO_MODE=online but GEMINI_API_KEY is not set")
            return None
        return cls(key, os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
                   os.getenv("GEMINI_TTS_MODEL", "gemini-2.5-flash-preview-tts"))

    def _parts(self, prompt: str, files: list[Path]) -> list:
        from google.genai import types

        parts: list = []
        for f in files:
            parts.append(types.Part.from_bytes(data=Path(f).read_bytes(),
                                               mime_type=MIME.get(Path(f).suffix.lower(), "application/octet-stream")))
        parts.append(prompt)
        return parts

    def generate_json(self, prompt: str, schema: type[T], files: list[Path] | None = None) -> T:
        from google.genai import types

        try:
            resp = self._client.models.generate_content(
                model=self.model,
                contents=self._parts(prompt, files or []),
                config=types.GenerateContentConfig(response_mime_type="application/json", response_schema=schema,
                                                   temperature=0),
            )
            if isinstance(resp.parsed, schema):
                return resp.parsed
            return schema.model_validate_json(resp.text or "")
        except Exception as exc:  # network, quota, safety block, schema mismatch
            raise LLMUnavailable(f"Gemini JSON call failed: {exc}") from exc

    def generate_text(self, prompt: str, files: list[Path] | None = None, temperature: float = 0.3) -> str:
        from google.genai import types

        try:
            resp = self._client.models.generate_content(
                model=self.model, contents=self._parts(prompt, files or []),
                config=types.GenerateContentConfig(temperature=temperature),
            )
            text = (resp.text or "").strip()
            if not text:
                raise ValueError("empty response")
            return text
        except Exception as exc:
            raise LLMUnavailable(f"Gemini text call failed: {exc}") from exc

    def tts(self, text: str, voice: str = "Kore") -> bytes:
        """Synthesize speech; returns WAV bytes (24 kHz, 16-bit mono)."""
        from google.genai import types

        try:
            resp = self._client.models.generate_content(
                model=self.tts_model,
                contents=text,
                config=types.GenerateContentConfig(
                    response_modalities=["AUDIO"],
                    speech_config=types.SpeechConfig(voice_config=types.VoiceConfig(
                        prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice))),
                ),
            )
            pcm = resp.candidates[0].content.parts[0].inline_data.data
        except Exception as exc:
            raise LLMUnavailable(f"Gemini TTS failed: {exc}") from exc
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(24000)
            wav.writeframes(pcm)
        return buf.getvalue()
