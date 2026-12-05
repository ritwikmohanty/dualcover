"""Thin, failure-tolerant wrapper around the Google Gen AI SDK (Gemini).

Every public method either returns a value or raises ``LLMUnavailable``; callers catch that one
exception and fall back to their offline path, recording a ``fallback`` event in the agent trace.

Each request has a timeout (``GEMINI_TIMEOUT_S``, default 45 s). An overloaded (5xx) or rate-limited (429) model is
retried twice with a short backoff. A model that still fails, or that timed out, is skipped for the rest of the run,
so one slow model costs at most one timeout, not one per call.
"""

from __future__ import annotations

import io
import os
import re
import time
import wave
from pathlib import Path
from typing import TypeVar

from dotenv import load_dotenv
from google.genai.errors import APIError
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)

DEFAULT_TIMEOUT_S = 45.0
API_VERSION = "v1beta"  # the SDK's default (v1) rejects speechConfig, so Gemini TTS needs the beta API
UNAVAILABLE_CODES = {429, 500, 502, 503, 504}
RETRY_DELAYS_S = (1.0, 3.0)  # waits before the 2nd and 3rd attempt after an overload or rate-limit response
MIME = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".pdf": "application/pdf"}


def plain_dashes(text: str) -> str:
    """House style: no em dashes in anything the app shows or sends; a clause break becomes a comma."""
    return re.sub(r"\s*\u2014\s*", ", ", text)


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
    def __init__(self, api_key: str, model: str, tts_model: str, timeout_s: float = DEFAULT_TIMEOUT_S,
                 base_url: str | None = None, retry_delays: tuple[float, ...] = RETRY_DELAYS_S) -> None:
        from google import genai
        from google.genai import types

        self.model = model
        self.tts_model = tts_model
        self.timeout_s = timeout_s
        self.retry_delays = retry_delays
        self._down: dict[str, str] = {}  # model → why it was given up on in this run
        self._client = genai.Client(api_key=api_key,
                                    http_options=types.HttpOptions(api_version=API_VERSION, timeout=int(timeout_s * 1000),
                                                                   base_url=base_url))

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
                   os.getenv("GEMINI_TTS_MODEL", "gemini-2.5-flash-preview-tts"),
                   timeout_s=float(os.getenv("GEMINI_TIMEOUT_S", DEFAULT_TIMEOUT_S)))

    def _call(self, what: str, model: str, fn):
        """Run one SDK call; turn every failure into ``LLMUnavailable`` and remember models that are down."""
        if model in self._down:
            raise LLMUnavailable(f"{what} skipped: {model} was unavailable earlier in this run ({self._down[model]})")
        for delay in (*self.retry_delays, None):
            try:
                return fn()
            except Exception as exc:  # network, timeout, quota, safety block, schema mismatch
                overloaded = isinstance(exc, APIError) and exc.code in UNAVAILABLE_CODES
                if overloaded and delay is not None:
                    time.sleep(delay)
                    continue
                if _is_unavailable(exc):
                    self._down[model] = type(exc).__name__ if not isinstance(exc, APIError) else f"HTTP {exc.code}"
                raise LLMUnavailable(f"{what} failed: {exc}") from exc
        raise AssertionError("unreachable")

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

        def call() -> T:
            resp = self._client.models.generate_content(
                model=self.model,
                contents=self._parts(prompt, files or []),
                config=types.GenerateContentConfig(response_mime_type="application/json", response_schema=schema,
                                                   temperature=0),
            )
            if isinstance(resp.parsed, schema):
                return resp.parsed
            return schema.model_validate_json(resp.text or "")

        return self._call("Gemini JSON call", self.model, call)

    def generate_text(self, prompt: str, files: list[Path] | None = None, temperature: float = 0.3) -> str:
        from google.genai import types

        def call() -> str:
            resp = self._client.models.generate_content(
                model=self.model, contents=self._parts(prompt, files or []),
                config=types.GenerateContentConfig(temperature=temperature),
            )
            text = plain_dashes((resp.text or "").strip())
            if not text:
                raise ValueError("empty response")
            return text

        return self._call("Gemini text call", self.model, call)

    def transcribe(self, audio: bytes, mime_type: str) -> str:
        """Turn a recorded voice note into plain text, word for word."""
        from google.genai import types

        def call() -> str:
            resp = self._client.models.generate_content(
                model=self.model,
                contents=[types.Part.from_bytes(data=audio, mime_type=mime_type),
                          "Transcribe this voice note word for word in the language spoken. It is addressed to "
                          "an insurance assistant called DuCO-Agent; names that may come up include Priya, Aarav, "
                          "Insurer1 (Plan A) and Insurer2 (Plan B). Return only the transcript: no labels, "
                          "timestamps or commentary."],
                config=types.GenerateContentConfig(temperature=0),
            )
            text = plain_dashes((resp.text or "").strip())
            if not text:
                raise ValueError("empty transcript")
            return text

        return self._call("Gemini transcription", self.model, call)

    def tts(self, text: str, voice: str = "Kore") -> bytes:
        """Synthesize speech; returns WAV bytes (24 kHz, 16-bit mono)."""
        from google.genai import types

        def call() -> bytes:
            resp = self._client.models.generate_content(
                model=self.tts_model,
                contents=text,
                config=types.GenerateContentConfig(
                    response_modalities=["AUDIO"],
                    speech_config=types.SpeechConfig(voice_config=types.VoiceConfig(
                        prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice))),
                ),
            )
            return resp.candidates[0].content.parts[0].inline_data.data

        pcm = self._call("Gemini TTS", self.tts_model, call)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(24000)
            wav.writeframes(pcm)
        return buf.getvalue()


def _is_unavailable(exc: Exception) -> bool:
    """True when the model itself is out of reach (timeout, connection, overload, rate limit), not a bad answer."""
    if isinstance(exc, APIError):
        return exc.code in UNAVAILABLE_CODES
    if isinstance(exc, TimeoutError | ConnectionError):
        return True
    # The SDK's HTTP layer may be httpx or a vendored copy (``httpx2``), so match its transport errors by name.
    return any(cls.__name__ in {"TimeoutException", "TransportError"} and cls.__module__.startswith("httpx")
               for cls in type(exc).__mro__)
