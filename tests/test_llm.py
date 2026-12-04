"""The Gemini wrapper must give up on a slow or overloaded model so the agent can fall back."""

import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from pydantic import BaseModel

from duco.llm.gemini import GeminiClient, LLMUnavailable


class Answer(BaseModel):
    ok: bool


class _Slow(BaseHTTPRequestHandler):
    paths: list[str] = []

    def do_POST(self):
        _Slow.paths.append(self.path)
        time.sleep(5)
        self.send_response(200)
        self.end_headers()

    def log_message(self, *args):
        pass


@pytest.fixture
def slow_server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Slow)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


def test_slow_model_times_out_and_raises_llm_unavailable(slow_server):
    client = GeminiClient("test-key", "slow-model", "slow-tts", timeout_s=1, base_url=slow_server)
    started = time.monotonic()
    with pytest.raises(LLMUnavailable):
        client.generate_text("hello")
    assert time.monotonic() - started < 4


def test_timeout_is_configurable_from_env(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_TIMEOUT_S", "7")
    client = GeminiClient.from_env(mode="online")
    assert client.timeout_s == 7


def test_model_that_timed_out_is_skipped_for_the_rest_of_the_run(slow_server):
    client = GeminiClient("test-key", "slow-model", "slow-tts", timeout_s=1, base_url=slow_server)
    with pytest.raises(LLMUnavailable):
        client.generate_text("first")
    started = time.monotonic()
    with pytest.raises(LLMUnavailable, match="skipped"):
        client.generate_json("second", schema=Answer)
    assert time.monotonic() - started < 0.5


def test_calls_use_the_beta_api_that_supports_speech(slow_server):
    """The SDK defaults to API v1, which rejects speechConfig (Gemini TTS) with HTTP 400."""
    client = GeminiClient("test-key", "slow-model", "slow-tts", timeout_s=1, base_url=slow_server)
    _Slow.paths.clear()
    with pytest.raises(LLMUnavailable):
        client.tts("hello")
    assert _Slow.paths and _Slow.paths[0].startswith("/v1beta/")


class _Flaky(BaseHTTPRequestHandler):
    """Answers 503 for the first ``failures`` requests, then a valid generateContent response."""

    failures = 0
    calls = 0

    def do_POST(self):
        _Flaky.calls += 1
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        if _Flaky.calls <= _Flaky.failures:
            body, code = b'{"error": {"code": 503, "message": "high demand", "status": "UNAVAILABLE"}}', 503
        else:
            body, code = b'{"candidates": [{"content": {"role": "model", "parts": [{"text": "ok"}]}}]}', 200
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def flaky_server():
    _Flaky.calls = 0
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Flaky)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


def test_brief_overload_is_retried_before_giving_up(flaky_server):
    _Flaky.failures = 2
    client = GeminiClient("test-key", "busy-model", "tts", timeout_s=5, base_url=flaky_server, retry_delays=(0, 0))
    assert client.generate_text("hello") == "ok"
    assert _Flaky.calls == 3


def test_persistent_overload_skips_the_model_after_retries(flaky_server):
    _Flaky.failures = 99
    client = GeminiClient("test-key", "busy-model", "tts", timeout_s=5, base_url=flaky_server, retry_delays=(0, 0))
    with pytest.raises(LLMUnavailable, match="503"):
        client.generate_text("first")
    with pytest.raises(LLMUnavailable, match="skipped"):
        client.generate_text("second")
    assert _Flaky.calls == 3
