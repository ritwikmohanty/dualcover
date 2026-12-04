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
    def do_POST(self):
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
