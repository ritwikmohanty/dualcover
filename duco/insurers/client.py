"""Retrying client for the insurer APIs (in-process FastAPI app or a live base URL)."""

from __future__ import annotations

import time
from collections.abc import Callable
from decimal import Decimal
from typing import Any

import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient

from duco.models import Enrollment, MemberAccumulator, PlanPolicy

RETRYABLE = {429, 500, 502, 503, 504}


class InsurerError(RuntimeError):
    """Raised when an insurer call fails permanently or exhausts its retries."""


class InsurerClient:
    def __init__(
        self,
        app_or_base_url: FastAPI | str,
        max_retries: int = 3,
        backoff: float = 0.05,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        if isinstance(app_or_base_url, str):
            self._http: httpx.Client = httpx.Client(base_url=app_or_base_url, timeout=10)
        else:
            self._http = TestClient(app_or_base_url)
        self.max_retries = max_retries
        self.backoff = backoff
        self.on_event = on_event or (lambda _e: None)

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        last_error = ""
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = self._http.request(method, path, **kwargs)
            except httpx.HTTPError as exc:  # network-level failure
                status, last_error = None, str(exc)
            else:
                status = resp.status_code
                if status < 400:
                    self.on_event({"kind": "ok", "endpoint": path, "attempt": attempt, "status": status})
                    return resp.json()
                last_error = resp.json().get("detail", resp.text) if resp.content else str(status)
                if status not in RETRYABLE:
                    self.on_event({"kind": "error", "endpoint": path, "attempt": attempt, "status": status,
                                   "detail": last_error})
                    raise InsurerError(f"{method} {path} -> {status}: {last_error}")
            self.on_event({"kind": "retry", "endpoint": path, "attempt": attempt, "status": status,
                           "detail": last_error})
            time.sleep(self.backoff * (2 ** (attempt - 1)))
        raise InsurerError(f"{method} {path} failed after {self.max_retries} attempts: {last_error}")

    def policy(self, insurer: str) -> PlanPolicy:
        return PlanPolicy.model_validate(self._request("GET", f"/{insurer}/policy"))

    def eligibility(self, insurer: str, member: str) -> list[Enrollment]:
        return [Enrollment.model_validate(e) for e in self._request("GET", f"/{insurer}/eligibility/{member}")]

    def accumulators(self, insurer: str, member: str) -> MemberAccumulator:
        return MemberAccumulator.model_validate(self._request("GET", f"/{insurer}/accumulators/{member}"))

    def floater_used(self, insurer: str) -> Decimal:
        return Decimal(self._request("GET", f"/{insurer}/floater")["floater_used"])

    def submit_preauth(self, insurer: str, payload: dict[str, Any]) -> str:
        return self._request("POST", f"/{insurer}/preauth", json=payload)["reference"]
