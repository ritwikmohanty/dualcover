"""Structured agent trace: every node start/end, tool call, decision, retry, fallback and loop."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any, Literal

from pydantic import BaseModel, Field

EventKind = Literal["start", "tool", "decision", "retry", "fallback", "loop", "warning", "end"]


class TraceEvent(BaseModel):
    node: str
    kind: EventKind
    message: str
    ms: float = 0.0
    data: dict[str, Any] = Field(default_factory=dict)


class Tracer:
    """Collects events for one node execution and mirrors them to a live callback (CLI / UI)."""

    def __init__(self, node: str, on_event: Callable[[TraceEvent], None] | None = None) -> None:
        self.node = node
        self.on_event = on_event
        self.events: list[TraceEvent] = []
        self._t0 = time.perf_counter()

    def log(self, kind: EventKind, message: str, /, **data: Any) -> TraceEvent:
        ev = TraceEvent(node=self.node, kind=kind, message=message,
                        ms=round((time.perf_counter() - self._t0) * 1000, 1), data=data)
        self.events.append(ev)
        if self.on_event:
            self.on_event(ev)
        return ev

    def insurer_hook(self, event: dict[str, Any]) -> None:
        """Adapter for InsurerClient.on_event."""
        if event["kind"] == "retry":
            self.log("retry", f"{event['endpoint']} → {event.get('status')} ({event.get('detail')}); retrying "
                     f"(attempt {event['attempt']})", **event)
        elif event["kind"] == "error":
            self.log("warning", f"{event['endpoint']} → {event.get('status')}: {event.get('detail')}", **event)
        else:
            self.log("tool", f"API {event['endpoint']} ✓", **event)

    def done(self, summary: str = "done") -> list[TraceEvent]:
        self.log("end", summary)
        return self.events
