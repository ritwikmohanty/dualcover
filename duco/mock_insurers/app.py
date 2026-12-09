"""FastAPI mock of the two insurers' provider APIs.

Run standalone with ``make api`` (uvicorn) or in-process via ``create_app()`` + httpx/TestClient.
Fault injection: Insurer2's eligibility endpoint answers 503 on its first call per app instance so
the agent's retry/backoff path is exercised on every demo run.
"""

from __future__ import annotations

import copy
import itertools
from typing import Any

from fastapi import FastAPI, HTTPException

from duco.mock_insurers import data
from duco.models import Enrollment, MemberAccumulator, PlanPolicy


def create_app(fail_first_eligibility: bool = True) -> FastAPI:
    api = FastAPI(title="DualCover Mock Insurers", version="1.0.0")
    state: dict[str, Any] = {
        "eligibility_calls": {"insurer2": 0},
        "preauth_counters": {k: itertools.count(1) for k in data.POLICIES},
        "preauths": [],
    }

    def _insurer(insurer: str) -> dict:
        if insurer not in data.POLICIES:
            raise HTTPException(404, f"Unknown insurer '{insurer}'")
        return data.POLICIES[insurer]

    @api.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @api.get("/{insurer}/policy", response_model=PlanPolicy)
    def policy(insurer: str) -> PlanPolicy:
        return PlanPolicy(**copy.deepcopy(_insurer(insurer)))

    @api.get("/{insurer}/eligibility/{member}", response_model=list[Enrollment])
    def eligibility(insurer: str, member: str) -> list[Enrollment]:
        pol = _insurer(insurer)
        if fail_first_eligibility and insurer == "insurer2":
            state["eligibility_calls"]["insurer2"] += 1
            if state["eligibility_calls"]["insurer2"] == 1:
                raise HTTPException(503, "Eligibility service temporarily unavailable")
        rec = data.ENROLLMENTS[insurer].get(member)
        if rec is None:
            return []
        return [Enrollment(plan_id=pol["plan_id"], insurer=insurer, member=member, **rec)]

    @api.get("/{insurer}/accumulators/{member}", response_model=MemberAccumulator)
    def accumulators(insurer: str, member: str) -> MemberAccumulator:
        _insurer(insurer)
        rec = data.ACCUMULATORS[insurer].get(member)
        if rec is None:
            raise HTTPException(404, f"Member '{member}' not enrolled with {insurer}")
        return MemberAccumulator(**rec)

    @api.get("/{insurer}/floater")
    def floater(insurer: str) -> dict:
        _insurer(insurer)
        return {"floater_used": str(data.FLOATER_USED[insurer])}

    @api.post("/{insurer}/preauth")
    def preauth(insurer: str, payload: dict) -> dict:
        _insurer(insurer)
        ref = f"PA-{insurer.upper()}-{next(state['preauth_counters'][insurer]):04d}"
        state["preauths"].append({"insurer": insurer, "reference": ref, "payload": payload})
        return {"reference": ref, "status": "received", "sla_hours": 24}

    return api


app = create_app()
