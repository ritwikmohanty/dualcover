"""Goal-completion check and the human-review terminal node."""

from __future__ import annotations

from langgraph.runtime import Runtime

from duco.agent.state import DucoState, RunContext
from duco.agent.trace import Tracer


def goal_status(state: DucoState) -> dict[str, bool]:
    kinds = {c.claim_id: c.kind for c in state.claims}
    ordered = {kinds.get(o.claim_id) for o in state.orders}
    checks = {
        "primacy_surgery": "surgery" in ordered,
        "primacy_pt": "outpatient_pt" in ordered,
        "oop_estimate": state.reconciled and bool(state.results),
        "preauth_letters": bool(state.outputs.get("letters")) and not any(
            getattr(f, "severity", "") in {"high", "medium"} for f in state.findings),
    }
    goals = state.intent.goals if state.intent else list(checks)
    return {g: checks[g] for g in goals}


def check_goals(state: DucoState, runtime: Runtime[RunContext]) -> dict:
    t = Tracer("goal_check", runtime.context.on_event)
    met = goal_status(state)
    for goal, ok in met.items():
        t.log("decision" if ok else "warning", f"Goal {goal}: {'met' if ok else 'NOT met'}")
    status = "done" if all(met.values()) else "incomplete"
    return {"goals_met": met, "status": status, "trace": t.done(status)}


def human_review(state: DucoState, runtime: Runtime[RunContext]) -> dict:
    t = Tracer("human_review", runtime.context.on_event)
    for reason in state.review_reasons:
        t.log("warning", reason)
    t.log("decision", "Stopped safely: a person must confirm the flagged items before any claim is filed")
    return {"status": "needs_human_review", "trace": t.done("halted")}
