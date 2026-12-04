"""Coverage discovery through the insurer APIs (eligibility, policy terms, year-to-date accumulators)."""

from __future__ import annotations

from langgraph.runtime import Runtime

from duco.agent.state import DucoState, RunContext
from duco.agent.trace import Tracer
from duco.insurers.client import InsurerError
from duco.models import Ledger

INSURERS = ("insurer1", "insurer2")


def fetch_coverage(state: DucoState, runtime: Runtime[RunContext]) -> dict:
    t = Tracer("coverage", runtime.context.on_event)
    client = runtime.context.insurer
    previous_hook = client.on_event
    client.on_event = t.insurer_hook
    t.log("start", "Querying Insurer1 and Insurer2 APIs")
    try:
        policies, enrollments, ledger = {}, [], Ledger()
        patients = sorted({c.patient for c in state.claims})
        for ins in INSURERS:
            pol = client.policy(ins)
            policies[pol.plan_id] = pol
            ledger.floater_used[pol.plan_id] = client.floater_used(ins)
            for member in patients:
                found = client.eligibility(ins, member)
                enrollments += found
                if found:
                    acc = client.accumulators(ins, member)
                    ledger.members[Ledger.key(pol.plan_id, member)] = acc
    except InsurerError as exc:
        t.log("decision", f"Insurer API unavailable after retries: {exc}")
        return {"status": "needs_human_review", "review_reasons": [str(exc)], "trace": t.done("escalate")}
    finally:
        client.on_event = previous_hook
    for e in enrollments:
        t.log("decision", f"{e.member.title()} on Plan {e.plan_id} ({e.insurer}) as {e.relationship}")
    return {"policies": policies, "enrollments": enrollments, "ledger_start": ledger, "trace": t.done()}


def route_after_coverage(state: DucoState) -> str:
    return "human_review" if state.status == "needs_human_review" else "cob"
