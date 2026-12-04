"""Reconciliation critic: independently re-derives the totals and checks every invariant before anything ships."""

from __future__ import annotations

from decimal import Decimal

from langgraph.runtime import Runtime

from duco.agent.state import MAX_RECONCILE_ATTEMPTS, DucoState, RunContext
from duco.agent.trace import Tracer
from duco.cob import adjudicate_all


def audit_results(state: DucoState) -> list[str]:
    issues: list[str] = []
    by_claim = {c.claim_id: c for c in state.claims}
    for r in state.results:
        s_paid = r.secondary.paid if r.secondary else Decimal(0)
        if r.primary.paid + s_paid + r.patient_pays != r.billed:
            issues.append(f"{r.claim_id}: payments do not sum to billed amount")
        if min(r.primary.paid, s_paid, r.patient_pays) < 0:
            issues.append(f"{r.claim_id}: negative amount")
        if r.secondary and r.secondary.paid > r.secondary.normal_benefit:
            issues.append(f"{r.claim_id}: secondary paid above its normal benefit")
        if r.billed != by_claim[r.claim_id].total:
            issues.append(f"{r.claim_id}: billed {r.billed} ≠ document total {by_claim[r.claim_id].total}")
    for plan_id, pol in state.policies.items():
        if state.ledger_end and state.ledger_end.floater(plan_id) > pol.sum_insured:
            issues.append(f"Plan {plan_id}: floater sum insured exceeded")
    # Independent second computation from the same starting ledger must agree exactly.
    replay = adjudicate_all(state.claims, state.enrollments, state.policies, state.ledger_start.copy_deep())
    if [(r.claim_id, r.primary.paid, r.secondary and r.secondary.paid, r.patient_pays) for r in replay] != \
       [(r.claim_id, r.primary.paid, r.secondary and r.secondary.paid, r.patient_pays) for r in state.results]:
        issues.append("independent replay disagrees with reported adjudication")
    return issues


def reconcile(state: DucoState, runtime: Runtime[RunContext]) -> dict:
    t = Tracer("reconciler", runtime.context.on_event)
    t.log("start", "Critic: conservation, caps, non-negativity, independent replay")
    issues = audit_results(state)
    attempts = state.reconcile_attempts + 1
    if not issues:
        return {"reconciled": True, "reconcile_issues": [], "reconcile_attempts": attempts,
                "trace": t.done("every rupee reconciles ✓")}
    for i in issues:
        t.log("warning", i)
    if attempts < MAX_RECONCILE_ATTEMPTS:
        t.log("loop", "Recomputing adjudication")
        return {"reconciled": False, "reconcile_issues": issues, "reconcile_attempts": attempts,
                "trace": t.done("recompute")}
    return {"reconciled": False, "reconcile_issues": issues, "reconcile_attempts": attempts,
            "status": "needs_human_review", "review_reasons": issues, "trace": t.done("escalate")}


def route_after_reconcile(state: DucoState) -> str:
    if state.reconciled:
        return "preflight"
    return "human_review" if state.status == "needs_human_review" else "cob"
