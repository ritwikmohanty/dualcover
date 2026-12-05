"""Reconciliation critic: cross-checks the reported payments against the source documents and the accumulator
ledger before anything ships. Adjudication is deterministic, so a failure here is escalated, never retried."""

from __future__ import annotations

from collections import defaultdict
from decimal import Decimal

from langgraph.runtime import Runtime

from duco.agent.state import DucoState, RunContext
from duco.agent.trace import Tracer


def audit_results(state: DucoState) -> list[str]:
    issues: list[str] = []
    by_claim = {c.claim_id: c for c in state.claims}
    paid_by_plan: dict[str, Decimal] = defaultdict(Decimal)
    ded_by_key: dict[str, Decimal] = defaultdict(Decimal)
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
        for pay in filter(None, [r.primary, r.secondary]):
            paid_by_plan[pay.plan_id] += pay.paid
            ded_by_key[f"{pay.plan_id}:{r.patient}"] += pay.deductible_applied
    if {r.claim_id for r in state.results} != set(by_claim):
        issues.append("not every claim was adjudicated exactly once")

    start, end = state.ledger_start, state.ledger_end
    if start is not None and end is not None:
        for plan_id, pol in state.policies.items():
            if end.floater(plan_id) - start.floater(plan_id) != paid_by_plan[plan_id]:
                issues.append(f"Plan {plan_id}: floater movement does not match the payments reported")
            if end.floater(plan_id) > pol.sum_insured:
                issues.append(f"Plan {plan_id}: floater sum insured exceeded")
        for key, applied in ded_by_key.items():
            plan_id, member = key.split(":")
            moved = end.get(plan_id, member).deductible_met - start.get(plan_id, member).deductible_met
            if moved != applied:
                issues.append(f"{key}: deductible ledger moved {moved} but {applied} was applied")
            if end.get(plan_id, member).deductible_met > state.policies[plan_id].deductible:
                issues.append(f"{key}: deductible met exceeds the plan deductible")
    return issues


def reconcile(state: DucoState, runtime: Runtime[RunContext]) -> dict:
    t = Tracer("reconciler", runtime.context.on_event)
    t.log("start", "Critic: conservation, caps, non-negativity, ledger vs payments, document totals")
    issues = audit_results(state)
    if not issues:
        return {"reconciled": True, "reconcile_issues": [], "reconcile_attempts": state.reconcile_attempts + 1,
                "trace": t.done("every rupee reconciles ✓")}
    for i in issues:
        t.log("warning", i)
    t.log("decision", "Figures do not reconcile, so escalating rather than reporting numbers that may be wrong")
    return {"reconciled": False, "reconcile_issues": issues, "reconcile_attempts": state.reconcile_attempts + 1,
            "status": "needs_human_review", "review_reasons": issues, "trace": t.done("escalate")}


def route_after_reconcile(state: DucoState) -> str:
    return "preflight" if state.reconciled else "human_review"
