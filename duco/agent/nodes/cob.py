"""Coordination of benefits: order determination + deterministic adjudication."""

from __future__ import annotations

from langgraph.runtime import Runtime

from duco.agent.state import DucoState, RunContext
from duco.agent.trace import Tracer
from duco.cob import adjudicate_claim, determine_order, no_coordination_baseline
from duco.models import inr


def coordinate_benefits(state: DucoState, runtime: Runtime[RunContext]) -> dict:
    t = Tracer("cob_engine", runtime.context.on_event)
    t.log("start", "Determining order of benefits and adjudicating in service-date order")
    ledger = state.ledger_start.copy_deep()
    orders, results = [], []
    for claim in sorted(state.claims, key=lambda c: (c.service_date, c.claim_id)):
        order = determine_order(claim, state.enrollments)
        orders.append(order)
        t.log("decision", f"{claim.claim_id}: Plan {order.primary} primary, Plan {order.secondary} secondary — "
              f"{order.rule}", rule=order.rule)
        r = adjudicate_claim(claim, order, state.policies, ledger)
        t.log("tool", f"calculator: {claim.claim_id} Plan {r.primary.plan_id} {inr(r.primary.paid)}"
              + (f" + Plan {r.secondary.plan_id} {inr(r.secondary.paid)}" if r.secondary else "")
              + f" + patient {inr(r.patient_pays)} = {inr(r.billed)}")
        results.append(r)
    baseline = no_coordination_baseline(state.claims, state.enrollments, state.policies, state.ledger_start)
    t.log("decision", f"Family pays {inr(sum(r.patient_pays for r in results))} vs {inr(baseline)} without COB")
    return {"orders": orders, "results": results, "baseline": baseline, "ledger_end": ledger, "trace": t.done()}
