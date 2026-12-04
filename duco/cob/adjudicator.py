"""Deterministic claim adjudication with Coordination of Benefits.

Every amount is a ``Decimal`` rounded to whole rupees (half-up) after each step. See docs/COB_RULES.md.

Per-plan "normal benefit" (what the plan would pay if it were the only plan):
  1. allowed     = min(billed, PT sub-limit remaining)  (annual sub-limit, outpatient PT only)
  2. deductible  = min(deductible − max(met on this plan, credit from other plan), allowed)
  3. coinsurance = (allowed - deductible) x (1 - plan share)
  4. cost share  = min(deductible + coinsurance, out-of-pocket max remaining)
  5. benefit     = min(allowed - cost share, floater sum insured remaining)

Primary pays its normal benefit. Secondary pays min(its normal benefit, patient balance after primary),
crediting toward its deductible what the member has already met under the primary plan this year.
"""

from __future__ import annotations

from decimal import Decimal

from duco.cob.primacy import determine_order
from duco.models import (
    Claim,
    ClaimResult,
    CobOrder,
    Enrollment,
    Ledger,
    MemberAccumulator,
    PlanPayment,
    PlanPolicy,
    inr,
    rupees,
)

ZERO = Decimal(0)


def normal_benefit(
    claim: Claim,
    policy: PlanPolicy,
    acc: MemberAccumulator,
    floater_used: Decimal,
    deductible_credit: Decimal = ZERO,
    role: str = "primary",
) -> PlanPayment:
    steps: list[str] = []
    billed = rupees(claim.total)

    allowed = billed
    if claim.kind == "outpatient_pt":
        sublimit_left = max(ZERO, rupees(policy.pt_sublimit - acc.pt_allowed_used))
        if billed > sublimit_left:
            allowed = sublimit_left
            steps.append(f"Allowed amount capped at the outpatient physiotherapy sub-limit remaining {inr(allowed)} "
                         f"(annual {inr(policy.pt_sublimit)}, billed {inr(billed)}).")
        else:
            steps.append(f"Allowed amount {inr(allowed)}.")
    else:
        steps.append(f"Allowed amount {inr(allowed)}.")

    # Deductible credit from the other plan and this plan's own met amount can include the same rupees
    # (a member's earlier payment is posted to both plans), so count whichever is larger, never their sum.
    credit = rupees(deductible_credit) if policy.cob_deductible_credit else ZERO
    satisfied = max(acc.deductible_met, credit)
    ded_remaining = max(ZERO, rupees(policy.deductible - satisfied))
    ded = min(ded_remaining, allowed)
    steps.append(
        f"Deductible {inr(policy.deductible)}: {inr(acc.deductible_met)} already met on this plan"
        + (f", {inr(credit)} met under the other plan credited" if credit else "")
        + f" → {inr(ded)} applied."
    )

    coins = rupees((allowed - ded) * (Decimal(1) - policy.plan_share))
    pct = int((Decimal(1) - policy.plan_share) * 100)
    steps.append(f"Coinsurance {pct}% of {inr(allowed - ded)} = {inr(coins)}.")

    oop_remaining = max(ZERO, rupees(policy.oop_max - acc.oop_met))
    cost_share = min(ded + coins, oop_remaining)
    if cost_share < ded + coins:
        steps.append(f"Member cost share {inr(ded + coins)} capped by out-of-pocket maximum remaining "
                     f"{inr(oop_remaining)} → {inr(cost_share)}.")

    si_remaining = max(ZERO, rupees(policy.sum_insured - floater_used))
    benefit = max(ZERO, min(allowed - cost_share, si_remaining))
    if benefit < allowed - cost_share:
        steps.append(f"Plan benefit {inr(allowed - cost_share)} capped by floater sum insured remaining "
                     f"{inr(si_remaining)} → {inr(benefit)}.")
    steps.append(f"Normal benefit (as if only plan) = {inr(benefit)}.")

    return PlanPayment(plan_id=policy.plan_id, role=role, allowed=allowed, deductible_applied=ded, coinsurance=coins,
                       cost_share=cost_share, normal_benefit=benefit, paid=benefit, deductible_credit=credit, steps=steps)


def _post(ledger: Ledger, plan_id: str, member: str, pay: PlanPayment, kind: str) -> None:
    acc = ledger.get(plan_id, member)
    acc.deductible_met = rupees(acc.deductible_met + pay.deductible_applied)
    acc.oop_met = rupees(acc.oop_met + pay.cost_share)
    if kind == "outpatient_pt":
        acc.pt_allowed_used = rupees(acc.pt_allowed_used + pay.allowed)
    ledger.floater_used[plan_id] = rupees(ledger.floater(plan_id) + pay.paid)


def adjudicate_claim(claim: Claim, order: CobOrder, policies: dict[str, PlanPolicy], ledger: Ledger) -> ClaimResult:
    """Adjudicate one claim across primary and secondary plans, posting accumulators to ``ledger``."""
    billed = rupees(claim.total)
    p_pol = policies[order.primary]
    primary = normal_benefit(claim, p_pol, ledger.get(order.primary, claim.patient), ledger.floater(order.primary))
    primary.paid = min(primary.normal_benefit, billed)
    primary.steps.append(f"Primary Plan {order.primary} pays {inr(primary.paid)}.")
    _post(ledger, order.primary, claim.patient, primary, claim.kind)

    balance = billed - primary.paid
    secondary = None
    if order.secondary:
        s_pol = policies[order.secondary]
        credit = ledger.get(order.primary, claim.patient).deductible_met
        secondary = normal_benefit(claim, s_pol, ledger.get(order.secondary, claim.patient),
                                   ledger.floater(order.secondary), deductible_credit=credit, role="secondary")
        secondary.paid = min(secondary.normal_benefit, balance)
        secondary.steps.append(
            f"Secondary pays the lesser of its normal benefit {inr(secondary.normal_benefit)} and the balance "
            f"left after primary {inr(balance)} → {inr(secondary.paid)}."
        )
        _post(ledger, order.secondary, claim.patient, secondary, claim.kind)
        balance -= secondary.paid

    return ClaimResult(claim_id=claim.claim_id, patient=claim.patient, kind=claim.kind, billed=billed, primary=primary,
                       secondary=secondary, patient_pays=balance, citation=order.citation)


def adjudicate_all(
    claims: list[Claim], enrollments: list[Enrollment], policies: dict[str, PlanPolicy], ledger: Ledger
) -> list[ClaimResult]:
    """Adjudicate claims in service-date order so accumulators roll forward correctly."""
    ordered = sorted(claims, key=lambda c: (c.service_date, c.claim_id))
    return [adjudicate_claim(c, determine_order(c, enrollments), policies, ledger) for c in ordered]


def no_coordination_baseline(
    claims: list[Claim], enrollments: list[Enrollment], policies: dict[str, PlanPolicy], ledger: Ledger
) -> Decimal:
    """Family out-of-pocket if only the primary plan were billed (no COB). Does not mutate ``ledger``."""
    scratch = ledger.copy_deep()
    total = ZERO
    for c in sorted(claims, key=lambda c: (c.service_date, c.claim_id)):
        order = determine_order(c, enrollments).model_copy(update={"secondary": None})
        total += adjudicate_claim(c, order, policies, scratch).patient_pays
    return total
