"""Order-of-benefit determination (which plan pays first)."""

from __future__ import annotations

from duco.models import Claim, CobOrder, Enrollment

NAIC_RULE = "Non-dependent/Dependent rule"
NAIC_CITATION = (
    "NAIC Coordination of Benefits Model Regulation (MDL-120), Order of Benefit Determination Rule 1 "
    "(Non-Dependent/Dependent): the plan that covers the person as an employee, member or subscriber is "
    "primary; the plan that covers the person as a dependent is secondary."
)


class CobDeterminationError(ValueError):
    """Raised when enrollments do not allow a deterministic order of benefits."""


def determine_order(claim: Claim, enrollments: list[Enrollment]) -> CobOrder:
    mine = [e for e in enrollments if e.member == claim.patient]
    if not mine:
        raise CobDeterminationError(f"{claim.patient} has no active coverage")
    if len(mine) == 1:
        only = mine[0]
        return CobOrder(claim_id=claim.claim_id, patient=claim.patient, primary=only.plan_id, secondary=None,
                        rule="Single coverage", citation="Only one plan covers this member; no coordination applies.")

    employee = [e for e in mine if e.relationship == "employee"]
    dependent = [e for e in mine if e.relationship == "dependent"]
    if len(employee) != 1 or len(dependent) != 1:
        raise CobDeterminationError(
            f"Cannot order benefits for {claim.patient}: expected one employee and one dependent coverage, "
            f"got {[(e.plan_id, e.relationship) for e in mine]}"
        )
    p, s = employee[0], dependent[0]
    rule = (f"{NAIC_RULE}: {claim.patient.title()} is the employee on Plan {p.plan_id} ({p.insurer}) and a "
            f"dependent on Plan {s.plan_id} ({s.insurer})")
    return CobOrder(claim_id=claim.claim_id, patient=claim.patient, primary=p.plan_id, secondary=s.plan_id,
                    rule=rule, citation=NAIC_CITATION)
