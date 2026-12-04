"""Canonical scenario objects (design spec §8–9) shared by COB, pre-flight and output tests."""

from datetime import date
from decimal import Decimal

from duco.mock_insurers import data
from duco.models import Claim, Enrollment, Ledger, LineItem, PlanPolicy


def policies() -> dict[str, PlanPolicy]:
    return {p["plan_id"]: PlanPolicy(**p) for p in data.POLICIES.values()}


def enrollments() -> list[Enrollment]:
    out = []
    for insurer, members in data.ENROLLMENTS.items():
        plan = data.POLICIES[insurer]["plan_id"]
        for member, rec in members.items():
            out.append(Enrollment(plan_id=plan, insurer=insurer, member=member, **rec))
    return out


def ledger() -> Ledger:
    led = Ledger()
    for insurer, members in data.ACCUMULATORS.items():
        plan = data.POLICIES[insurer]["plan_id"]
        for member, rec in members.items():
            acc = led.get(plan, member)
            acc.deductible_met, acc.oop_met = rec["deductible_met"], rec["oop_met"]
        led.floater_used[plan] = data.FLOATER_USED[insurer]
    return led


def pt_claim() -> Claim:
    return Claim(
        claim_id="CLM-PT-PRIYA", patient="priya", kind="outpatient_pt", service_date=date(2026, 11, 20),
        line_items=[
            LineItem(description="Physical Therapy Evaluation", cpt="97161", units=1, amount=Decimal(3000),
                     icd10=["M54.50"]),
            LineItem(description="Therapeutic Exercise", cpt="97110", units=12, amount=Decimal(27000),
                     icd10=["M54.50"]),
        ],
        total=Decimal(30000), icd10=["M54.50", "G89.29"], sessions=12,
        provider="ActiveCore Physiotherapy & Rehab Clinic",
    )


def surgery_claim() -> Claim:
    return Claim(
        claim_id="CLM-SX-AARAV", patient="aarav", kind="surgery", service_date=date(2026, 12, 18),
        line_items=[
            LineItem(description="Arthroscopically aided ACL reconstruction", cpt="29888", amount=Decimal(350000),
                     icd10=["S83.511A"]),
            LineItem(description="Arthroscopy, knee, surgical; with meniscectomy", cpt="29881",
                     amount=Decimal(100000), icd10=["S83.241A"]),
        ],
        total=Decimal(450000), icd10=["S83.511A", "S83.241A"], provider="Kulkarni Sports Injury & Arthroscopy Centre",
        status="planned",
    )
