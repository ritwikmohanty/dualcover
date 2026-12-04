"""Domain models shared by every DuCO-Agent component.

All monetary values are ``Decimal`` rupees. Models are pydantic v2 so they validate on construction
and serialise cleanly into the agent trace, the JSON breakdown and the mock insurer APIs.
"""

from __future__ import annotations

from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Patient = Literal["priya", "aarav"]
PlanId = Literal["A", "B"]
DocKind = Literal["pt_invoice", "mri_report", "surgeon_estimate"]

RUPEE = Decimal("1")


def rupees(value: Decimal | int | float | str) -> Decimal:
    """Quantize to whole rupees, half-up (the rounding rule used at every adjudication step)."""
    return Decimal(str(value)).quantize(RUPEE, rounding=ROUND_HALF_UP)


def inr(value: Decimal | int) -> str:
    """Format a rupee amount with Indian digit grouping, e.g. 450000 -> '₹4,50,000'."""
    amount = int(rupees(value))
    sign = "-" if amount < 0 else ""
    s = str(abs(amount))
    if len(s) > 3:
        head, tail = s[:-3], s[-3:]
        groups = []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        if head:
            groups.insert(0, head)
        s = ",".join(groups) + "," + tail
    return f"{sign}₹{s}"


# --------------------------------------------------------------------------------------------
# Clinical documents & claims
# --------------------------------------------------------------------------------------------


class LineItem(BaseModel):
    description: str
    cpt: str | None = None
    units: int = 1
    amount: Decimal
    icd10: list[str] = Field(default_factory=list)


class ClinicalDocument(BaseModel):
    kind: DocKind
    patient: Patient
    line_items: list[LineItem] = Field(default_factory=list)
    findings: list[str] = Field(default_factory=list)
    diagnoses: list[str] = Field(default_factory=list)  # ICD-10 codes inferred for the document
    laterality: Literal["right", "left"] | None = None
    service_dates: list[date] = Field(default_factory=list)
    total: Decimal = Decimal(0)
    provider: str | None = None
    raw_text: str = ""
    source: Literal["gemini", "ocr", "pdf"] = "ocr"
    confidence: float = 1.0
    notes: list[str] = Field(default_factory=list)


class Claim(BaseModel):
    claim_id: str
    patient: Patient
    kind: Literal["outpatient_pt", "surgery"]
    service_date: date
    line_items: list[LineItem]
    total: Decimal
    icd10: list[str]
    sessions: int = 0
    provider: str | None = None
    status: Literal["incurred", "planned"] = "incurred"


# --------------------------------------------------------------------------------------------
# Insurance
# --------------------------------------------------------------------------------------------


class PlanPolicy(BaseModel):
    plan_id: PlanId
    insurer: str
    insurer_name: str
    policy_number: str
    sum_insured: Decimal
    deductible: Decimal
    plan_share: Decimal
    oop_max: Decimal
    pt_sublimit: Decimal
    preauth_cpts: set[str]
    pt_preauth_session_threshold: int | None = None
    cob_deductible_credit: bool = True


class Enrollment(BaseModel):
    plan_id: PlanId
    insurer: str
    member: Patient
    relationship: Literal["employee", "dependent"]
    member_id: str
    subscriber: Patient


class MemberAccumulator(BaseModel):
    deductible_met: Decimal = Decimal(0)
    oop_met: Decimal = Decimal(0)
    pt_allowed_used: Decimal = Decimal(0)  # outpatient physiotherapy sub-limit consumed this policy year


class Ledger(BaseModel):
    """Running year-to-date accumulators per (plan, member) plus floater usage per plan."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    members: dict[str, MemberAccumulator] = Field(default_factory=dict)
    floater_used: dict[str, Decimal] = Field(default_factory=dict)

    @staticmethod
    def key(plan_id: str, member: str) -> str:
        return f"{plan_id}:{member}"

    def get(self, plan_id: str, member: str) -> MemberAccumulator:
        return self.members.setdefault(self.key(plan_id, member), MemberAccumulator())

    def floater(self, plan_id: str) -> Decimal:
        return self.floater_used.setdefault(plan_id, Decimal(0))

    def copy_deep(self) -> Ledger:
        return Ledger.model_validate(self.model_dump())


# --------------------------------------------------------------------------------------------
# Coordination of benefits results
# --------------------------------------------------------------------------------------------


class CobOrder(BaseModel):
    claim_id: str
    patient: Patient
    primary: PlanId
    secondary: PlanId | None
    rule: str
    citation: str


class PlanPayment(BaseModel):
    plan_id: PlanId
    role: Literal["primary", "secondary"]
    allowed: Decimal
    deductible_applied: Decimal
    coinsurance: Decimal
    cost_share: Decimal
    normal_benefit: Decimal
    paid: Decimal
    deductible_credit: Decimal = Decimal(0)
    steps: list[str] = Field(default_factory=list)


class ClaimResult(BaseModel):
    claim_id: str
    patient: Patient
    kind: str
    billed: Decimal
    primary: PlanPayment
    secondary: PlanPayment | None
    patient_pays: Decimal
    citation: str

    @property
    def insurers_pay(self) -> Decimal:
        return self.primary.paid + (self.secondary.paid if self.secondary else Decimal(0))


class QueryIntent(BaseModel):
    """What the user asked for, decomposed into goals the agent must satisfy before finishing."""

    goals: list[Literal["primacy_surgery", "primacy_pt", "oop_estimate", "preauth_letters"]] = Field(default_factory=list)
    insurers: list[str] = Field(default_factory=list)
    patients: list[Patient] = Field(default_factory=list)
    concerns: list[str] = Field(default_factory=list)
    source: Literal["gemini", "rules"] = "rules"
