"""Pre-authorization / claim packets and audit findings."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, Field

Purpose = Literal["preauth_surgery", "retro_auth_pt", "secondary_claim_pt"]
Severity = Literal["high", "medium", "low"]

PURPOSE_TITLE = {
    "preauth_surgery": "Request for Pre-Authorization — Planned Knee Surgery",
    "retro_auth_pt": "Request for Retrospective Authorization — Physiotherapy Beyond Session Limit",
    "secondary_claim_pt": "Secondary Claim Submission — Physiotherapy (Coordination of Benefits)",
}


class PreauthPacket(BaseModel):
    packet_id: str
    insurer: str
    insurer_name: str
    plan_id: str
    policy_number: str
    member_id: str
    role: Literal["primary", "secondary"]
    purpose: Purpose
    claim_id: str
    patient: str
    provider: str | None = None
    service_date: date
    amount: Decimal
    cpts: list[str]
    icd10: list[str]
    sessions: int = 0
    laterality: str | None = None
    clinical_summary: str = ""
    attachments: list[str] = Field(default_factory=list)
    cob_disclosure: bool = False
    other_coverage: str | None = None
    primary_eob_ref: str | None = None
    expected_benefit: Decimal | None = None
    submitted_ref: str | None = None
    hold_reason: str | None = None  # set when the packet must wait for an external event before submission
    revisions: list[str] = Field(default_factory=list)


class Finding(BaseModel):
    packet_id: str
    code: str
    severity: Severity
    message: str
    fix: str


SEVERITY_POINTS = {"high": 30, "medium": 15, "low": 5}


def risk_score(findings: list[Finding]) -> int:
    return min(100, sum(SEVERITY_POINTS[f.severity] for f in findings))
