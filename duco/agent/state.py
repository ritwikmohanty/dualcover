"""LangGraph state for DuCO-Agent and the per-run context (tools that are not state)."""

from __future__ import annotations

import operator
from collections.abc import Callable
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field

from duco.agent.trace import TraceEvent
from duco.insurers.client import InsurerClient
from duco.models import Claim, ClaimResult, ClinicalDocument, CobOrder, Enrollment, Ledger, PlanPolicy, QueryIntent

DOC_FILES: dict[str, str] = {
    "pt_invoice": "priya_pt_invoice.png",
    "mri_report": "aarav_mri_report.pdf",
    "surgeon_estimate": "surgeon_estimate.jpg",
}
QUERY_FILE = "user_query.txt"
CORRECTIONS_FILE = "corrections.json"  # values a person supplied after the agent stopped for human review

MAX_EXTRACTION_ATTEMPTS = 2
MAX_PREFLIGHT_ROUNDS = 3


class DucoState(BaseModel):
    inputs_dir: str
    out_dir: str
    mode: str = "offline"

    query_text: str = ""
    intent: QueryIntent | None = None
    plan: list[str] = Field(default_factory=list)

    documents: dict[str, ClinicalDocument] = Field(default_factory=dict)
    extraction_variant: dict[str, str] = Field(default_factory=dict)
    extraction_attempts: int = 0
    validation_issues: list[str] = Field(default_factory=list)

    claims: list[Claim] = Field(default_factory=list)
    enrollments: list[Enrollment] = Field(default_factory=list)
    policies: dict[str, PlanPolicy] = Field(default_factory=dict)
    ledger_start: Ledger | None = None
    ledger_end: Ledger | None = None
    orders: list[CobOrder] = Field(default_factory=list)
    results: list[ClaimResult] = Field(default_factory=list)
    baseline: Decimal = Decimal(0)
    reconcile_attempts: int = 0
    reconcile_issues: list[str] = Field(default_factory=list)
    reconciled: bool = False

    packets: list[Any] = Field(default_factory=list)
    findings: list[Any] = Field(default_factory=list)
    initial_findings: list[Any] = Field(default_factory=list)
    risk_history: list[int] = Field(default_factory=list)
    preflight_rounds: int = 0
    preauth_refs: dict[str, str] = Field(default_factory=dict)

    outputs: dict[str, Any] = Field(default_factory=dict)
    goals_met: dict[str, bool] = Field(default_factory=dict)
    status: Literal["running", "done", "incomplete", "needs_human_review"] = "running"
    review_reasons: list[str] = Field(default_factory=list)

    trace: Annotated[list[TraceEvent], operator.add] = Field(default_factory=list)

    @property
    def family_oop(self) -> Decimal:
        return sum((r.patient_pays for r in self.results), Decimal(0))


@dataclass
class RunContext:
    insurer: InsurerClient
    llm: Any = None  # GeminiClient | None
    on_event: Callable[[TraceEvent], None] | None = None
    extras: dict[str, Any] = field(default_factory=dict)

    @property
    def out_dir(self) -> Path:
        return Path(self.extras.get("out_dir", "outputs"))
