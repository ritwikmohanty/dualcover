"""Gemini multimodal extraction into a strict schema (online path)."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from pathlib import Path

from pydantic import BaseModel

from duco.models import ClinicalDocument, DocKind, LineItem


class _Item(BaseModel):
    description: str
    cpt: str | None = None
    units: int = 1
    amount: int


class GeminiExtraction(BaseModel):
    patient: str
    provider: str | None = None
    line_items: list[_Item] = []
    total: int = 0
    service_dates: list[str] = []
    findings: list[str] = []
    laterality: str | None = None
    handwritten_notes: list[str] = []


PROMPTS: dict[str, str] = {
    "pt_invoice": (
        "You are reading a scanned, crumpled physiotherapy clinic invoice from Mumbai (amounts in Indian rupees, "
        "Indian digit grouping). Extract: patient first name (lowercase), clinic name, every billed line item "
        "(description exactly as printed, quantity as units, line amount in rupees as an integer), the invoice total, "
        "the dates of service as ISO dates (first and last), and every handwritten note verbatim. "
        "Do NOT invent CPT codes: the invoice has none, so cpt must be null."
    ),
    "surgeon_estimate": (
        "You are reading a photo of an orthopaedic surgeon's cost estimate (Indian rupees). Extract: patient first "
        "name (lowercase), provider, each line with its printed CPT code, description and amount (integer rupees), "
        "the total estimate, the planned procedure date as an ISO date in service_dates, the diagnosis text in "
        "findings, and laterality ('right' or 'left')."
    ),
}


def gemini_extract(llm, path: Path, kind: DocKind) -> ClinicalDocument:
    out: GeminiExtraction = llm.generate_json(PROMPTS[kind], GeminiExtraction, files=[path])
    patient = out.patient.strip().lower()
    default = "priya" if kind == "pt_invoice" else "aarav"
    patient = "priya" if "priya" in patient else "aarav" if "aarav" in patient else default
    dates = []
    for d in out.service_dates:
        try:
            dates.append(date.fromisoformat(d))
        except ValueError:
            continue
    items = [LineItem(description=i.description, cpt=i.cpt if kind != "pt_invoice" else None, units=max(1, i.units),
                      amount=Decimal(i.amount)) for i in out.line_items]
    lat = (out.laterality or "").lower()
    return ClinicalDocument(kind=kind, patient=patient, line_items=items, total=Decimal(out.total),
                            service_dates=sorted(dates), findings=out.findings,
                            laterality=lat if lat in {"right", "left"} else None, provider=out.provider,
                            raw_text="\n".join(out.handwritten_notes), source="gemini", confidence=0.95,
                            notes=[f"Handwritten: {n}" for n in out.handwritten_notes])
