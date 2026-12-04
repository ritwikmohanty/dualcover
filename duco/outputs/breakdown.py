"""Financial breakdown: machine-readable JSON + human-readable Markdown, and plain-language amount words."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

from duco.models import ClaimResult, inr

KIND_LABEL = {"outpatient_pt": "Physiotherapy (Priya)", "surgery": "ACL reconstruction + meniscectomy (Aarav)"}


def lakh_words(amount: Decimal | int) -> str:
    """450000 -> '4 lakh 50 thousand rupees' (how Indian patients say amounts aloud)."""
    n = int(amount)
    if n == 0:
        return "zero rupees"
    parts = []
    lakh, rest = divmod(n, 100000)
    thousand, rest = divmod(rest, 1000)
    if lakh:
        parts.append(f"{lakh} lakh")
    if thousand:
        parts.append(f"{thousand} thousand")
    if rest:
        parts.append(f"{rest}")
    return " ".join(parts) + " rupees"


def breakdown_dict(state) -> dict:
    claims = []
    for r in state.results:
        entry = {
            "claim_id": r.claim_id, "patient": r.patient, "description": KIND_LABEL.get(r.kind, r.kind),
            "billed": int(r.billed), "patient_pays": int(r.patient_pays), "rule": r.citation,
            "payers": [],
        }
        for pay in filter(None, [r.primary, r.secondary]):
            entry["payers"].append({
                "plan": pay.plan_id, "role": pay.role, "allowed": int(pay.allowed),
                "deductible_applied": int(pay.deductible_applied), "deductible_credit": int(pay.deductible_credit),
                "coinsurance": int(pay.coinsurance), "cost_share": int(pay.cost_share),
                "normal_benefit": int(pay.normal_benefit), "paid": int(pay.paid), "steps": pay.steps,
            })
        claims.append(entry)
    order = {o.claim_id: {"primary": o.primary, "secondary": o.secondary, "rule": o.rule} for o in state.orders}
    return {
        "claims": claims, "order_of_benefits": order,
        "family_out_of_pocket": int(state.family_oop), "without_coordination": int(state.baseline),
        "savings": int(state.baseline - state.family_oop),
    }


def _row(r: ClaimResult) -> str:
    s = f"Plan {r.secondary.plan_id} — {inr(r.secondary.paid)}" if r.secondary else "—"
    return (f"| {KIND_LABEL.get(r.kind, r.kind)} | {inr(r.billed)} | Plan {r.primary.plan_id} — {inr(r.primary.paid)} "
            f"| {s} | **{inr(r.patient_pays)}** |")


def render_breakdown(state, out: Path) -> dict[str, Path]:
    out.mkdir(parents=True, exist_ok=True)
    data = breakdown_dict(state)
    json_path = out / "breakdown.json"
    json_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = ["# DuCO-Agent — Financial Breakdown", "",
             "| Claim | Billed | Primary pays | Secondary pays | You pay |", "|---|---:|---:|---:|---:|",
             *[_row(r) for r in state.results], "",
             f"**Family out-of-pocket: {inr(state.family_oop)}** (without coordinating benefits: "
             f"{inr(state.baseline)}; saved {inr(state.baseline - state.family_oop)})", ""]
    for r in state.results:
        lines += [f"## {KIND_LABEL.get(r.kind, r.kind)} — {inr(r.billed)}", "", f"_{r.citation}_", ""]
        for pay in filter(None, [r.primary, r.secondary]):
            lines.append(f"**Plan {pay.plan_id} ({pay.role})**")
            lines += [f"{i}. {s}" for i, s in enumerate(pay.steps, 1)]
            lines.append("")
        lines.append(f"**Patient pays {inr(r.patient_pays)}**  ")
        lines.append(f"Check: {inr(r.primary.paid)} + {inr(r.secondary.paid if r.secondary else 0)} + "
                     f"{inr(r.patient_pays)} = {inr(r.billed)}")
        lines.append("")
    md_path = out / "breakdown.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return {"json": json_path, "markdown": md_path}
