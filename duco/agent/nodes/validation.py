"""Clinical validator (reflection step): is the extracted data internally consistent and clinically coherent?"""

from __future__ import annotations

from decimal import Decimal

from langgraph.runtime import Runtime

from duco.agent.state import MAX_EXTRACTION_ATTEMPTS, DucoState, RunContext
from duco.agent.trace import Tracer
from duco.models import Claim

MIN_CONFIDENCE = 0.8


def check_documents(docs: dict) -> dict[str, list[str]]:
    issues: dict[str, list[str]] = {}

    def flag(kind: str, msg: str) -> None:
        issues.setdefault(kind, []).append(msg)

    for kind, doc in docs.items():
        if doc.confidence < MIN_CONFIDENCE:
            flag(kind, f"low extraction confidence {doc.confidence:.2f}")
        if doc.line_items:
            line_sum = sum((li.amount for li in doc.line_items), Decimal(0))
            if line_sum != doc.total:
                flag(kind, f"line items sum ₹{line_sum:,} ≠ document total ₹{doc.total:,}")
            for li in doc.line_items:
                if not li.cpt:
                    flag(kind, f"no CPT for '{li.description}'")
                elif not li.icd10:
                    flag(kind, f"CPT {li.cpt} has no supporting ICD-10 diagnosis")
        if any("does not match" in n for n in doc.notes):
            flag(kind, "printed CPT code disagrees with its description")

    inv, mri, est = docs.get("pt_invoice"), docs.get("mri_report"), docs.get("surgeon_estimate")
    if inv and len(inv.service_dates) < 2:
        flag("pt_invoice", "service dates missing")
    if est and not est.service_dates:
        flag("surgeon_estimate", "planned procedure date missing or unreadable")
    if mri and not {"S83.511A", "S83.241A"} & set(mri.diagnoses) and not {"S83.512A", "S83.242A"} & set(mri.diagnoses):
        flag("mri_report", "MRI does not document the ligament / meniscus injury")
    if mri and est:
        if est.laterality and mri.laterality and est.laterality != mri.laterality:
            flag("surgeon_estimate", f"laterality mismatch: estimate {est.laterality}, MRI {mri.laterality}")
        needed = {"29888": "ACL tear", "29881": "medial meniscus tear"}
        families = {"29888": ("S83.511A", "S83.512A"), "29881": ("S83.241A", "S83.242A")}
        for li in est.line_items:
            if li.cpt in needed and not set(families[li.cpt]) & set(mri.diagnoses):
                flag("surgeon_estimate", f"CPT {li.cpt} not supported by MRI ({needed[li.cpt]} missing)")
    return issues


def build_claims(docs: dict) -> list[Claim]:
    inv, mri, est = docs["pt_invoice"], docs["mri_report"], docs["surgeon_estimate"]
    sessions = next((int(n.split()[0]) for n in inv.notes if n.endswith("sessions documented")),
                    max((li.units for li in inv.line_items), default=0))
    return [
        Claim(claim_id="CLM-PT-PRIYA", patient=inv.patient, kind="outpatient_pt", service_date=inv.service_dates[-1],
              line_items=inv.line_items, total=inv.total, icd10=inv.diagnoses, sessions=sessions,
              provider=inv.provider, status="incurred"),
        Claim(claim_id="CLM-SX-AARAV", patient=est.patient, kind="surgery", service_date=est.service_dates[0],
              line_items=est.line_items, total=est.total, icd10=[d for d in mri.diagnoses if d.startswith("S83")],
              provider=est.provider, status="planned"),
    ]


def validate(state: DucoState, runtime: Runtime[RunContext]) -> dict:
    t = Tracer("validator", runtime.context.on_event)
    t.log("start", "Reflecting on extracted data: totals, codes, laterality, medical necessity")
    issues = check_documents(state.documents)
    flat = [f"{k}: {m}" for k, ms in issues.items() for m in ms]
    if not issues:
        claims = build_claims(state.documents)
        for c in claims:
            t.log("decision", f"{c.claim_id}: {c.patient.title()} ₹{c.total:,} on {c.service_date} "
                  f"CPT {', '.join(li.cpt for li in c.line_items)} / ICD-10 {', '.join(c.icd10)}")
        return {"validation_issues": [], "claims": claims, "trace": t.done("validated ✓")}

    for m in flat:
        t.log("warning", m)
    if state.extraction_attempts < MAX_EXTRACTION_ATTEMPTS:
        t.log("loop", f"Re-extracting {', '.join(issues)} with aggressive preprocessing",
              attempt=state.extraction_attempts)
        return {"validation_issues": flat, "extraction_variant": {k: "aggressive" for k in issues},
                "trace": t.done("re-extract")}
    t.log("decision", "Still inconsistent after retries, so escalating to human review instead of guessing")
    return {"validation_issues": flat, "status": "needs_human_review", "review_reasons": flat,
            "trace": t.done("escalate")}


def route_after_validation(state: DucoState) -> str:
    if state.status == "needs_human_review":
        return "human_review"
    return "extract" if state.validation_issues else "coverage"
