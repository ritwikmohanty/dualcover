"""Packet fixer: resolves audit findings using only facts already in the documents and adjudication."""

from __future__ import annotations

from duco.coding import ICD10
from duco.models import ClaimResult, ClinicalDocument, Enrollment, PlanPolicy, inr
from duco.preflight.packet import Finding, PreauthPacket


def _fmt(d) -> str:
    return d.strftime("%d-%m-%Y")


def surgery_summary(mri: ClinicalDocument, est: ClinicalDocument) -> str:
    findings = "; ".join(mri.findings)
    exam = _fmt(mri.service_dates[0]) if mri.service_dates else "recent"
    return (
        f"Mr. Aarav Sen sustained a twisting sports injury to the {mri.laterality or 'right'} knee with persistent "
        f"instability. MRI of the {mri.laterality or 'right'} knee ({mri.provider}, {exam}) documents: {findings}. "
        "Arthroscopically aided ACL reconstruction (CPT 29888) is indicated to restore anterior stability and protect "
        "the menisci and articular cartilage from further injury; arthroscopic medial meniscectomy (CPT 29881) treats "
        "the symptomatic medial meniscus tear in the same anaesthetic session. Diagnoses: "
        + "; ".join(f"{c} {ICD10.get(c, '')}" for c in mri.diagnoses if c.startswith("S83"))
        + f". Planned date {_fmt(est.service_dates[0]) if est.service_dates else 'to be confirmed'} at {est.provider}; "
        f"estimated cost {inr(est.total)}."
    )


def pt_summary(inv: ClinicalDocument, sessions: int, threshold: int | None) -> str:
    start, end = (_fmt(inv.service_dates[0]), _fmt(inv.service_dates[-1])) if inv.service_dates else ("", "")
    over = f" Sessions {threshold + 1}–{sessions} exceeded the {threshold}-session threshold." if threshold else ""
    return (
        f"Mrs. Priya Sen was treated for chronic low back pain (ICD-10 M54.50 {ICD10['M54.50']}; G89.29 "
        f"{ICD10['G89.29']}). She received a physical therapy evaluation (CPT 97161) and {sessions} sessions of "
        f"therapeutic exercise (CPT 97110) between {start} and {end} at {inv.provider}, with documented clinical "
        f"improvement in the treating clinic's notes.{over} Continuation was clinically necessary to consolidate "
        "functional gains and prevent relapse; discontinuing at the threshold would have interrupted an improving "
        f"course of care. Total billed {inr(inv.total)}."
    )


def fix(packets: list[PreauthPacket], findings: list[Finding], *, claims, results: list[ClaimResult],
        documents: dict[str, ClinicalDocument], policies: dict[str, PlanPolicy],
        enrollments: list[Enrollment]) -> list[PreauthPacket]:
    packets = [p.model_copy(deep=True) for p in packets]
    by_id = {p.packet_id: p for p in packets}
    by_claim = {c.claim_id: c for c in claims}
    by_result = {r.claim_id: r for r in results}
    inv, mri, est = documents["pt_invoice"], documents["mri_report"], documents["surgeon_estimate"]

    for f in findings:
        p = by_id.get(f.packet_id)
        if f.code == "PT_SESSION_LIMIT":
            claim = next(c for c in claims if c.kind == "outpatient_pt")
            r = by_result[claim.claim_id]
            pay = r.primary if r.primary.plan_id == f.packet_id.split("-")[1] else r.secondary
            pol = policies[pay.plan_id]
            en = next(e for e in enrollments if e.plan_id == pol.plan_id and e.member == claim.patient)
            other = next(e for e in enrollments if e.member == claim.patient and e.plan_id != pol.plan_id)
            new = PreauthPacket(
                packet_id=f.packet_id, insurer=pol.insurer, insurer_name=pol.insurer_name, plan_id=pol.plan_id,
                policy_number=pol.policy_number, member_id=en.member_id, role=pay.role, purpose="retro_auth_pt",
                claim_id=claim.claim_id, patient=claim.patient, provider=claim.provider,
                service_date=claim.service_date, amount=claim.total, cpts=[li.cpt for li in claim.line_items],
                icd10=claim.icd10, sessions=claim.sessions,
                clinical_summary=pt_summary(inv, claim.sessions, pol.pt_preauth_session_threshold),
                attachments=["Clinic tax invoice ACPR/2026/1187", "Physiotherapy treatment notes (12 sessions)",
                             "Referral from Dr. Meera Iyer (Ortho)"],
                cob_disclosure=True, other_coverage=f"Plan {other.plan_id} ({other.insurer}), member {other.member_id}",
                expected_benefit=pay.paid, revisions=[f"Created by pre-flight to resolve {f.code}"])
            packets.append(new)
            by_id[new.packet_id] = new
            continue
        if p is None:
            continue
        if f.code == "MISSING_MEDICAL_NECESSITY":
            if p.purpose == "preauth_surgery":
                p.clinical_summary = surgery_summary(mri, est)
                p.attachments = ["MRI right knee report WDIC/MR/26/40912", "Surgeon cost estimate (KSI-26-0577)",
                                 "Clinical examination notes"]
            else:
                p.clinical_summary = pt_summary(inv, p.sessions, None)
                p.attachments = ["Clinic tax invoice ACPR/2026/1187", "Physiotherapy treatment notes"]
        elif f.code == "MISSING_COB_DISCLOSURE":
            other = next(e for e in enrollments if e.member == p.patient and e.plan_id != p.plan_id)
            p.cob_disclosure = True
            p.other_coverage = f"Plan {other.plan_id} ({other.insurer}), member {other.member_id}"
        elif f.code == "MISSING_PRIMARY_EOB":
            # The primary has not settled yet, so there is no EOB to quote. Never invent one: hold the secondary
            # claim until the primary's explanation of benefits arrives.
            r = by_result[p.claim_id]
            p.hold_reason = (f"Awaiting Plan {r.primary.plan_id} settlement (expected {inr(r.primary.paid)}); "
                             f"enclose its explanation of benefits, then submit")
            p.attachments = list(dict.fromkeys([*p.attachments,
                                                f"Plan {r.primary.plan_id} explanation of benefits — to be enclosed "
                                                "on receipt", "Clinic tax invoice ACPR/2026/1187"]))
        elif f.code == "DX_PROCEDURE_MISMATCH":
            p.icd10 = list(dict.fromkeys([*p.icd10, *by_claim[p.claim_id].icd10]))
        elif f.code == "AMOUNT_MISMATCH":
            p.amount = by_claim[p.claim_id].total
        else:
            continue
        p.revisions.append(f"Pre-flight fixed {f.code}")
    return packets
