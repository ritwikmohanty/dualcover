"""Denial pre-flight: draft packets from extracted data, then audit them against each insurer's rules."""

from __future__ import annotations

from duco.coding import CPT_TO_DX_FAMILY
from duco.models import ClaimResult, Enrollment, PlanPolicy
from duco.preflight.packet import Finding, PreauthPacket

DX_FAMILY = {"acl": ("S83.511A", "S83.512A"), "meniscus": ("S83.241A", "S83.242A"), "lbp": ("M54.50",)}


def _enrollment(enrollments: list[Enrollment], plan_id: str, member: str) -> Enrollment:
    return next(e for e in enrollments if e.plan_id == plan_id and e.member == member)


def build_packets(claims, results: list[ClaimResult], policies: dict[str, PlanPolicy],
                  enrollments: list[Enrollment]) -> list[PreauthPacket]:
    """First drafts — exactly what the extracted documents say, nothing more (the auditor finds the gaps)."""
    by_id = {r.claim_id: r for r in results}
    packets: list[PreauthPacket] = []
    for claim in claims:
        r = by_id[claim.claim_id]
        cpts = [li.cpt for li in claim.line_items if li.cpt]
        if claim.kind == "surgery":
            plans = [(r.primary, "primary")] + ([(r.secondary, "secondary")] if r.secondary else [])
            for pay, role in plans:
                pol = policies[pay.plan_id]
                if not set(cpts) & pol.preauth_cpts:
                    continue
                en = _enrollment(enrollments, pay.plan_id, claim.patient)
                packets.append(PreauthPacket(
                    packet_id=f"PA-{pay.plan_id}-SURGERY", insurer=pol.insurer, insurer_name=pol.insurer_name,
                    plan_id=pay.plan_id, policy_number=pol.policy_number, member_id=en.member_id, role=role,
                    purpose="preauth_surgery", claim_id=claim.claim_id, patient=claim.patient, provider=claim.provider,
                    service_date=claim.service_date, amount=claim.total, cpts=cpts, icd10=claim.icd10,
                    laterality="right" if any(c.endswith("1A") for c in claim.icd10) else None,
                    expected_benefit=pay.paid))
        elif claim.kind == "outpatient_pt" and r.secondary:
            pol = policies[r.secondary.plan_id]
            en = _enrollment(enrollments, pol.plan_id, claim.patient)
            packets.append(PreauthPacket(
                packet_id=f"CL-{pol.plan_id}-PT", insurer=pol.insurer, insurer_name=pol.insurer_name,
                plan_id=pol.plan_id, policy_number=pol.policy_number, member_id=en.member_id, role="secondary",
                purpose="secondary_claim_pt", claim_id=claim.claim_id, patient=claim.patient, provider=claim.provider,
                service_date=claim.service_date, amount=claim.total, cpts=cpts, icd10=claim.icd10[:1],
                sessions=claim.sessions, expected_benefit=r.secondary.paid))
    return packets


def audit(packets: list[PreauthPacket], claims, results: list[ClaimResult], policies: dict[str, PlanPolicy],
          enrollments: list[Enrollment]) -> list[Finding]:
    findings: list[Finding] = []
    by_claim = {c.claim_id: c for c in claims}
    by_result = {r.claim_id: r for r in results}

    # Set-level rules: every authorization an insurer requires must have a packet.
    for claim in claims:
        r = by_result[claim.claim_id]
        for pay in filter(None, [r.primary, r.secondary]):
            pol = policies[pay.plan_id]
            if claim.kind == "outpatient_pt" and pol.pt_preauth_session_threshold is not None \
                    and claim.sessions > pol.pt_preauth_session_threshold:
                if not any(p.purpose == "retro_auth_pt" and p.plan_id == pol.plan_id for p in packets):
                    findings.append(Finding(
                        packet_id=f"RA-{pol.plan_id}-PT", code="PT_SESSION_LIMIT", severity="high",
                        message=(f"Plan {pol.plan_id} requires authorization for physiotherapy beyond "
                                 f"{pol.pt_preauth_session_threshold} sessions; {claim.sessions} were delivered "
                                 f"with no authorization on file — sessions "
                                 f"{pol.pt_preauth_session_threshold + 1}–{claim.sessions} would be denied."),
                        fix=f"File a retrospective authorization with Plan {pol.plan_id} with treatment notes."))

    for p in packets:
        claim = by_claim[p.claim_id]
        # Diagnosis ↔ procedure linkage.
        for cpt in p.cpts:
            fam = CPT_TO_DX_FAMILY.get(cpt)
            if fam and fam in DX_FAMILY and not set(DX_FAMILY[fam]) & set(p.icd10):
                findings.append(Finding(packet_id=p.packet_id, code="DX_PROCEDURE_MISMATCH", severity="high",
                                        message=f"CPT {cpt} has no supporting diagnosis in the packet.",
                                        fix=f"Add the {fam.upper()} ICD-10 code documented in the records."))
        if p.purpose in {"preauth_surgery", "retro_auth_pt"}:
            if len(p.clinical_summary) < 120 or not p.attachments:
                findings.append(Finding(packet_id=p.packet_id, code="MISSING_MEDICAL_NECESSITY", severity="high",
                                        message="No clinical justification or supporting records attached.",
                                        fix="Summarise documented findings and attach the source records."))
        other = [e for e in enrollments if e.member == p.patient and e.plan_id != p.plan_id]
        if other and not p.cob_disclosure:
            findings.append(Finding(packet_id=p.packet_id, code="MISSING_COB_DISCLOSURE", severity="medium",
                                    message=f"Other coverage (Plan {other[0].plan_id}) not disclosed.",
                                    fix="Declare the other policy and the order of benefits."))
        if p.purpose == "secondary_claim_pt" and not p.primary_eob_ref and not p.hold_reason:
            findings.append(Finding(packet_id=p.packet_id, code="MISSING_PRIMARY_EOB", severity="high",
                                    message="Secondary claim filed without the primary insurer's settlement (EOB).",
                                    fix=("Hold the claim until the primary plan settles, "
                                         "then attach its explanation of benefits.")))
        if p.purpose == "preauth_surgery" and p.role == "secondary" and not p.primary_eob_ref:
            findings.append(Finding(packet_id=p.packet_id, code="MISSING_PRIMARY_REFERENCE", severity="low",
                                    message="Primary insurer's pre-authorization reference not quoted.",
                                    fix="Quote the primary pre-auth reference once issued."))
        if p.laterality and any(i.endswith("2A") for i in p.icd10) and p.laterality == "right":
            findings.append(Finding(packet_id=p.packet_id, code="LATERALITY_CONFLICT", severity="high",
                                    message="ICD-10 laterality conflicts with the procedure side.",
                                    fix="Correct the diagnosis code laterality."))
        if claim.total != p.amount:
            findings.append(Finding(packet_id=p.packet_id, code="AMOUNT_MISMATCH", severity="high",
                                    message="Packet amount differs from the source document.",
                                    fix="Use the billed amount from the document."))
    return findings
