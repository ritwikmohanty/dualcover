"""Pre-authorization / claim letters (PDF + Markdown), one per pre-flight-cleared packet.

Facts (codes, amounts, dates, references) always come from structured state. When Gemini is available it may
polish the clinical-justification prose; the polished text is accepted only if every code and amount survives.
"""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import HRFlowable, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from duco.coding import CPT_TABLE, ICD10
from duco.llm.gemini import LLMUnavailable
from duco.models import inr
from duco.preflight.packet import PURPOSE_TITLE, PreauthPacket

PATIENTS = {
    "aarav": {"name": "Mr. Aarav Sen", "age_sex": "34 / M", "short": "Mr. Sen"},
    "priya": {"name": "Mrs. Priya Sen", "age_sex": "32 / F", "short": "Mrs. Sen"},
}
SENDERS = {
    "preauth_surgery": ("Dr. Rohan Kulkarni, MS (Ortho), Fellowship Arthroscopy",
                        "Kulkarni Sports Injury & Arthroscopy Centre, Khar (W), Mumbai 400052",
                        "Treating Orthopaedic Surgeon · Reg. No. MMC-2009/07/4471"),
    "retro_auth_pt": ("S. Patil, BPT, MPT (Musculoskeletal)",
                      "ActiveCore Physiotherapy & Rehab Clinic, Lokhandwala, Andheri (W), Mumbai 400053",
                      "Treating Physiotherapist · on referral from Dr. Meera Iyer (Ortho)"),
    "secondary_claim_pt": ("Mrs. Priya Sen", "Mumbai", "Claimant (dependent member)"),
}

NAVY = colors.HexColor("#1e3a5f")


def _font() -> tuple[str, str, str]:
    """Regular font, bold font and rupee prefix for PDFs.

    Standard PDF fonts (and Arial Unicode) predate the ₹ sign (U+20B9), so letters use "Rs." (the usual form in
    Indian formal correspondence) and render identically on every machine.
    """
    return "Helvetica", "Helvetica-Bold", "Rs. "


def _money(x, sym: str) -> str:
    return inr(x).replace("₹", sym)


def cob_paragraph(p: PreauthPacket, state, sym: str) -> str:
    r = next(r for r in state.results if r.claim_id == p.claim_id)
    who = PATIENTS[p.patient]["short"]
    other = p.other_coverage or "another group policy"
    if p.purpose == "preauth_surgery" and p.role == "primary":
        return (f"<b>Coordination of benefits.</b> {who} is the employee-subscriber under this policy and is also "
                f"covered as a dependent under {other}. Under the non-dependent/dependent order-of-benefit rule, "
                f"{p.insurer_name} is the <b>primary payer</b>. Based on the policy terms (deductible, co-insurance, "
                f"out-of-pocket limit and remaining family floater), the expected primary benefit is "
                f"<b>{_money(r.primary.paid, sym)}</b> of the estimated {_money(r.billed, sym)}. A parallel request "
                f"is being filed with the secondary insurer.")
    if p.purpose == "preauth_surgery":
        ref = f" (reference <b>{p.primary_eob_ref}</b>)" if p.primary_eob_ref else ""
        return (f"<b>Coordination of benefits.</b> {who} is covered under this policy as a dependent; the primary "
                f"policy is {other}. Pre-authorization has been filed with the primary insurer{ref}, with an "
                f"expected primary benefit of {_money(r.primary.paid, sym)}. We request authorization of "
                f"<b>{p.insurer_name} as secondary payer</b> for the remaining balance of "
                f"<b>{_money(r.billed - r.primary.paid, sym)}</b>. The deductible of "
                f"{_money(r.secondary.deductible_credit, sym)} already satisfied under the primary plan should be "
                f"credited under this policy's coordination-of-benefits provision.")
    if p.purpose == "retro_auth_pt":
        return (f"<b>Coordination of benefits.</b> {who} is the employee-subscriber under this policy, which is "
                f"therefore the <b>primary payer</b>; she is also covered as a dependent under {other}, which will "
                f"be billed as secondary after this policy settles.")
    if p.primary_eob_ref:
        primary_line = (f"The primary insurer settled <b>{_money(r.primary.paid, sym)}</b> of the "
                        f"{_money(r.billed, sym)} bill (explanation of benefits {p.primary_eob_ref}).")
    else:
        primary_line = (f"The claim has been filed with the primary insurer, with an <b>expected</b> primary benefit "
                        f"of {_money(r.primary.paid, sym)} of the {_money(r.billed, sym)} bill; its explanation of "
                        "benefits will be enclosed on receipt.")
    return (f"<b>Coordination of benefits.</b> {primary_line} We request that {p.insurer_name}, as "
            f"<b>secondary payer</b>, consider the remaining balance of "
            f"<b>{_money(r.billed - r.primary.paid, sym)}</b>. Under the policy terms the expected secondary benefit "
            f"is {_money(r.secondary.paid, sym)}, with the deductible already met under the primary plan credited.")


def request_paragraph(p: PreauthPacket, sym: str) -> str:
    who = PATIENTS[p.patient]["name"]
    if p.purpose == "preauth_surgery":
        return (f"We request pre-authorization for the procedures listed above for {who}, planned for "
                f"<b>{p.service_date:%d %B %Y}</b>, estimated at <b>{_money(p.amount, sym)}</b> including surgeon, "
                "anaesthesia, operating theatre, graft fixation implants and a one-night stay. A cashless "
                "authorization decision before the admission date would be appreciated.")
    if p.purpose == "retro_auth_pt":
        return (f"We request retrospective authorization of the physiotherapy course for {who}, in particular "
                f"sessions 11–{p.sessions}, which exceeded the 10-session pre-authorization threshold, so that the "
                f"claim of <b>{_money(p.amount, sym)}</b> for services ending {p.service_date:%d %B %Y} can be "
                "processed in full under the policy's outpatient physiotherapy benefit.")
    return (f"Please process this secondary claim for {who} for physiotherapy services ending "
            f"{p.service_date:%d %B %Y}, billed at {_money(p.amount, sym)}.")


def justification(p: PreauthPacket, llm) -> tuple[str, str]:
    base = p.clinical_summary
    if llm is None or p.purpose == "secondary_claim_pt":
        return base, "template"
    try:
        text = llm.generate_text(
            "Rewrite this clinical justification for an Indian health insurer's pre-authorization desk. Keep it "
            "clinically precise, formal and under 170 words. Do not add facts. Keep every code, date and amount "
            f"exactly as written.\n\n{base}")
    except LLMUnavailable:
        return base, "template (Gemini unavailable)"
    required = [*p.cpts, *p.icd10, *re.findall(r"₹[\d,]+", base)]
    if all(tok in text for tok in required):
        return text.replace("\n", " "), "gemini"
    return base, "template (LLM output dropped a required fact)"


def _styles(font: str, bold: str) -> dict[str, ParagraphStyle]:
    ss = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=ss["BodyText"], fontName=font, fontSize=10, leading=14.2, spaceAfter=6)
    return {
        "body": body,
        "small": ParagraphStyle("small", parent=body, fontSize=8.3, leading=11, textColor=colors.HexColor("#555555")),
        "head": ParagraphStyle("head", parent=body, fontName=bold, fontSize=13.5, leading=17, textColor=NAVY),
        "sub": ParagraphStyle("sub", parent=body, fontSize=9, leading=12, textColor=colors.HexColor("#444444")),
        "right": ParagraphStyle("right", parent=body, alignment=TA_RIGHT, fontSize=9),
        "h2": ParagraphStyle("h2", parent=body, fontName=bold, fontSize=10.5, textColor=NAVY, spaceBefore=6,
                             spaceAfter=3),
    }


def render_letter_pdf(p: PreauthPacket, state, path: Path, llm=None, today: date | None = None) -> tuple[str, str]:
    font, bold, sym = _font()
    st = _styles(font, bold)
    today = today or date.today()
    sender = SENDERS[p.purpose]
    patient = PATIENTS[p.patient]
    just_text, just_source = justification(p, llm)
    just_text = just_text.replace("₹", sym)

    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm, topMargin=16 * mm,
                            bottomMargin=16 * mm, title=PURPOSE_TITLE[p.purpose], author=sender[0])
    story = [
        Paragraph(sender[0], st["head"]),
        Paragraph(f"{sender[1]}<br/>{sender[2]}", st["sub"]),
        HRFlowable(width="100%", color=NAVY, thickness=1.4, spaceBefore=5, spaceAfter=8),
        Table([[Paragraph(f"To,<br/><b>Pre-Authorization &amp; Claims Department</b><br/>{p.insurer_name}", st["body"]),
                Paragraph(f"Date: {today:%d %B %Y}<br/>Our ref: DUALCOVER/{p.packet_id}"
                          + (f"<br/>Insurer ref: {p.submitted_ref}" if p.submitted_ref else ""), st["right"])]],
              colWidths=[105 * mm, 65 * mm], style=[("VALIGN", (0, 0), (-1, -1), "TOP")]),
        Spacer(1, 6),
        Paragraph(f"<b>Subject: {PURPOSE_TITLE[p.purpose]}</b>", st["body"]),
    ]
    rows = [
        ["Patient", patient["name"], "Age / Sex", patient["age_sex"]],
        ["Policy number", p.policy_number, "Member ID", p.member_id],
        ["Payer role", f"{p.role.title()} payer (Plan {p.plan_id})", "Provider", p.provider or "Not stated"],
        ["Date of service" if p.purpose != "preauth_surgery" else "Planned date", f"{p.service_date:%d-%m-%Y}",
         "Amount", _money(p.amount, sym)],
    ]
    meta = Table([[Paragraph(str(c), st["sub"]) for c in r] for r in rows],
                 colWidths=[28 * mm, 57 * mm, 24 * mm, 61 * mm])
    meta.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#b8c4d6")),
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#eef2f8")),
        ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#eef2f8")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story += [meta, Spacer(1, 8), Paragraph("Procedures and diagnoses", st["h2"])]

    claim = next(c for c in state.claims if c.claim_id == p.claim_id)
    code_rows = [["CPT", "Procedure", "Units", "Linked ICD-10", "Amount"]]
    for li in claim.line_items:
        dx = ", ".join(li.icd10) or ", ".join(p.icd10[:1])
        code_rows.append([li.cpt or "Not coded", CPT_TABLE[li.cpt].descriptor if li.cpt in CPT_TABLE else li.description,
                          str(li.units), dx, _money(li.amount, sym)])
    codes = Table([[Paragraph(f"<font color='white'><b>{c}</b></font>", st["sub"]) for c in code_rows[0]]]
                  + [[Paragraph(str(c), st["sub"]) for c in r] for r in code_rows[1:]],
                  colWidths=[16 * mm, 76 * mm, 13 * mm, 29 * mm, 36 * mm])
    codes.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#b8c4d6")), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    dx_list = "; ".join(f"<b>{c}</b> {ICD10.get(c, '')}" for c in p.icd10)
    story += [codes, Spacer(1, 4), Paragraph(f"Diagnoses: {dx_list}", st["sub"])]

    if p.purpose != "secondary_claim_pt":
        story += [Paragraph("Clinical justification / medical necessity", st["h2"]), Paragraph(just_text, st["body"])]
    story += [Paragraph("Request", st["h2"]), Paragraph(request_paragraph(p, sym), st["body"]),
              Paragraph(cob_paragraph(p, state, sym), st["body"]),
              Paragraph("Enclosures", st["h2"]),
              Paragraph("<br/>".join(f"{i}. {a}" for i, a in enumerate(p.attachments, 1)) or "None", st["body"])]
    story.append(KeepTogether([
        Spacer(1, 14),
        Paragraph("Yours faithfully,", st["body"]), Spacer(1, 18),
        Paragraph(f"<b>{sender[0]}</b><br/>{sender[2]}", st["body"]),
        Spacer(1, 6),
        Paragraph(f"Patient consent: {patient['name']} has consented to the disclosure of the enclosed medical "
                  "information to the insurer(s) named for the purpose of this request.", st["small"]),
    ]))
    story += [Spacer(1, 10), HRFlowable(width="100%", color=colors.HexColor("#cccccc"), thickness=0.6),
              Paragraph(_footer(state), st["small"])]
    doc.build(story)
    return just_source, just_text


def _footer(state) -> str:
    blocking = [f for f in state.findings if getattr(f, "severity", "") in {"high", "medium"}]
    audit = ("the packet passed a pre-submission denial audit" if not blocking
             else f"WARNING: {len(blocking)} unresolved denial-audit finding(s); do not submit before review")
    return ("Prepared with DualCover from the patient's documents; codes and amounts were validated and "
            f"{audit}. To be reviewed and signed by the sender before submission. Contains confidential health "
            "information.")


def render_letter_md(p: PreauthPacket, state, path: Path, just_text: str) -> None:
    patient = PATIENTS[p.patient]
    claim = next(c for c in state.claims if c.claim_id == p.claim_id)
    plain = lambda s: re.sub(r"<[^>]+>", "", s)  # noqa: E731
    lines = [f"# {PURPOSE_TITLE[p.purpose]}", "", f"**To:** Pre-Authorization & Claims Department, {p.insurer_name}  ",
             f"**From:** {SENDERS[p.purpose][0]}  ", f"**Ref:** DUALCOVER/{p.packet_id}"
             + (f" · insurer ref {p.submitted_ref}" if p.submitted_ref else ""), "",
             f"| Patient | {patient['name']} ({patient['age_sex']}) |", "|---|---|",
             f"| Policy / member | {p.policy_number} / {p.member_id} |",
             f"| Payer role | {p.role.title()} (Plan {p.plan_id}) |", f"| Date | {p.service_date:%d-%m-%Y} |",
             f"| Amount | {inr(p.amount)} |", "", "| CPT | Procedure | Units | ICD-10 | Amount |", "|---|---|---:|---|---:|"]
    for li in claim.line_items:
        lines.append(f"| {li.cpt} | {CPT_TABLE[li.cpt].descriptor if li.cpt in CPT_TABLE else li.description} | "
                     f"{li.units} | {', '.join(li.icd10)} | {inr(li.amount)} |")
    if p.purpose != "secondary_claim_pt":
        lines += ["", "## Clinical justification", "", just_text]
    lines += ["", "## Request", "", plain(request_paragraph(p, "₹")), "", plain(cob_paragraph(p, state, "₹")), "",
              "## Enclosures", "", *[f"{i}. {a}" for i, a in enumerate(p.attachments, 1)]]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def render_letters(state, out: Path, llm=None) -> list[dict]:
    out.mkdir(parents=True, exist_ok=True)
    rendered = []
    order = {"PA-B-SURGERY": 0, "PA-A-SURGERY": 1, "RA-A-PT": 2, "CL-B-PT": 3}
    for p in sorted(state.packets, key=lambda p: order.get(p.packet_id, 9)):
        pdf = out / f"letter_{p.packet_id}.pdf"
        source, text = render_letter_pdf(p, state, pdf, llm=llm)
        md = out / f"letter_{p.packet_id}.md"
        render_letter_md(p, state, md, text)
        rendered.append({"packet_id": p.packet_id, "insurer": p.insurer_name, "title": PURPOSE_TITLE[p.purpose],
                         "role": p.role, "pdf": pdf, "md": md, "justification_source": source,
                         "reference": p.submitted_ref, "hold": p.hold_reason,
                         "hold_plan": "A" if p.plan_id == "B" else "B"})
    return rendered
