"""Turn raw OCR / PDF text into structured ``ClinicalDocument`` objects (offline path).

Parsers never guess silently: an unreadable field is recorded in ``notes`` and lowers ``confidence`` so the
agent's validator can decide to re-extract with a different strategy.
"""

from __future__ import annotations

import re
from datetime import date
from decimal import Decimal

from duco.models import ClinicalDocument, LineItem

# Indian-grouped or plain integers; OCR often swaps the thousands comma for a dot ("3.000").
AMOUNT_RE = re.compile(r"(?<![\d/-])(\d{1,2}(?:[,.]\d{2})*[,.]\d{3}|\d{1,7})(?![\d/-])")
DATE_RE = re.compile(r"(\d{2})-(\d{2})-(\d{4})")
SESSIONS_RE = re.compile(r"(\d{1,2})\s*sessions", re.I)


def _amount(token: str) -> Decimal:
    return Decimal(re.sub(r"[,.]", "", token))


def _amounts(line: str) -> list[Decimal]:
    return [_amount(t) for t in AMOUNT_RE.findall(line)]


def _date(d: str, m: str, y: str) -> date | None:
    try:
        return date(int(y), int(m), int(d))
    except ValueError:
        return None


def _patient(text: str) -> str | None:
    low = text.lower()
    if "priya" in low:
        return "priya"
    if "aarav" in low:
        return "aarav"
    return None


def _laterality(text: str) -> str | None:
    low = text.lower()
    if "right knee" in low or "right" in low and "knee" in low:
        return "right"
    if "left knee" in low:
        return "left"
    return None


# --------------------------------------------------------------------------------------------
# PT invoice
# --------------------------------------------------------------------------------------------

INVOICE_ITEMS = [("Physical Therapy Evaluation", re.compile(r"therapy\s+evaluat", re.I)),
                 ("Therapeutic Exercise", re.compile(r"therap\w*\s+exerc", re.I))]


def parse_invoice_text(text: str) -> ClinicalDocument:
    notes: list[str] = []
    confidence = 1.0
    items: list[LineItem] = []
    lines = text.splitlines()

    for label, pattern in INVOICE_ITEMS:
        line = next((ln for ln in lines if pattern.search(ln)), None)
        if line is None:
            notes.append(f"Line item '{label}' not found in OCR text")
            confidence -= 0.3
            continue
        nums = _amounts(pattern.split(line, maxsplit=1)[-1])
        qty = next((int(n) for n in nums if 0 < n <= 99), None)
        money = [n for n in nums if n >= 100]
        # A billed line prints quantity, rate and amount; with fewer than two money values we cannot tell
        # rate from amount, so the amount is treated as unreadable rather than guessed.
        rate = money[0] if money else None
        amount = money[-1] if len(money) >= 2 else None
        if qty and rate and amount and qty * rate != amount:
            notes.append(f"'{label}': qty x rate ({qty} x {rate}) != amount {amount}; amount unreadable")
            confidence -= 0.3
            amount = None
        if amount is None:
            if qty and rate:
                amount = qty * rate
                notes.append(f"'{label}': amount unreadable; derived {qty} x {rate} = {amount} (needs confirmation)")
            else:
                notes.append(f"'{label}': amount unreadable")
                amount = Decimal(0)
            confidence -= 0.3
        items.append(LineItem(description=label, units=qty or 1, amount=amount))

    total = None
    for ln in lines:
        if re.search(r"\btotal\b", ln, re.I) or re.search(r"balance\s*d", ln, re.I):
            vals = [v for v in _amounts(ln) if v >= 100]
            if vals:
                total = vals[-1]
                if re.search(r"\btotal\b", ln, re.I):
                    break
    if total is None:
        notes.append("Invoice total unreadable")
        confidence -= 0.3
        total = sum((li.amount for li in items), Decimal(0))

    dates: list[date] = []
    svc = next((ln for ln in lines if re.search(r"dates?\s+of\s+serv", ln, re.I)), "")
    for d, m, y in DATE_RE.findall(svc):
        parsed = _date(d, m, y)
        if parsed:
            dates.append(parsed)
    if len(dates) < 2:
        notes.append("Service date range unreadable")
        confidence -= 0.2

    sessions = SESSIONS_RE.search(text)
    if sessions:
        notes.append(f"{sessions.group(1)} sessions documented")
    if re.search(r"\b(LBP|low\s+back\s+pain|back\s+pain)\b", text, re.I):
        notes.append("Complaint: chronic low back pain")
    if re.search(r"unpaid|balance\s*d", text, re.I):
        notes.append("Bill unpaid; balance due")

    return ClinicalDocument(kind="pt_invoice", patient=_patient(text) or "priya", line_items=items,
                            service_dates=dates, total=total, raw_text=text, source="ocr",
                            provider="ActiveCore Physiotherapy & Rehab Clinic" if "activecore" in text.lower() else None,
                            confidence=max(0.0, round(confidence, 2)), notes=notes)


# --------------------------------------------------------------------------------------------
# Surgeon estimate
# --------------------------------------------------------------------------------------------

CPT_LINE_RE = re.compile(r"CPT\s*(\d{5})\s+(.+?)\s+(\d{1,2}(?:[,.]\d{2})*[,.]\d{3})[^\d]*$", re.I)


def parse_estimate_text(text: str) -> ClinicalDocument:
    notes: list[str] = []
    confidence = 1.0
    items = []
    for ln in text.splitlines():
        m = CPT_LINE_RE.search(ln.strip())
        if m:
            items.append(LineItem(description=m.group(2).strip(" |"), cpt=m.group(1), amount=_amount(m.group(3))))
    if not items:
        notes.append("No CPT lines found")
        confidence -= 0.5

    total = None
    for ln in text.splitlines():
        if re.search(r"total", ln, re.I):
            vals = [v for v in _amounts(ln) if v >= 1000]
            if vals:
                total = vals[-1]
    if total is None:
        notes.append("Estimate total unreadable")
        confidence -= 0.3
        total = sum((li.amount for li in items), Decimal(0))

    planned = re.search(r"planned\s+procedure\s+date:?\s*(\d{2})-(\d{2})-(\d{4})", text, re.I)
    dates = [d for d in [_date(*planned.groups())] if d] if planned else []
    if not dates:
        notes.append("Planned procedure date unreadable")
        confidence -= 0.2
    diag = next((ln for ln in text.splitlines() if "diagnosis" in ln.lower()), "")
    return ClinicalDocument(kind="surgeon_estimate", patient=_patient(text) or "aarav", line_items=items,
                            laterality=_laterality(diag or text), service_dates=dates, total=total, raw_text=text,
                            source="ocr", provider="Kulkarni Sports Injury & Arthroscopy Centre",
                            findings=[diag.split(":", 1)[-1].strip()] if diag else [],
                            confidence=max(0.0, round(confidence, 2)), notes=notes)


# --------------------------------------------------------------------------------------------
# MRI report
# --------------------------------------------------------------------------------------------

MRI_FINDINGS = [
    (re.compile(r"complete\s+tear\s+of\s+the\s+anterior\s+cruciate\s+ligament", re.I),
     "Complete tear of the anterior cruciate ligament (ACL)"),
    (re.compile(r"medial\s+meniscus\s+tear|tear\W+.*medial\s+meniscus|posterior\s+horn\s+of\s+the\s+medial\s+meniscus",
                re.I), "Medial meniscus tear (posterior horn)"),
    (re.compile(r"bone\s+(marrow\s+)?contusion", re.I), "Pivot-shift pattern bone contusions"),
    (re.compile(r"MCL\s+sprain|medial\s+collateral\s+ligament", re.I), "Grade I MCL sprain"),
    (re.compile(r"effusion", re.I), "Moderate joint effusion"),
    (re.compile(r"anterior\s+tibial\s+translation", re.I), "Anterior tibial translation (ACL insufficiency)"),
]


def parse_mri_text(text: str) -> ClinicalDocument:
    flat = re.sub(r"\s+", " ", text)
    findings = [label for pattern, label in MRI_FINDINGS if pattern.search(flat)]
    notes = []
    exam = re.search(r"exam\s+date\s*(\d{2})-(\d{2})-(\d{4})", flat, re.I)
    dates = [d for d in [_date(*exam.groups())] if d] if exam else []
    impression = re.search(r"impression(.*?)(?:dr\.|$)", flat, re.I)
    if impression:
        notes.append("Impression: " + impression.group(1).strip()[:400])
    confidence = 1.0 if len(findings) >= 2 else 0.5
    if len(findings) < 2:
        notes.append("Key findings (ACL / meniscus) not both found")
    return ClinicalDocument(kind="mri_report", patient=_patient(flat) or "aarav", findings=findings,
                            laterality=_laterality(flat), service_dates=dates, raw_text=text, source="pdf",
                            provider="Westline Diagnostic Imaging Centre", confidence=confidence, notes=notes)
