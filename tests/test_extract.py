from datetime import date
from decimal import Decimal as D

import pytest

from duco.extract import extract_document, parse_query
from duco.extract.parsers import parse_invoice_text
from duco.llm.gemini import LLMUnavailable
from tests.conftest import INPUTS


@pytest.fixture(scope="module")
def invoice():
    return extract_document(INPUTS / "priya_pt_invoice.png", "pt_invoice", llm=None, variant="aggressive")


def test_invoice_ocr_total_lines_sessions(invoice):
    assert invoice.source == "ocr" and invoice.patient == "priya"
    assert invoice.total == D(30000)
    assert [(li.units, li.amount) for li in invoice.line_items] == [(1, D(3000)), (12, D(27000))]
    assert invoice.service_dates[0] == date(2026, 10, 5) and invoice.service_dates[-1] == date(2026, 11, 20)
    assert any("12 sessions" in n for n in invoice.notes)
    assert all(li.cpt is None for li in invoice.line_items)  # codes are not on the invoice


def test_unreadable_amount_lowers_confidence_not_guessed():
    text = ("Physical Therapy Evaluation 1 3,000 3.000\nTherapeutic Exercise 12 | 2,250 _|% 000\n"
            "TOTAL Rs. 30,000\nDates of Service: 05-10-2026 to 20-11-2026 (12 sessions)\nPatient: Mrs. Priya Sen")
    doc = parse_invoice_text(text)
    assert doc.confidence < 0.8
    assert any("unreadable" in n.lower() for n in doc.notes)


def test_mri_findings_acl_meniscus_right():
    doc = extract_document(INPUTS / "aarav_mri_report.pdf", "mri_report", llm=None)
    assert doc.source == "pdf" and doc.patient == "aarav" and doc.laterality == "right"
    joined = " | ".join(doc.findings).lower()
    assert "complete tear of the anterior cruciate ligament" in joined
    assert "medial meniscus tear" in joined
    assert doc.service_dates == [date(2026, 11, 24)]


def test_estimate_codes_and_amounts():
    doc = extract_document(INPUTS / "surgeon_estimate.jpg", "surgeon_estimate", llm=None)
    assert doc.patient == "aarav" and doc.laterality == "right"
    assert [(li.cpt, li.amount) for li in doc.line_items] == [("29888", D(350000)), ("29881", D(100000))]
    assert doc.total == D(450000)
    assert doc.service_dates == [date(2026, 12, 18)]


def test_query_goals_all_four():
    intent = parse_query((INPUTS / "user_query.txt").read_text(), llm=None)
    assert set(intent.goals) == {"primacy_surgery", "primacy_pt", "oop_estimate", "preauth_letters"}
    assert set(intent.insurers) == {"insurer1", "insurer2"}
    assert set(intent.patients) == {"priya", "aarav"}


class BrokenLLM:
    def generate_json(self, *a, **k):
        raise LLMUnavailable("quota exceeded")

    def generate_text(self, *a, **k):
        raise LLMUnavailable("quota exceeded")


def test_gemini_failure_falls_back():
    doc = extract_document(INPUTS / "surgeon_estimate.jpg", "surgeon_estimate", llm=BrokenLLM())
    assert doc.source == "ocr" and doc.total == D(450000)
    assert any("fallback" in n.lower() for n in doc.notes)
    intent = parse_query("Which plan pays first for my surgery?", llm=BrokenLLM())
    assert "primacy_surgery" in intent.goals


def test_missing_file_raises_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="nope.png"):
        extract_document(tmp_path / "nope.png", "pt_invoice", llm=None)
