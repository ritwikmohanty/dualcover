from decimal import Decimal as D

from duco.coding import CPT_TABLE, resolve_codes
from duco.extract import extract_document
from duco.models import ClinicalDocument, LineItem
from tests.conftest import INPUTS


def test_codes_pt_97161_97110_m5450():
    doc = ClinicalDocument(kind="pt_invoice", patient="priya", total=D(30000), notes=["chronic LBP"],
                           raw_text="Complaint: Chronic low back pain",
                           line_items=[LineItem(description="Physica| Therapy Evaluation", amount=D(3000)),
                                       LineItem(description="Therapeutic Exercise", units=12, amount=D(27000))])
    out = resolve_codes(doc, llm=None)
    assert [li.cpt for li in out.line_items] == ["97161", "97110"]
    assert all(li.icd10 == ["M54.50"] for li in out.line_items)
    assert out.diagnoses == ["M54.50", "G89.29"]


def test_codes_knee_from_mri_and_estimate():
    mri = resolve_codes(extract_document(INPUTS / "aarav_mri_report.pdf", "mri_report", llm=None), llm=None)
    assert {"S83.511A", "S83.241A"} <= set(mri.diagnoses)
    est = resolve_codes(extract_document(INPUTS / "surgeon_estimate.jpg", "surgeon_estimate", llm=None), llm=None)
    assert {li.cpt: li.icd10 for li in est.line_items} == {"29888": ["S83.511A"], "29881": ["S83.241A"]}


def test_printed_cpt_must_match_description():
    doc = ClinicalDocument(kind="surgeon_estimate", patient="aarav", total=D(1), laterality="right",
                           line_items=[LineItem(description="Arthroscopically aided ACL reconstruction",
                                                cpt="29881", amount=D(1))])
    out = resolve_codes(doc, llm=None)
    assert any("does not match" in n for n in out.notes)


def test_unknown_description_left_uncoded():
    doc = ClinicalDocument(kind="pt_invoice", patient="priya", total=D(1),
                           line_items=[LineItem(description="Parking charges", amount=D(1))])
    out = resolve_codes(doc, llm=None)
    assert out.line_items[0].cpt is None and any("no code" in n.lower() for n in out.notes)


def test_table_has_required_codes():
    assert {"97161", "97110", "29888", "29881"} <= set(CPT_TABLE)
