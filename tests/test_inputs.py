from tests.conftest import INPUTS, load_script

BRIEF_QUERY = (
    "Hi DuCO-Agent, I need to get my knee operated on soon, and Priya has some physical therapy "
    "bills lying around. We have Insurer1 (Plan A) and Insurer2 (Plan B). Can you help us figure "
    "out which plan pays first for my surgery and her bills? How much will we actually have to pay "
    "out of our own pocket? Also, we need the pre-auth letters generated for both insurers so we "
    "don't end up with a claim rejection. Please help!"
)


def test_inputs_exist_and_typed():
    magic = {
        "priya_pt_invoice.png": b"\x89PNG",
        "aarav_mri_report.pdf": b"%PDF",
        "surgeon_estimate.jpg": b"\xff\xd8\xff",
    }
    for name, prefix in magic.items():
        path = INPUTS / name
        assert path.exists(), name
        assert path.read_bytes()[: len(prefix)] == prefix, name


def test_invoice_has_no_codes():
    gen = load_script("generate_inputs")
    text = "\n".join(gen.invoice_printed_lines() + gen.invoice_handwritten_notes())
    for code in ("97161", "97110", "M54", "CPT", "ICD"):
        assert code not in text


def test_query_verbatim():
    assert (INPUTS / "user_query.txt").read_text(encoding="utf-8").strip() == BRIEF_QUERY


def test_mri_mentions_required_findings():
    import pdfplumber

    with pdfplumber.open(INPUTS / "aarav_mri_report.pdf") as pdf:
        text = "\n".join(page.extract_text() or "" for page in pdf.pages).lower()
    assert "complete tear of the anterior cruciate ligament (acl)" in text
    assert "medial meniscus tear" in text
    assert "right knee" in text
