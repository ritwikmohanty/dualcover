"""Upload intake: every accepted format is checked before the run and saved in the form the extractors read."""

import io
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pypdfium2 as pdfium
import pytest
from PIL import Image

from duco.extract import extract_document
from duco.extract.transcript import parse_query_rules
from duco.intake import ACCEPTED, check_upload, decode_text, request_with_goals, save_upload
from duco.llm.gemini import GeminiClient
from tests.conftest import INPUTS

MRI_PDF = (INPUTS / "aarav_mri_report.pdf").read_bytes()
INVOICE_PNG = (INPUTS / "priya_pt_invoice.png").read_bytes()


def _mri_scan() -> Image.Image:
    """The MRI report as a scanner would see it: pixels only, no text layer."""
    return pdfium.PdfDocument(MRI_PDF)[0].render(scale=300 / 72).to_pil().convert("RGB")


def _encode(img: Image.Image, fmt: str, **kw) -> bytes:
    buf = io.BytesIO()
    img.save(buf, fmt, **kw)
    return buf.getvalue()


@pytest.fixture(scope="module")
def scanned_mri_pdf() -> bytes:
    return _encode(_mri_scan(), "PDF", resolution=300)


def test_scanned_mri_pdf_is_read_with_ocr(tmp_path, scanned_mri_pdf):
    path = tmp_path / "aarav_mri_report.pdf"
    path.write_bytes(scanned_mri_pdf)
    doc = extract_document(path, "mri_report", llm=None)
    assert doc.source == "ocr" and doc.patient == "aarav" and doc.laterality == "right"
    joined = " | ".join(doc.findings).lower()
    assert "complete tear of the anterior cruciate ligament" in joined and "medial meniscus tear" in joined
    assert doc.service_dates == [date(2026, 11, 24)]
    assert any("no text layer" in n.lower() for n in doc.notes)


def test_mri_photo_is_saved_as_pdf_and_read(tmp_path):
    target = tmp_path / "aarav_mri_report.pdf"
    save_upload("mri_report", "IMG_2041.JPG", _encode(_mri_scan(), "JPEG", quality=90), target)
    assert target.read_bytes()[:4] == b"%PDF"
    doc = extract_document(target, "mri_report", llm=None)
    assert doc.source == "ocr" and len(doc.findings) >= 2 and doc.laterality == "right"


def test_text_pdf_is_ready_and_reports_its_text_layer():
    check = check_upload("mri_report", "report.pdf", MRI_PDF)
    assert check.level == "ready" and not check.problems
    assert "1 page" in check.summary and "text layer" in check.summary
    assert check.preview is not None


def test_scanned_pdf_is_ready_and_says_it_will_use_ocr(scanned_mri_pdf):
    check = check_upload("mri_report", "scan.pdf", scanned_mri_pdf)
    assert check.level == "ready" and "OCR" in check.summary


@pytest.mark.parametrize(("name", "data", "expected"), [
    ("bill.png", b"", "empty"),
    ("bill.png", b"this is not an image", "could not be opened"),
    ("bill.pdf", b"%PDF-1.4 truncated", "could not be opened"),
    ("bill.docx", b"PK\x03\x04", "PNG, JPG"),
])
def test_unusable_files_are_rejected_with_a_reason(name, data, expected):
    check = check_upload("pt_invoice", name, data)
    assert check.level == "error"
    assert any(expected in p for p in check.problems), check.problems


def test_low_resolution_photo_gets_a_warning():
    check = check_upload("surgeon_estimate", "tiny.jpg", _encode(Image.new("RGB", (320, 240), "white"), "JPEG"))
    assert check.level == "warn" and any("resolution" in p for p in check.problems)


def test_pdf_bill_is_rendered_to_an_image_and_extra_pages_are_flagged(tmp_path):
    page = Image.open(io.BytesIO(INVOICE_PNG)).convert("RGB")
    two_pages = _encode(page, "PDF", resolution=150, save_all=True, append_images=[page])
    check = check_upload("pt_invoice", "invoice.pdf", two_pages)
    assert check.level == "warn" and any("page 1" in p for p in check.problems)
    target = tmp_path / "priya_pt_invoice.png"
    save_upload("pt_invoice", "invoice.pdf", two_pages, target)
    saved = Image.open(target)
    assert saved.format == "PNG" and max(saved.size) >= 1500


def test_scanned_pdf_bill_keeps_the_original_scan_and_reads_like_the_image(tmp_path):
    """Re-rendering a scan resamples it and costs OCR accuracy; the embedded page image is used as-is."""
    page = Image.open(io.BytesIO(INVOICE_PNG)).convert("RGB")
    target = tmp_path / "priya_pt_invoice.png"
    save_upload("pt_invoice", "invoice.pdf", _encode(page, "PDF", resolution=150), target)
    assert Image.open(target).size == page.size
    doc = extract_document(target, "pt_invoice", llm=None, variant="aggressive")
    assert doc.confidence == 1.0 and str(doc.total) == "30000"


def test_born_digital_pdf_bill_is_rendered(tmp_path):
    target = tmp_path / "surgeon_estimate.jpg"
    save_upload("surgeon_estimate", "estimate.pdf", MRI_PDF, target)  # vector text, no embedded scan
    saved = Image.open(target)
    assert saved.format == "JPEG" and min(saved.size) > 1500  # A4 at 200 dpi


def test_phone_photo_is_turned_upright(tmp_path):
    img = Image.new("RGB", (400, 200), "white")
    exif = Image.Exif()
    exif[0x0112] = 6  # camera held sideways: rotate 90° clockwise to view
    target = tmp_path / "surgeon_estimate.jpg"
    save_upload("surgeon_estimate", "photo.jpg", _encode(img, "JPEG", exif=exif), target)
    saved = Image.open(target)
    assert saved.format == "JPEG" and saved.size == (200, 400)


def test_other_image_formats_are_saved_in_the_canonical_format(tmp_path):
    webp = _encode(Image.open(io.BytesIO(INVOICE_PNG)).convert("RGB"), "WEBP")
    save_upload("pt_invoice", "scan.webp", webp, tmp_path / "a.png")
    save_upload("surgeon_estimate", "scan.webp", webp, tmp_path / "b.jpg")
    assert Image.open(tmp_path / "a.png").format == "PNG"
    assert Image.open(tmp_path / "b.jpg").format == "JPEG"


def test_very_large_photo_is_scaled_down(tmp_path):
    big = _encode(Image.new("RGB", (6000, 4500), "white"), "JPEG")
    save_upload("surgeon_estimate", "big.jpg", big, tmp_path / "s.jpg")
    assert max(Image.open(tmp_path / "s.jpg").size) == 3000


def test_every_document_slot_accepts_images_and_pdf():
    for kind in ("pt_invoice", "mri_report", "surgeon_estimate"):
        assert {"png", "jpg", "jpeg", "webp", "pdf"} <= set(ACCEPTED[kind])


@pytest.mark.parametrize("data", [
    "Priya’s bills, please help".encode("utf-8-sig"),
    "Priya’s bills, please help".encode("utf-16"),
    "Priya’s bills, please help".encode("cp1252"),
])
def test_transcripts_in_any_common_encoding_are_decoded(data):
    assert decode_text(data) == "Priya’s bills, please help"


def test_selected_goals_are_added_only_when_the_request_misses_them():
    text = "My knee surgery is next month."
    full = request_with_goals(text, ["primacy", "oop_estimate", "preauth_letters"])
    assert full.startswith(text)
    assert set(parse_query_rules(full).goals) == {"primacy_surgery", "primacy_pt", "oop_estimate", "preauth_letters"}
    brief = (INPUTS / "user_query.txt").read_text(encoding="utf-8")
    assert request_with_goals(brief, ["primacy", "oop_estimate", "preauth_letters"]) == brief.strip()
    assert request_with_goals(text, []) == text


def test_voice_note_is_transcribed_by_gemini():
    seen = {}

    def generate_content(model, contents, config=None):
        seen.update(model=model, mime=contents[0].inline_data.mime_type, size=len(contents[0].inline_data.data))
        return SimpleNamespace(text="  Hi DuCO-Agent, I need knee surgery.  ")

    client = GeminiClient(api_key="test", model="m-flash", tts_model="m-tts")
    client._client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    assert client.transcribe(b"RIFF....WAVE", "audio/wav") == "Hi DuCO-Agent, I need knee surgery."
    assert seen == {"model": "m-flash", "mime": "audio/wav", "size": 12}


def test_sample_inputs_pass_the_upload_checks():
    for kind, name in (("pt_invoice", "priya_pt_invoice.png"), ("mri_report", "aarav_mri_report.pdf"),
                       ("surgeon_estimate", "surgeon_estimate.jpg")):
        assert check_upload(kind, name, Path(INPUTS / name).read_bytes()).level == "ready", name


def test_gemini_text_never_contains_em_dashes():
    def generate_content(model, contents, config=None):
        return SimpleNamespace(text="The ACL is torn \u2014 surgery is needed\u2014soon.")

    client = GeminiClient(api_key="test", model="m-flash", tts_model="m-tts")
    client._client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    assert client.generate_text("rewrite") == "The ACL is torn, surgery is needed, soon."
    assert "\u2014" not in client.transcribe(b"RIFF", "audio/wav")
