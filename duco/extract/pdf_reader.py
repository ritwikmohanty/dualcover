"""Text extraction from PDFs: the text layer of born-digital reports, OCR for scans and photographed pages."""

from __future__ import annotations

from pathlib import Path

import pdfplumber
import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_raw
import pytesseract
from PIL import Image

MIN_TEXT_WORDS = 20  # fewer words than this in the text layer means the PDF is a scan
OCR_DPI = 300
SCAN_COVERAGE = 0.5  # an embedded image covering at least half the page is the scan itself


def pdf_text(path: Path) -> str:
    with pdfplumber.open(path) as pdf:
        return "\n".join(page.extract_text() or "" for page in pdf.pages)


def _scan_image(page: pdfium.PdfPage) -> Image.Image | None:
    """The page's own scanned image, when the page is exactly that: one unrotated image covering the page."""
    images = list(page.get_objects(filter=[pdfium_raw.FPDF_PAGEOBJ_IMAGE], max_depth=1))
    if len(images) != 1 or page.get_rotation() != 0:
        return None
    left, bottom, right, top = images[0].get_bounds()
    width, height = page.get_size()
    if (right - left) * (top - bottom) < SCAN_COVERAGE * width * height:
        return None
    try:
        return images[0].get_bitmap(render=False).to_pil().convert("RGB")
    except pdfium.PdfiumError:
        return None


def page_images(source: Path | bytes, dpi: int = OCR_DPI, pages: int | None = None) -> tuple[list[Image.Image], int]:
    """Page images for OCR or vision, plus the page count.

    A scanned page keeps its original pixels; resampling a scan (rendering it at another resolution) blurs small print
    and measurably lowers OCR confidence. Any other page is rendered at ``dpi``.
    """
    pdf = pdfium.PdfDocument(str(source) if isinstance(source, Path) else source)
    try:
        count = len(pdf)
        out = []
        for i in range(count if pages is None else min(pages, count)):
            page = pdf[i]
            out.append(_scan_image(page) or page.render(scale=dpi / 72).to_pil().convert("RGB"))
        return out, count
    finally:
        pdf.close()


def pdf_ocr(path: Path) -> str:
    """Read every page of a scanned PDF with Tesseract."""
    pages, _ = page_images(Path(path))
    return "\n".join(pytesseract.image_to_string(page.convert("L"), config="--psm 6") for page in pages)


def read_pdf(path: Path) -> tuple[str, str]:
    """Return the report's text and how it was read: ``"pdf"`` (text layer) or ``"ocr"`` (scanned pages)."""
    text = pdf_text(path)
    if len(text.split()) >= MIN_TEXT_WORDS:
        return text, "pdf"
    return pdf_ocr(path), "ocr"
