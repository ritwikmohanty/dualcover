"""Multi-modal document extraction: Gemini vision when available, OCR / PDF text otherwise."""

from __future__ import annotations

from pathlib import Path

from duco.extract.gemini_vision import gemini_extract
from duco.extract.image_ocr import ocr_image
from duco.extract.parsers import parse_estimate_text, parse_invoice_text, parse_mri_text
from duco.extract.pdf_reader import read_pdf
from duco.extract.preprocess import Variant
from duco.extract.transcript import parse_query
from duco.llm.gemini import LLMUnavailable
from duco.models import ClinicalDocument, DocKind

__all__ = ["extract_document", "parse_query"]


def extract_document(path: Path, kind: DocKind, llm=None, variant: Variant = "standard") -> ClinicalDocument:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")
    if kind == "mri_report":
        text, how = read_pdf(path)
        doc = parse_mri_text(text)
        if how == "ocr":
            doc.source = "ocr"
            doc.notes.insert(0, "Scanned report with no text layer: read with OCR")
        return doc

    fallback_note = None
    if llm is not None and variant == "standard":
        try:
            return gemini_extract(llm, path, kind)
        except LLMUnavailable as exc:
            fallback_note = f"Gemini unavailable, fallback to OCR: {exc}"

    text = ocr_image(path, variant)
    doc = parse_invoice_text(text) if kind == "pt_invoice" else parse_estimate_text(text)
    doc.notes.append(f"OCR variant: {variant}")
    if fallback_note:
        doc.notes.insert(0, fallback_note)
    return doc
