"""Multi-modal document extraction: Gemini vision when available, OCR / PDF text otherwise."""

from __future__ import annotations

import json
from pathlib import Path

from duco.extract.gemini_vision import gemini_extract
from duco.extract.image_ocr import ocr_image
from duco.extract.parsers import parse_estimate_text, parse_invoice_text, parse_mri_text
from duco.extract.pdf_reader import read_pdf
from duco.extract.preprocess import Variant
from duco.extract.transcript import parse_query
from duco.llm.gemini import LLMUnavailable
from duco.models import ClinicalDocument, DocKind

__all__ = ["extract_document", "fill_missing", "parse_query"]

# Fields a second reading of the same document may supply when this reading could not make them out.
FILLABLE = {"service_dates": "service dates", "laterality": "laterality", "provider": "provider"}


def _missing(field: str, value, other) -> bool:
    if field == "service_dates":  # also complete a partial list from a fuller reading that agrees with it
        return not value or (set(value) < set(other or []))
    return value in (None, "", [])


def fill_missing(doc: ClinicalDocument, others: list[tuple[str, ClinicalDocument]]) -> ClinicalDocument:
    """Fill fields this reading lacks from other readings of the same document — only when those readings agree.

    A value this reading has is never replaced, and readings that disagree are left for the validator to escalate:
    the agent combines what the document says, it does not guess.
    """
    doc = doc.model_copy(deep=True)
    for field, label in FILLABLE.items():
        found = [(name, getattr(o, field)) for name, o in others if getattr(o, field)]
        candidates = [(name, v) for name, v in found if _missing(field, getattr(doc, field), v)]
        if not candidates:
            continue
        values = {json.dumps(v, default=str, sort_keys=True) for _, v in candidates}
        if len(values) > 1:
            doc.notes.append(f"{label.capitalize()} unread here, and the other readings disagree "
                             f"({'; '.join(f'{n}: {v}' for n, v in candidates)})")
            continue
        name, value = candidates[0]
        setattr(doc, field, list(value) if isinstance(value, list) else value)
        doc.notes.append(f"{label.capitalize()} taken from the {name} read (this read could not make it out)")
    return doc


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

    parse = parse_invoice_text if kind == "pt_invoice" else parse_estimate_text
    doc = parse(ocr_image(path, variant))
    doc.notes.append(f"OCR variant: {variant}")
    if variant != "standard":  # stronger cleanup fixes some fields and can damage others: keep both readings
        doc = fill_missing(doc, [("standard OCR", parse(ocr_image(path, "standard")))])
    if fallback_note:
        doc.notes.insert(0, fallback_note)
    return doc
