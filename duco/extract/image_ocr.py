"""Tesseract OCR over a preprocessed image."""

from __future__ import annotations

from pathlib import Path

import pytesseract

from duco.extract.preprocess import Variant, preprocess


def ocr_image(path: Path, variant: Variant = "standard") -> str:
    return pytesseract.image_to_string(preprocess(path, variant), config="--psm 6")
