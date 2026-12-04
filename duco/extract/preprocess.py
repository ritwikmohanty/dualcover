"""Image clean-up before OCR: grayscale, upscale, denoise, deskew, binarise."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import cv2
import numpy as np

Variant = Literal["standard", "aggressive"]


def _deskew(gray: np.ndarray) -> np.ndarray:
    inv = cv2.bitwise_not(gray)
    thresh = cv2.threshold(inv, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
    coords = np.column_stack(np.where(thresh > 0))
    if len(coords) < 50:
        return gray
    angle = cv2.minAreaRect(coords.astype(np.float32))[-1]
    angle = angle - 90 if angle > 45 else angle
    if abs(angle) < 0.3 or abs(angle) > 10:
        return gray
    h, w = gray.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(gray, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def remove_rules(binary: np.ndarray) -> np.ndarray:
    """Erase long horizontal/vertical table rules from a black-on-white binary image."""
    inv = cv2.bitwise_not(binary)
    h, w = inv.shape
    horiz = cv2.morphologyEx(inv, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(40, w // 25), 1)))
    vert = cv2.morphologyEx(inv, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(40, h // 30))))
    lines = cv2.dilate(cv2.bitwise_or(horiz, vert), cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))
    return cv2.bitwise_not(cv2.bitwise_and(inv, cv2.bitwise_not(lines)))


def preprocess(img_path: Path | str, variant: Variant = "standard") -> np.ndarray:
    img = cv2.imread(str(img_path))
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {img_path}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Flatten uneven lighting / crease shading by dividing by a heavy blur of the page.
    background = cv2.GaussianBlur(gray, (0, 0), 25)
    gray = cv2.divide(gray, background, scale=255)
    if variant == "standard":
        gray = cv2.resize(gray, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
        gray = cv2.fastNlMeansDenoising(gray, h=10)
        gray = _deskew(gray)
        return remove_rules(cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1])
    gray = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    gray = cv2.bilateralFilter(gray, 9, 50, 50)
    gray = _deskew(gray)
    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 41, 15)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    return remove_rules(cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel))
