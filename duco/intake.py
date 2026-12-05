"""Upload intake: check every file before a run, then save it in the form the extractors read.

The web app accepts what people actually have — a phone photo (any orientation, HEIC from an iPhone), a scan, a
PDF bill, a scanned or born-digital report, a typed request, a ``.txt`` transcript in any common encoding, or a
voice note. Problems are reported in plain words before the agent starts, never discovered half-way through a run.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import pdfplumber
import pypdfium2 as pdfium
from PIL import Image, ImageOps, UnidentifiedImageError

from duco.extract.pdf_reader import MIN_TEXT_WORDS, page_images
from duco.extract.transcript import parse_query_rules
from duco.models import DocKind

try:  # iPhone photos arrive as HEIC; support them whenever the decoder is installed
    from pillow_heif import register_heif_opener

    register_heif_opener()
    HEIC_EXTS: list[str] = ["heic", "heif"]
except ImportError:  # pragma: no cover - optional dependency
    HEIC_EXTS = []

IMAGE_EXTS = ["png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff", *HEIC_EXTS]
ACCEPTED: dict[str, list[str]] = {kind: [*IMAGE_EXTS, "pdf"] for kind in ("pt_invoice", "mri_report", "surgeon_estimate")}
CANONICAL_FORMAT = {"pt_invoice": "PNG", "mri_report": "PDF", "surgeon_estimate": "JPEG"}
AUDIO_MIME = {"wav": "audio/wav", "mp3": "audio/mpeg", "m4a": "audio/mp4", "ogg": "audio/ogg", "webm": "audio/webm",
              "aac": "audio/aac", "flac": "audio/flac"}

MIN_LONG_EDGE = 800  # below this the small print on a bill is hard for OCR and vision models alike
MAX_LONG_EDGE = 3000  # bigger photos are scaled down: no gain in accuracy, much slower to read and upload
RENDER_DPI = 200  # PDF bills are rendered to an image at this resolution
PREVIEW_EDGE = 900

GOAL_SENTENCES = {
    "primacy": "Which plan pays first for the knee surgery and for the physiotherapy bills?",
    "oop_estimate": "How much will we have to pay out of our own pocket?",
    "preauth_letters": "Please prepare the pre-authorization letters for both insurers.",
}
GOAL_LABELS = {"primacy": "Who pays first", "oop_estimate": "What we will pay",
               "preauth_letters": "Pre-auth letters"}
_GOAL_CHECKS = {"primacy": {"primacy_surgery", "primacy_pt"}, "oop_estimate": {"oop_estimate"},
                "preauth_letters": {"preauth_letters"}}


@dataclass
class UploadCheck:
    """What the app tells the person about one uploaded file before the run starts."""

    level: Literal["ready", "warn", "error"]
    summary: str
    problems: list[str] = field(default_factory=list)
    preview: Image.Image | None = None


def _ext(filename: str) -> str:
    return Path(filename).suffix.lower().lstrip(".")


def _open_image(data: bytes) -> Image.Image:
    img = Image.open(io.BytesIO(data))
    img.load()
    return ImageOps.exif_transpose(img).convert("RGB")  # phone photos carry their rotation in EXIF


def _pdf_words(data: bytes) -> int:
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        return sum(len((page.extract_text() or "").split()) for page in pdf.pages)


def _thumb(img: Image.Image) -> Image.Image:
    small = img.copy()
    small.thumbnail((PREVIEW_EDGE, PREVIEW_EDGE))
    return small


def _fit(img: Image.Image) -> Image.Image:
    if max(img.size) > MAX_LONG_EDGE:
        img = img.copy()
        img.thumbnail((MAX_LONG_EDGE, MAX_LONG_EDGE), Image.Resampling.LANCZOS)
    return img


def check_upload(kind: DocKind, filename: str, data: bytes) -> UploadCheck:
    """Open the file the way the agent will and report anything that would stop or weaken the run."""
    ext = _ext(filename)
    if ext not in ACCEPTED[kind]:
        return UploadCheck("error", "Unsupported file", [f"“.{ext}” files can't be read here. Use "
                                                         f"{', '.join(e.upper() for e in ACCEPTED[kind])}."])
    if not data:
        return UploadCheck("error", "Empty file", ["The file is empty — try exporting or downloading it again."])
    try:
        if ext == "pdf":
            return _check_pdf(kind, data)
        img = _open_image(data)
    except Image.DecompressionBombError:
        return UploadCheck("error", "Image too large", ["The image is too large to open safely — resize it first."])
    except (UnidentifiedImageError, OSError, ValueError, pdfium.PdfiumError):
        what = "a PDF" if ext == "pdf" else "an image"
        return UploadCheck("error", "Unreadable file", [f"The file could not be opened as {what}. It may be damaged, "
                                                        "password-protected or saved in another format."])
    problems = []
    if max(img.size) < MIN_LONG_EDGE:
        problems.append(f"Low resolution ({img.width}×{img.height} px): small print may not read. A closer, "
                        "sharper photo helps.")
    label = "Photo" if ext in {"jpg", "jpeg", "heic", "heif"} else "Image"
    how = " · read with OCR" if kind == "mri_report" else ""
    return UploadCheck("warn" if problems else "ready", f"{label} · {img.width}×{img.height} px{how}", problems,
                       _thumb(img))


def _check_pdf(kind: DocKind, data: bytes) -> UploadCheck:
    pages, count = page_images(data, dpi=72, pages=1)
    words = _pdf_words(data)
    problems = []
    if kind != "mri_report" and count > 1:
        problems.append(f"This PDF has {count} pages; only page 1 is read. Upload the page with the amounts.")
    if kind == "mri_report":
        layer = f"text layer ({words} words)" if words >= MIN_TEXT_WORDS else "scanned — read with OCR"
    else:
        layer = "page 1 read as an image"
    pages_label = f"{count} page" + ("s" if count != 1 else "")
    return UploadCheck("warn" if problems else "ready", f"PDF · {pages_label} · {layer}", problems, _thumb(pages[0]))


def save_upload(kind: DocKind, filename: str, data: bytes, target: Path) -> None:
    """Write an accepted upload to ``target`` in the format that slot's extractor expects."""
    fmt = CANONICAL_FORMAT[kind]
    is_pdf = _ext(filename) == "pdf"
    if fmt == "PDF":
        if is_pdf:
            target.write_bytes(data)
        else:  # a photographed report becomes an image-only PDF; the reader then falls back to OCR
            _fit(_open_image(data)).save(target, "PDF", resolution=300)
        return
    img = page_images(data, dpi=RENDER_DPI, pages=1)[0][0] if is_pdf else _open_image(data)
    _fit(img).save(target, fmt, **({"quality": 92} if fmt == "JPEG" else {}))


def decode_text(data: bytes) -> str:
    """Decode a transcript saved by any common editor or phone app (UTF-8 with or without BOM, UTF-16, Windows-1252)."""
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16").strip()
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return data.decode(encoding).strip()
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace").strip()


def request_with_goals(text: str, goals: list[str]) -> str:
    """Append a plain sentence for each chosen goal the request does not already ask for."""
    text = text.strip()
    found = set(parse_query_rules(text).goals)
    extra = [GOAL_SENTENCES[g] for g in goals if not _GOAL_CHECKS[g] <= found]
    return " ".join([text, *extra]).strip()
