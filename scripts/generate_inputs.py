"""Generate the four mock multi-modal inputs described in the assessment brief.

Outputs (written to ``inputs/`` by default):
  1. priya_pt_invoice.png   - scanned, crumpled clinic invoice with handwritten notes (no codes)
  2. aarav_mri_report.pdf   - knee MRI radiology report (clinical text)
  3. surgeon_estimate.jpg   - phone snapshot of the surgeon's billing sheet (CPT codes + amounts)
  4. user_query.txt         - voice-to-text transcript from Aarav

All people, clinics and identifiers are fictitious. The generator is deterministic (fixed seeds).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import HRFlowable, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]

USER_QUERY = (
    "Hi DuCO-Agent, I need to get my knee operated on soon, and Priya has some physical therapy "
    "bills lying around. We have Insurer1 (Plan A) and Insurer2 (Plan B). Can you help us figure "
    "out which plan pays first for my surgery and her bills? How much will we actually have to pay "
    "out of our own pocket? Also, we need the pre-auth letters generated for both insurers so we "
    "don't end up with a claim rejection. Please help!"
)

FONT_DIRS = [Path("/System/Library/Fonts/Supplemental"), Path("/System/Library/Fonts"), Path("/Library/Fonts")]


def _font(names: list[str], size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for name in names:
        for d in FONT_DIRS:
            p = d / name
            if p.exists():
                return ImageFont.truetype(str(p), size)
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def _sans(size: int, bold: bool = False):
    return _font(["Arial Bold.ttf" if bold else "Arial.ttf", "Helvetica.ttc", "DejaVuSans.ttf"], size)


def _hand(size: int):
    return _font(["Bradley Hand Bold.ttf", "Noteworthy.ttc", "Chalkboard.ttc"], size)


# --------------------------------------------------------------------------------------------
# 1. PT invoice (PNG)
# --------------------------------------------------------------------------------------------

PT_SESSION_DATES = [
    "05-10-2026", "08-10-2026", "12-10-2026", "15-10-2026", "19-10-2026", "22-10-2026",
    "29-10-2026", "02-11-2026", "06-11-2026", "12-11-2026", "16-11-2026", "20-11-2026",
]


def invoice_printed_lines() -> list[str]:
    """Every printed string on the invoice (used by tests to prove no codes are present)."""
    return [
        "ACTIVECORE PHYSIOTHERAPY & REHAB CLINIC",
        "Shop 4, Sea Breeze Arcade, Lokhandwala, Andheri (W), Mumbai 400053",
        "Ph: 022-4000 1234   |   GSTIN: 27ABCDE1234F1Z5",
        "TAX INVOICE",
        "Invoice No: ACPR/2026/1187",
        "Invoice Date: 21-11-2026",
        "Patient: Mrs. Priya Sen   Age/Sex: 32/F",
        "Referred by: Dr. Meera Iyer (Ortho)",
        "Complaint: Chronic low back pain",
        "Description",
        "Qty",
        "Rate (Rs.)",
        "Amount (Rs.)",
        "Physical Therapy Evaluation",
        "1",
        "3,000",
        "3,000",
        "Therapeutic Exercise",
        "12",
        "2,250",
        "27,000",
        "TOTAL",
        "Rs. 30,000",
        "Dates of Service: 05-10-2026 to 20-11-2026 (12 sessions)",
        "Amount Paid: Rs. 0      Balance Due: Rs. 30,000",
        "Authorised Signatory",
    ]


def invoice_handwritten_notes() -> list[str]:
    return [
        "Pt seen 12 sessions - chronic LBP, improving",
        "UNPAID - pt will claim insurance",
        "Sessions: 5/10, 8/10, 12/10, 15/10, 19/10, 22/10,",
        "29/10, 2/11, 6/11, 12/11, 16/11, 20/11",
    ]


def _crumple(img: Image.Image, seed: int = 7, strength: float = 6.0) -> Image.Image:
    """Simulate a crumpled, scanned sheet: smooth warp + fold shading + paper grain."""
    rng = np.random.default_rng(seed)
    arr = np.asarray(img.convert("RGB")).astype(np.float32)
    h, w = arr.shape[:2]

    def smooth_field(scale: int, sigma: float) -> np.ndarray:
        small = rng.normal(0, 1, (h // scale + 2, w // scale + 2)).astype(np.float32)
        big = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
        return cv2.GaussianBlur(big, (0, 0), sigma)

    dx = smooth_field(60, 25) * strength
    dy = smooth_field(60, 25) * strength
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    warped = cv2.remap(arr, xs + dx, ys + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    # Fold creases: a few soft dark/light lines.
    shade = np.ones((h, w), np.float32)
    for _ in range(5):
        x0, y0 = rng.integers(0, w), rng.integers(0, h)
        angle = rng.uniform(0, np.pi)
        nx, ny = np.cos(angle), np.sin(angle)
        dist = (xs - x0) * ny - (ys - y0) * nx
        shade -= 0.10 * np.exp(-(dist**2) / (2 * 6.0**2))
        shade += 0.04 * np.tanh(dist / 120.0)
    shade += smooth_field(120, 40) * 0.05
    warped *= shade[..., None]

    grain = rng.normal(0, 6, (h, w, 1)).astype(np.float32)
    warped = np.clip(warped * np.array([1.0, 0.985, 0.95]) + grain, 0, 255).astype(np.uint8)
    out = Image.fromarray(warped).rotate(-1.6, resample=Image.BICUBIC, expand=True, fillcolor=(205, 200, 190))
    return out.filter(ImageFilter.GaussianBlur(0.6))


def make_invoice(path: Path) -> None:
    W, H = 1240, 1754
    img = Image.new("RGB", (W, H), (250, 248, 242))
    d = ImageDraw.Draw(img)
    ink = (25, 25, 30)
    lines = invoice_printed_lines()

    d.rectangle([60, 60, W - 60, 230], outline=(30, 80, 140), width=3)
    d.text((W // 2, 105), lines[0], font=_sans(40, True), fill=(30, 80, 140), anchor="mm")
    d.text((W // 2, 160), lines[1], font=_sans(24), fill=ink, anchor="mm")
    d.text((W // 2, 198), lines[2], font=_sans(22), fill=ink, anchor="mm")
    d.text((W // 2, 280), lines[3], font=_sans(34, True), fill=ink, anchor="mm")

    y = 340
    for text in lines[4:9]:
        d.text((90, y), text, font=_sans(28), fill=ink)
        y += 46

    # Table
    top = 600
    cols = [80, 640, 780, 960, W - 80]
    d.rectangle([cols[0], top, cols[-1], top + 70], fill=(225, 232, 242), outline=ink, width=2)
    for i, head in enumerate(lines[9:13]):
        d.text((cols[i] + 16, top + 20), head, font=_sans(28, True), fill=ink)
    rows = [lines[13:17], lines[17:21]]
    ry = top + 70
    for row in rows:
        d.rectangle([cols[0], ry, cols[-1], ry + 80], outline=ink, width=2)
        for i, cell in enumerate(row):
            d.text((cols[i] + 16, ry + 22), cell, font=_sans(30), fill=ink)
        ry += 80
    for x in cols[1:-1]:
        d.line([x, top, x, ry], fill=ink, width=2)
    d.rectangle([cols[0], ry, cols[-1], ry + 80], outline=ink, width=3)
    d.text((cols[2] + 16, ry + 20), lines[21], font=_sans(32, True), fill=ink)
    d.text((cols[3] + 16, ry + 20), lines[22], font=_sans(32, True), fill=ink)

    d.text((90, ry + 130), lines[23], font=_sans(28), fill=ink)
    d.text((90, ry + 180), lines[24], font=_sans(28, True), fill=ink)
    d.line([W - 420, H - 260, W - 100, H - 260], fill=ink, width=2)
    d.text((W - 400, H - 245), lines[25], font=_sans(24), fill=ink)

    # Handwritten notes in blue ink, slightly rotated.
    notes = invoice_handwritten_notes()
    blue = (20, 45, 150)
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ld = ImageDraw.Draw(layer)
    hy = ry + 270
    for i, note in enumerate(notes):
        ld.text((110 + (i % 2) * 14, hy), note, font=_hand(38), fill=blue + (255,))
        hy += 62
    ld.ellipse([cols[3] - 10, ry + 2, cols[-1] + 10, ry + 82], outline=(200, 30, 30, 255), width=4)
    ld.text((W - 470, H - 330), "S. Patil", font=_hand(46), fill=blue + (255,))
    layer = layer.rotate(1.2, resample=Image.BICUBIC, center=(W // 2, H // 2))
    img.paste(layer, (0, 0), layer)

    _crumple(img).save(path, "PNG", optimize=True)


# --------------------------------------------------------------------------------------------
# 2. MRI report (PDF)
# --------------------------------------------------------------------------------------------


def make_mri_report(path: Path) -> None:
    styles = getSampleStyleSheet()
    h = ParagraphStyle("h", parent=styles["Heading2"], textColor=colors.HexColor("#1f3b63"), spaceAfter=4)
    body = ParagraphStyle("b", parent=styles["BodyText"], fontSize=10.5, leading=14.5)
    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                            topMargin=15 * mm, bottomMargin=15 * mm, title="MRI Right Knee - Aarav Sen")
    story = [
        Paragraph("<b>WESTLINE DIAGNOSTIC IMAGING CENTRE</b>", ParagraphStyle(
            "t", parent=styles["Title"], fontSize=17, textColor=colors.HexColor("#1f3b63"), spaceAfter=2)),
        Paragraph("3T MRI | CT | Digital X-Ray &nbsp;&nbsp;·&nbsp;&nbsp; Linking Road, Bandra (W), Mumbai 400050",
                  ParagraphStyle("s", parent=body, alignment=1, fontSize=9.5)),
        HRFlowable(width="100%", color=colors.HexColor("#1f3b63"), thickness=1.2, spaceBefore=6, spaceAfter=8),
    ]
    meta = Table([
        ["Patient", "Mr. Aarav Sen", "Report No.", "WDIC/MR/26/40912"],
        ["Age / Sex", "34 Y / M", "Exam Date", "24-11-2026"],
        ["Referring Doctor", "Dr. Rohan Kulkarni (Ortho)", "Report Date", "25-11-2026"],
        ["Examination", "MRI RIGHT KNEE (non-contrast)", "Clinical History", "Twisting sports injury, instability"],
    ], colWidths=[30 * mm, 55 * mm, 28 * mm, 61 * mm])
    meta.setStyle(TableStyle([
        ("FONT", (0, 0), (-1, -1), "Helvetica", 9.5),
        ("FONT", (0, 0), (0, -1), "Helvetica-Bold", 9.5),
        ("FONT", (2, 0), (2, -1), "Helvetica-Bold", 9.5),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#9aa8bd")),
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#eef2f8")),
        ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#eef2f8")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story += [meta, Spacer(1, 8)]
    sections = [
        ("Technique", "Multiplanar, multisequence MR imaging of the right knee was performed on a 3T scanner "
         "(PD FS, T1, T2 sequences in sagittal, coronal and axial planes)."),
        ("Findings", "<b>Anterior cruciate ligament:</b> There is complete tear of the anterior cruciate ligament "
         "(ACL) in its mid-substance with non-visualisation of continuous fibres and a lax, wavy distal stump. "
         "Associated anterior tibial translation of 6 mm.<br/>"
         "<b>Posterior cruciate ligament:</b> Intact, buckled appearance secondary to ACL insufficiency.<br/>"
         "<b>Menisci:</b> Oblique linear signal reaching the inferior articular surface of the posterior horn of the "
         "medial meniscus, consistent with a tear. Lateral meniscus is intact.<br/>"
         "<b>Collateral ligaments:</b> Low-grade (grade I) sprain of the medial collateral ligament.<br/>"
         "<b>Bones:</b> Bone marrow contusions in the lateral femoral condyle and posterolateral tibial plateau "
         "(pivot-shift pattern). No fracture.<br/>"
         "<b>Joint:</b> Moderate joint effusion. Articular cartilage preserved. Extensor mechanism intact."),
        ("Impression", "1. Complete tear of the anterior cruciate ligament (ACL), right knee.<br/>"
         "2. Medial meniscus tear (posterior horn), right knee.<br/>"
         "3. Pivot-shift pattern bone contusions; grade I MCL sprain; moderate effusion.<br/>"
         "Findings are suitable for arthroscopic evaluation and ligament reconstruction. Clinical correlation advised."),
    ]
    for title, text in sections:
        story += [Paragraph(title, h), Paragraph(text, body), Spacer(1, 6)]
    story += [
        Spacer(1, 18),
        Paragraph("<b>Dr. Ananya Deshmukh</b>, MD (Radiodiagnosis)<br/>Consultant Radiologist · Reg. No. MMC-2014/03/1182",
                  body),
        Spacer(1, 10),
        Paragraph("<i>This report is a professional opinion based on imaging findings and must be correlated "
                  "clinically.</i>", ParagraphStyle("f", parent=body, fontSize=8.5, textColor=colors.grey)),
    ]
    doc.build(story)


# --------------------------------------------------------------------------------------------
# 3. Surgeon estimate (JPG)
# --------------------------------------------------------------------------------------------


def surgeon_estimate_lines() -> list[tuple[str, str, str]]:
    return [
        ("CPT 29888", "Arthroscopically aided ACL reconstruction", "3,50,000"),
        ("CPT 29881", "Arthroscopy, knee, surgical; with meniscectomy", "1,00,000"),
    ]


def make_surgeon_estimate(path: Path) -> None:
    W, H = 1400, 1000
    sheet = Image.new("RGB", (W, H), (252, 252, 249))
    d = ImageDraw.Draw(sheet)
    ink = (20, 20, 25)
    d.text((W // 2, 60), "KULKARNI SPORTS INJURY & ARTHROSCOPY CENTRE", font=_sans(40, True),
           fill=(120, 20, 30), anchor="mm")
    d.text((W // 2, 110), "Dr. Rohan Kulkarni, MS (Ortho), Fellowship Arthroscopy  |  Khar (W), Mumbai",
           font=_sans(24), fill=ink, anchor="mm")
    d.line([50, 140, W - 50, 140], fill=(120, 20, 30), width=3)
    d.text((W // 2, 185), "SURGICAL COST ESTIMATE", font=_sans(34, True), fill=ink, anchor="mm")
    info = [
        "Patient: Mr. Aarav Sen     Age/Sex: 34/M     UHID: KSI-26-0577",
        "Diagnosis: Right knee - complete ACL tear with medial meniscus tear (MRI 24-11-2026)",
        "Planned procedure date: 18-12-2026     Setting: Day-care / 1 night stay",
    ]
    y = 235
    for line in info:
        d.text((70, y), line, font=_sans(26), fill=ink)
        y += 44
    top = y + 20
    cols = [60, 300, 1070, W - 60]
    d.rectangle([cols[0], top, cols[-1], top + 62], fill=(236, 236, 236), outline=ink, width=2)
    for x, head in zip(cols, ["Code", "Procedure description", "Amount (Rs.)"], strict=False):
        d.text((x + 16, top + 16), head, font=_sans(28, True), fill=ink)
    ry = top + 62
    for code, desc, amt in surgeon_estimate_lines():
        d.rectangle([cols[0], ry, cols[-1], ry + 74], outline=ink, width=2)
        d.text((cols[0] + 16, ry + 20), code, font=_sans(30, True), fill=ink)
        d.text((cols[1] + 16, ry + 20), desc, font=_sans(28), fill=ink)
        d.text((cols[2] + 16, ry + 20), amt, font=_sans(30), fill=ink)
        ry += 74
    for x in cols[1:-1]:
        d.line([x, top, x, ry], fill=ink, width=2)
    d.rectangle([cols[0], ry, cols[-1], ry + 74], outline=ink, width=3)
    d.text((cols[1] + 16, ry + 20), "TOTAL ESTIMATE", font=_sans(30, True), fill=ink)
    d.text((cols[2] + 16, ry + 20), "4,50,000", font=_sans(30, True), fill=ink)
    d.text((70, ry + 110), "Includes surgeon, anaesthesia, OT, implants (graft fixation) and 1 night stay.",
           font=_sans(22), fill=(70, 70, 70))
    d.text((70, ry + 145), "Estimate valid 30 days. Insurance pre-authorisation required before admission.",
           font=_sans(22), fill=(70, 70, 70))
    d.text((W - 330, H - 70), "Dr. R. Kulkarni", font=_hand(40), fill=(20, 40, 140))

    # Phone-photo look: place on a desk, slight perspective, uneven light, JPEG compression.
    canvas_w, canvas_h = 1600, 1200
    sheet_arr = np.asarray(sheet)
    src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    dst = np.float32([[110, 120], [1490, 80], [1520, 1110], [80, 1140]])
    M = cv2.getPerspectiveTransform(src, dst)
    desk = np.full((canvas_h, canvas_w, 3), (92, 74, 60), np.uint8)
    warped = cv2.warpPerspective(sheet_arr, M, (canvas_w, canvas_h), dst=desk, borderMode=cv2.BORDER_TRANSPARENT)
    xs, ys = np.meshgrid(np.linspace(-1, 1, canvas_w), np.linspace(-1, 1, canvas_h))
    light = (1.0 - 0.18 * (xs * 0.6 + ys * 0.8 + 1) / 2)[..., None]
    rng = np.random.default_rng(11)
    noisy = np.clip(warped.astype(np.float32) * light + rng.normal(0, 4, warped.shape), 0, 255).astype(np.uint8)
    Image.fromarray(noisy).filter(ImageFilter.GaussianBlur(0.5)).save(path, "JPEG", quality=70)


# --------------------------------------------------------------------------------------------


def generate_all(out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "pt_invoice": out_dir / "priya_pt_invoice.png",
        "mri_report": out_dir / "aarav_mri_report.pdf",
        "surgeon_estimate": out_dir / "surgeon_estimate.jpg",
        "user_query": out_dir / "user_query.txt",
    }
    make_invoice(paths["pt_invoice"])
    make_mri_report(paths["mri_report"])
    make_surgeon_estimate(paths["surgeon_estimate"])
    paths["user_query"].write_text(USER_QUERY + "\n", encoding="utf-8")
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=ROOT / "inputs")
    args = parser.parse_args()
    for kind, path in generate_all(args.out).items():
        print(f"{kind:17s} -> {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}")


if __name__ == "__main__":
    main()
