"""Single self-contained HTML report bundling every output."""

from __future__ import annotations

import base64
import io
from datetime import datetime
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape
from PIL import Image
from plotly.offline import get_plotlyjs_version

from duco.agent.state import DOC_FILES
from duco.models import inr
from duco.outputs.breakdown import KIND_LABEL

TEMPLATES = Path(__file__).parent / "templates"


def _thumb(path: Path) -> str | None:
    if path.suffix.lower() not in {".png", ".jpg", ".jpeg"} or not path.exists():
        return None
    img = Image.open(path).convert("RGB")
    img.thumbnail((640, 640))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=78)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def render_report(state, out: Path, sankey_div: str, letters: list[dict], audio: dict, first_findings) -> Path:
    env = Environment(loader=FileSystemLoader(TEMPLATES), autoescape=select_autoescape(["html", "j2"]))
    env.globals["inr"] = inr
    docs = []
    for kind, fname in DOC_FILES.items():
        d = state.documents.get(kind)
        if not d:
            continue
        summary = ("; ".join(d.findings) if kind == "mri_report"
                   else ", ".join(f"{li.description} ({li.cpt}) {inr(li.amount)}" for li in d.line_items))
        docs.append({"name": fname, "source": d.source, "confidence": d.confidence, "summary": summary,
                     "thumb": _thumb(Path(state.inputs_dir) / fname)})
    billed = sum(r.billed for r in state.results)
    html = env.get_template("report.html.j2").render(
        plotlyjs_version=get_plotlyjs_version(), generated=datetime.now().strftime("%d %b %Y %H:%M"),
        mode=state.mode, family_oop=state.family_oop,
        insurers_pay=billed - state.family_oop, billed=billed, baseline=state.baseline,
        savings=state.baseline - state.family_oop,
        risk_from=state.risk_history[0] if state.risk_history else 0,
        risk_to=state.risk_history[-1] if state.risk_history else 0, rounds=state.preflight_rounds,
        sankey_div=sankey_div, results=state.results, labels=KIND_LABEL,
        citation=state.results[0].citation if state.results else "",
        letters=[{**item, "pdf_name": Path(item["pdf"]).name} for item in letters],
        audio={k: Path(v).name for k, v in audio.get("audio", {}).items()},
        transcripts={k: Path(v).read_text(encoding="utf-8") for k, v in audio.get("transcripts", {}).items()},
        first_findings=first_findings, docs=docs, trace=state.trace,
    )
    path = out / "report.html"
    path.write_text(html, encoding="utf-8")
    return path
