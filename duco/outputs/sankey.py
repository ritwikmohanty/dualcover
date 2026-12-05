"""Cost-flow Sankey: each bill → who pays it (primary plan, secondary plan, family)."""

from __future__ import annotations

from pathlib import Path

import plotly.graph_objects as go

from duco.models import inr

PLAN_COLOR = {"A": "#2563eb", "B": "#0d9488"}
FAMILY_COLOR = "#e11d48"
CLAIM_COLOR = "#475569"


def _rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{alpha})"


def build_figure(state) -> go.Figure:
    labels, colors, index, xs, ys = [], [], {}, [], []
    # Fixed layout: bills on the left (surgery above physio), payers on the right (B, A, family) to limit crossings.
    position = {"CLM-SX-AARAV": (0.001, 0.38), "CLM-PT-PRIYA": (0.001, 0.93), "plan-B": (0.999, 0.30),
                "plan-A": (0.999, 0.76), "family": (0.999, 0.985)}

    def node(key: str, label: str, color: str) -> int:
        if key not in index:
            index[key] = len(labels)
            labels.append(label)
            colors.append(color)
            x, y = position.get(key, (0.5, 0.5))
            xs.append(x)
            ys.append(y)
        return index[key]

    names = {pol.plan_id: pol.insurer_name for pol in state.policies.values()}
    src, tgt, val, lcol, hover = [], [], [], [], []
    for r in state.results:
        who = "Aarav — knee surgery" if r.kind == "surgery" else "Priya — physiotherapy"
        c = node(r.claim_id, f"{who}<br>{inr(r.billed)}", CLAIM_COLOR)
        for pay in filter(None, [r.primary, r.secondary]):
            if pay.paid <= 0:
                continue
            p = node(f"plan-{pay.plan_id}", names.get(pay.plan_id, f"Plan {pay.plan_id}"), PLAN_COLOR[pay.plan_id])
            src.append(c)
            tgt.append(p)
            val.append(float(pay.paid))
            lcol.append(_rgba(PLAN_COLOR[pay.plan_id], 0.45))
            hover.append(f"Plan {pay.plan_id} pays {inr(pay.paid)} as {pay.role}")
        if r.patient_pays > 0:
            f = node("family", "Family pays (out of pocket)", FAMILY_COLOR)
            src.append(c)
            tgt.append(f)
            val.append(float(r.patient_pays))
            lcol.append(_rgba(FAMILY_COLOR, 0.5))
            hover.append(f"{r.patient.title()} pays {inr(r.patient_pays)}")

    # Append totals to the payer node labels.
    totals: dict[int, float] = {}
    for t, v in zip(tgt, val, strict=True):
        totals[t] = totals.get(t, 0) + v
    labels = [f"{lab}<br>{inr(int(totals[i]))}" if i in totals else lab for i, lab in enumerate(labels)]

    fig = go.Figure(go.Sankey(
        arrangement="fixed",
        node=dict(label=labels, color=colors, x=xs, y=ys, pad=28, thickness=22, line=dict(color="white", width=1),
                  hovertemplate="%{label}<extra></extra>"),
        link=dict(source=src, target=tgt, value=val, color=lcol, customdata=hover,
                  hovertemplate="%{customdata}<extra></extra>"),
    ))
    fig.update_layout(
        title=dict(text=(f"Who pays what — family out-of-pocket <b>{inr(state.family_oop)}</b> "
                         f"(vs {inr(state.baseline)} without coordinating benefits)"), x=0.02, font=dict(size=18)),
        font=dict(family="Inter, Helvetica, Arial, sans-serif", size=13, color="#0f172a"),
        paper_bgcolor="white", margin=dict(l=20, r=20, t=70, b=20), height=460,
    )
    return fig


def render_sankey(state, out: Path) -> dict[str, Path | str]:
    out.mkdir(parents=True, exist_ok=True)
    fig = build_figure(state)
    html = out / "cost_flow.html"
    fig.write_html(html, include_plotlyjs="cdn", full_html=True)
    result: dict[str, Path | str] = {"html": html, "div": fig.to_html(include_plotlyjs=False, full_html=False)}
    try:
        png = out / "cost_flow.png"
        fig.write_image(png, width=1200, height=520, scale=2)
        result["png"] = png
    except Exception as exc:  # kaleido/Chrome not available — HTML remains the primary artefact
        first = next((line.strip() for line in str(exc).splitlines() if line.strip()), type(exc).__name__)
        result["png_error"] = first[:160]
    return result
