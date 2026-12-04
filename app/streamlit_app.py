"""DuCO-Agent web app — upload a family's medical documents, run the agent, review every output.

Launch with ``make ui``. Design: light editorial layout (serif headlines, thin rules, mono labels, one blue accent).
"""

from __future__ import annotations

import io
import os
import shutil
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from PIL import Image

from duco.agent import MissingInputError, run
from duco.agent.state import DOC_FILES, QUERY_FILE
from duco.agent.trace import TraceEvent
from duco.llm.gemini import LLMUnavailable
from duco.models import inr
from duco.outputs import build_figure
from duco.outputs.breakdown import KIND_LABEL

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "inputs"
OUT_ROOT = Path(os.getenv("DUCO_UI_OUT_DIR", ROOT / "outputs" / "ui-run"))
load_dotenv(ROOT / ".env")

KIND_ICON = {"start": "▸", "tool": "·", "decision": "✓", "retry": "↻", "fallback": "↪", "loop": "⟲",
             "warning": "!", "end": " "}
PURPOSE = {"preauth_surgery": "Pre-authorization · knee surgery", "retro_auth_pt": "Retrospective authorization · PT",
           "secondary_claim_pt": "Secondary claim · physiotherapy"}

# What the agent can read — shown to the user and used to configure each upload slot.
SLOTS = [
    {"kind": "pt_invoice", "n": "01", "title": "Physiotherapy invoice", "types": ["png", "jpg", "jpeg", "webp"],
     "fmt": "PNG", "accepts": "Image · PNG, JPG, WEBP",
     "hint": "Scanned or photographed. Creased paper, missing codes and handwritten notes are fine."},
    {"kind": "mri_report", "n": "02", "title": "MRI / radiology report", "types": ["pdf"], "fmt": "PDF",
     "accepts": "PDF with a text layer", "hint": "Findings and impression are coded to ICD-10 automatically."},
    {"kind": "surgeon_estimate", "n": "03", "title": "Surgeon's cost estimate", "types": ["png", "jpg", "jpeg", "webp"],
     "fmt": "JPEG", "accepts": "Image · PNG, JPG, WEBP", "hint": "A phone photo is enough. CPT codes and amounts are read off."},
]

st.set_page_config(page_title="DuCO-Agent — coordination of benefits", page_icon="✳", layout="wide",
                   initial_sidebar_state="collapsed")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');
:root { --ink:#111111; --muted:#5f5f5f; --rule:#e4e4e1; --paper:#ffffff; --bg:#fafaf8; --blue:#2b5bd7; --blue-ink:#1d43a8; }
html, body, [data-testid="stAppViewContainer"] { background: var(--bg); }
[data-testid="stAppViewContainer"] *:not([data-testid="stIconMaterial"]):not(.material-symbols-rounded) { font-family: 'Inter', system-ui, sans-serif; }
[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 1180px; padding-top: 1.2rem; border-left: 1px solid var(--rule); border-right: 1px solid var(--rule);
  background: var(--bg); }
h1, h2, h3, h1 *, h2 *, h3 *, .serif { font-family: 'Instrument Serif', Georgia, serif !important; font-weight: 400 !important;
  letter-spacing: -0.01em; color: var(--ink); }
.mono, code, .mono * { font-family: 'JetBrains Mono', ui-monospace, monospace !important; }
.topbar { display:flex; justify-content:space-between; align-items:center; padding: 0.2rem 0 1rem;
  border-bottom: 1px solid var(--rule); margin-bottom: 2.2rem; }
.brand { font-weight:600; font-size:1.15rem; color:var(--ink); }
.brand b { color: var(--blue); font-weight:600; }
.tag { font-family:'JetBrains Mono',monospace !important; font-size:0.72rem; color:var(--muted); text-transform:uppercase;
  letter-spacing:0.08em; }
.hero h1 { font-size: 3.4rem; line-height: 1.05; margin: 0 0 0.9rem; padding: 0; }
.hero p.lead { font-size: 1.12rem; color: var(--ink); max-width: 760px; margin-bottom: 0.4rem; }
.hero p.sub { font-size: 1.02rem; color: var(--muted); max-width: 760px; }
.chip { display:inline-block; border:1px solid var(--rule); background:#f3f3f1; padding:0.45rem 0.8rem;
  font-family:'JetBrains Mono',monospace !important; font-size:0.82rem; color:#333; margin: 0.6rem 0 0.4rem; }
.section { display:flex; align-items:baseline; gap:0.9rem; border-top:1px solid var(--rule); padding-top:1.4rem;
  margin: 2.4rem 0 1rem; }
.section .num { font-family:'JetBrains Mono',monospace !important; font-size:0.75rem; color:var(--blue); }
.section h2 { font-size: 2rem; margin: 0; padding: 0; }
.card { background: var(--paper); border:1px solid var(--rule); padding: 1.1rem 1.2rem; margin-bottom: 0.6rem; }
.card .label { font-family:'JetBrains Mono',monospace !important; font-size:0.7rem; color:var(--muted);
  text-transform:uppercase; letter-spacing:0.08em; }
.card .title { font-size:1.02rem; font-weight:600; color:var(--ink); margin: 0.25rem 0 0.2rem; }
.card .hint { font-size:0.86rem; color:var(--muted); margin-top:0.35rem; }
.metric { background:var(--paper); border:1px solid var(--rule); padding:1.1rem 1.2rem; }
.metric .v { font-family:'Instrument Serif',Georgia,serif !important; font-size:2.6rem; line-height:1.1; color:var(--ink); }
.metric .v.accent { color: var(--blue); }
.metric .d { font-size:0.85rem; color:var(--muted); }
.summary { background:var(--paper); border:1px solid var(--rule); border-left:3px solid var(--blue); padding:1.2rem 1.4rem;
  font-size:1.02rem; line-height:1.6; margin-top: 1rem; }
.summary ol { margin: 0.4rem 0 0 1.1rem; }
.pill { display:inline-block; font-family:'JetBrains Mono',monospace !important; font-size:0.7rem; padding:0.15rem 0.5rem;
  border:1px solid var(--rule); margin: 0 0.35rem 0.6rem 0; text-transform:uppercase; letter-spacing:0.05em; }
.pill.ok { color:#166534; border-color:#bbe5c8; background:#f0fbf3; }
.pill.hold { color:#92400e; border-color:#f3d9a4; background:#fff8eb; }
.pill.blue { color:var(--blue-ink); border-color:#c9d6f6; background:#f2f5fd; }
.transcript { font-size:1.08rem; line-height:1.7; color:var(--ink); background:var(--paper); border:1px solid var(--rule);
  padding:1.1rem 1.3rem; }
div.stButton > button[kind="primary"], div.stDownloadButton > button[kind="primary"] { background: var(--blue);
  border: 1px solid var(--blue); border-radius: 2px; font-weight: 500; padding: 0.6rem 1.2rem; }
div.stButton > button[kind="primary"]:hover { background: var(--blue-ink); border-color: var(--blue-ink); }
div.stButton > button, div.stDownloadButton > button { border-radius: 2px; }
[data-testid="stFileUploaderDropzone"] { border-radius: 2px; background:#fbfbfa; border:1px dashed #cfcfcb; }
[data-baseweb="tab-highlight"] { background-color: var(--blue) !important; }
.stTextArea textarea, .stTextInput input { border-radius: 2px !important; }
[data-testid="stExpander"] details { border-radius: 2px; background: var(--paper); }
[data-testid="stImage"] img { max-height: 240px; object-fit: cover; object-position: top; border:1px solid var(--rule); }
.foot { border-top:1px solid var(--rule); margin-top:3rem; padding-top:1rem; color:var(--muted); font-size:0.82rem; }
</style>
""", unsafe_allow_html=True)


def section(num: str, title: str) -> None:
    st.markdown(f'<div class="section"><span class="num">{num}</span><h2>{title}</h2></div>', unsafe_allow_html=True)


def has_key() -> bool:
    return bool(os.getenv("GEMINI_API_KEY", "").strip())


# ------------------------------------------------------------------ header + hero
st.markdown(f"""
<div class="topbar"><div class="brand">✳ duco<b>-agent</b></div>
<div class="tag">Coordination of benefits · {'Gemini connected' if has_key() else 'offline mode'}</div></div>
<div class="hero">
<h1>Two policies. One family.<br><i>No surprise bills.</i></h1>
<p class="lead">DuCO-Agent reads your medical bills, scans and reports, asks both insurers what you are covered for,
works out which plan pays first and exactly what you owe — then writes the pre-authorization letters for you.</p>
<p class="sub">Every rupee is computed by deterministic, tested rules. The AI reads and writes; it never does the maths.</p>
<span class="chip">&gt; duco run --inputs inputs --mode auto</span>
</div>""", unsafe_allow_html=True)

# ------------------------------------------------------------------ 01 inputs
section("01", "Your documents")
source = st.segmented_control("Documents", ["Use the sample case", "Upload my own"], default="Use the sample case",
                              key="source", label_visibility="collapsed") or "Use the sample case"
use_sample = source == "Use the sample case"
if use_sample:
    st.caption("Sample case: Priya and Aarav Sen — a crumpled physiotherapy invoice, an MRI report PDF, a phone photo "
               "of the surgeon's estimate and their written request.")

uploads: dict[str, object] = {}
cols = st.columns(3, gap="medium")
for col, slot in zip(cols, SLOTS, strict=True):
    with col:
        st.markdown(f'<div class="card"><div class="label">{slot["n"]} · {slot["accepts"]}</div>'
                    f'<div class="title">{slot["title"]}</div><div class="hint">{slot["hint"]}</div></div>',
                    unsafe_allow_html=True)
        if use_sample:
            sample = SAMPLE / DOC_FILES[slot["kind"]]
            if slot["kind"] == "mri_report":
                st.markdown(f"📄 `{sample.name}` · {sample.stat().st_size // 1024} KB · 6 findings, right knee")
            else:
                st.image(str(sample), width="stretch")
        else:
            uploads[slot["kind"]] = st.file_uploader(slot["title"], type=slot["types"], key=f"up-{slot['kind']}",
                                                     label_visibility="collapsed")

st.markdown('<div class="card" style="margin-top:1rem"><div class="label">04 · Text — type it, or upload a .txt '
            'transcript</div><div class="title">What do you need help with?</div><div class="hint">Plain language is '
            'fine. Say who is being treated and what you want: who pays first, what you owe, letters.</div></div>',
            unsafe_allow_html=True)
default_query = (SAMPLE / QUERY_FILE).read_text(encoding="utf-8") if use_sample else ""
q1, q2 = st.columns([3, 1], gap="medium")
with q2:
    query_file = st.file_uploader("Transcript (.txt)", type=["txt"], key="up-query")
with q1:
    if query_file is not None:
        default_query = query_file.getvalue().decode("utf-8", errors="replace")
    query = st.text_area("Your request", value=default_query, height=130, key=f"query-{source}-{bool(query_file)}",
                         placeholder="e.g. I need knee surgery and my wife has physiotherapy bills. We each have an "
                                     "employer plan and are dependents on each other's plan. Who pays first and what "
                                     "do we owe?", label_visibility="collapsed")

with st.expander("What DuCO-Agent can read"):
    st.markdown("""
| Input | Formats | What is extracted |
|---|---|---|
| Bills and invoices | PNG, JPG, WEBP images — scans or phone photos | Patient, provider, dates, line items, units, amounts; CPT codes inferred when missing; handwritten notes |
| Clinical reports | PDF with a text layer | Findings, impression, laterality → ICD-10 codes |
| Cost estimates | PNG, JPG, WEBP images | CPT codes, amounts, planned date, surgeon |
| Your request | Typed text or a `.txt` transcript | Goals: who pays first, out-of-pocket, which letters to write |
| Insurance cover | Fetched live from both insurers' APIs | Enrolment role, deductible, coinsurance, caps, family floater, year-to-date usage |

With a Gemini key, images are read by Gemini vision; without one, OpenCV cleans the image and Tesseract OCR reads it.
Low-confidence reads are retried with stronger cleanup, and anything still unclear stops for human review.""")

e1, e2, e3 = st.columns([1.2, 1.6, 1.2], gap="medium")
with e1:
    engine = st.selectbox("AI engine", ["auto", "offline", "online"], key="engine",
                          format_func={"auto": "Auto — Gemini if a key is set", "offline": "Offline — local OCR only",
                                       "online": "Online — Gemini required"}.get)
with e2:
    st.markdown(f"<div style='padding-top:2.1rem' class='tag'>Gemini key: "
                f"{'connected' if has_key() else 'not set — runs fully offline'}</div>", unsafe_allow_html=True)
with e3:
    st.markdown("<div style='height:1.75rem'></div>", unsafe_allow_html=True)
    go = st.button("Coordinate benefits ↗", type="primary", key="run", width="stretch")


def stage_inputs() -> Path | None:
    """Write the chosen documents to a fresh folder under the canonical names the agent expects."""
    folder = OUT_ROOT.parent / "ui-inputs" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    folder.mkdir(parents=True, exist_ok=True)
    missing = []
    for slot in SLOTS:
        target = folder / DOC_FILES[slot["kind"]]
        if use_sample:
            shutil.copy(SAMPLE / target.name, target)
            continue
        up = uploads.get(slot["kind"])
        if up is None:
            missing.append(slot["title"])
            continue
        if slot["fmt"] == "PDF":
            target.write_bytes(up.getvalue())
        else:  # normalise any accepted image format to the type the extractor and Gemini expect
            Image.open(io.BytesIO(up.getvalue())).convert("RGB").save(target, slot["fmt"])
    if not query.strip():
        missing.append("your request")
    if missing:
        st.error("Please add: " + ", ".join(missing) + ".")
        return None
    (folder / QUERY_FILE).write_text(query.strip(), encoding="utf-8")
    return folder


if go:
    folder = stage_inputs()
    if folder is not None:
        with st.status("DuCO-Agent is working…", expanded=True) as box:
            def on_event(ev: TraceEvent) -> None:
                if ev.kind != "end":
                    box.markdown(f"<span style='font-size:0.85rem'>{KIND_ICON[ev.kind]} <b>{ev.node}</b> — "
                                 f"{ev.message}</span>", unsafe_allow_html=True)
            try:
                # One output folder per run, so visitors of a shared deployment never overwrite each other's files.
                state = run(folder, OUT_ROOT / folder.name, mode=engine, on_event=on_event)
            except (MissingInputError, LLMUnavailable, OSError, ValueError) as exc:
                box.update(label=f"Could not run: {exc}", state="error")
                st.stop()
            label = {"done": "Done — all goals met", "incomplete": "Finished with unmet goals",
                     "needs_human_review": "Stopped for human review"}[state.status]
            box.update(label=label, state="complete" if state.status == "done" else "error", expanded=False)
        st.session_state["duco_state"] = state

state = st.session_state.get("duco_state")
if state is None:
    st.markdown('<div class="foot">Fictitious people, providers and policies. Decision support only.</div>',
                unsafe_allow_html=True)
    st.stop()

if state.status == "needs_human_review":
    section("02", "Needs a human")
    st.error("The agent stopped instead of guessing. Please check:")
    for r in state.review_reasons:
        st.markdown(f"- {r}")
    st.stop()

# ------------------------------------------------------------------ 02 outcome
section("02", "What you will pay")
billed = sum(r.billed for r in state.results)
risk0, risk1 = state.risk_history[0], state.risk_history[-1]
for col, (label, value, detail, accent) in zip(st.columns(4, gap="small"), [
    ("Family pays", inr(state.family_oop), f"of {inr(billed)} billed", True),
    ("Insurers pay", inr(billed - state.family_oop), "across both plans", False),
    ("Saved by coordinating", inr(state.baseline - state.family_oop), f"vs {inr(state.baseline)} using one plan", False),
    ("Claim-denial risk", f"{risk1}/100", f"down from {risk0}/100 after the agent's fixes", False),
], strict=True):
    col.markdown(f'<div class="metric"><div class="tag">{label}</div><div class="v{" accent" if accent else ""}">'
                 f'{value}</div><div class="d">{detail}</div></div>', unsafe_allow_html=True)

names = {pol.plan_id: pol.insurer_name for pol in state.policies.values()}
lines = []
for r in state.results:
    who = r.patient.title()
    sec = f", then <b>{names[r.secondary.plan_id]}</b> pays {inr(r.secondary.paid)}" if r.secondary else ""
    lines.append(f"<li><b>{who}</b> — {KIND_LABEL[r.kind].split(' (')[0]} ({inr(r.billed)}): "
                 f"<b>{names[r.primary.plan_id]}</b> pays first, {inr(r.primary.paid)}{sec}. "
                 f"{who} pays <b>{inr(r.patient_pays)}</b>.</li>")
steps = []
for p in state.packets:
    if p.submitted_ref:
        steps.append(f"<li>{PURPOSE.get(p.purpose, p.purpose)} sent to {p.insurer_name} — reference "
                     f"<code>{p.submitted_ref}</code>.</li>")
    else:
        steps.append(f"<li>{PURPOSE.get(p.purpose, p.purpose)} to {p.insurer_name} is <b>on hold</b>: "
                     f"{p.hold_reason}</li>")
st.markdown(f'<div class="summary"><div class="tag">In plain words</div><ol>{"".join(lines)}</ol>'
            f'<div class="tag" style="margin-top:0.9rem">What happens next</div><ol>{"".join(steps)}</ol></div>',
            unsafe_allow_html=True)

st.markdown("<div style='height:0.8rem'></div>", unsafe_allow_html=True)
d1, d2, _ = st.columns([1, 1, 2])
report = Path(state.outputs.get("report", "") or "")
if report.is_file():
    d1.download_button("Download full report ↓", report.read_bytes(), file_name="duco_report.html", mime="text/html",
                       type="primary", width="stretch")
bd = Path(state.out_dir) / "breakdown.md"
if bd.is_file():
    d2.download_button("Calculation (.md) ↓", bd.read_bytes(), file_name="breakdown.md", width="stretch")

# ------------------------------------------------------------------ 03 outputs
section("03", "Outputs")
tabs = st.tabs(["Cost flow", "Pre-auth letters", "Audio briefing", "Calculation", "Claim check", "Agent trace",
                "Documents read"])

with tabs[0]:
    st.plotly_chart(build_figure(state), width="stretch")
    st.caption("Each band is money. Left: the two bills. Right: who pays them. " + state.results[0].citation)

with tabs[1]:
    by_id = {p.packet_id: p for p in state.packets}
    for pdf in map(Path, state.outputs.get("letters", [])):
        pid = pdf.stem.removeprefix("letter_")
        p = by_id.get(pid)
        status = (f'<span class="pill ok">Submitted · {p.submitted_ref}</span>' if p and p.submitted_ref
                  else '<span class="pill hold">Held until primary settles</span>')
        head = f"{p.insurer_name} — {PURPOSE.get(p.purpose, p.purpose)}" if p else pid
        with st.expander(head, expanded=pid == "PA-B-SURGERY"):
            st.markdown(f'<span class="pill blue">{p.role if p else ""}</span>{status}<span class="pill">{pid}</span>',
                        unsafe_allow_html=True)
            st.download_button("Download PDF ↓", pdf.read_bytes(), file_name=pdf.name,
                               mime="application/pdf", key=f"dl-{pid}")
            with st.container(border=True):
                st.markdown(pdf.with_suffix(".md").read_text(encoding="utf-8"))

with tabs[2]:
    st.markdown("A one-minute briefing a patient can simply listen to — what each of you pays, and what to do next.")
    for col, lang, label in zip(st.columns(2, gap="large"), ("en", "hi"), ("English", "हिन्दी · Hindi"), strict=True):
        with col:
            st.markdown(f"<h3 style='font-size:1.6rem'>{label}</h3>", unsafe_allow_html=True)
            audio = state.outputs.get(f"audio_{lang}")
            if audio:
                st.audio(str(audio))
            else:
                st.caption("No speech engine available — transcript only.")
            txt = Path(state.out_dir) / f"briefing_{lang}.txt"
            if txt.is_file():
                st.markdown(f'<div class="transcript">{txt.read_text(encoding="utf-8")}</div>', unsafe_allow_html=True)

with tabs[3]:
    st.dataframe(pd.DataFrame([{"Bill": KIND_LABEL[r.kind], "Billed": inr(r.billed),
                                "Primary": f"Plan {r.primary.plan_id}: {inr(r.primary.paid)}",
                                "Secondary": f"Plan {r.secondary.plan_id}: {inr(r.secondary.paid)}" if r.secondary else "—",
                                "You pay": inr(r.patient_pays)} for r in state.results]), hide_index=True, width="stretch")
    for col, r in zip(st.columns(len(state.results), gap="large"), state.results, strict=True):
        with col:
            st.markdown(f"<h3 style='font-size:1.5rem'>{KIND_LABEL[r.kind]}</h3>", unsafe_allow_html=True)
            for pay in filter(None, [r.primary, r.secondary]):
                st.markdown(f"**Plan {pay.plan_id} — {pay.role}**")
                st.markdown("\n".join(f"{i}. {s}" for i, s in enumerate(pay.steps, 1)))
            st.success(f"Check: {inr(r.primary.paid)} + {inr(r.secondary.paid if r.secondary else 0)} + "
                       f"{inr(r.patient_pays)} = {inr(r.billed)}")

with tabs[4]:
    c1, c2 = st.columns([1, 3], gap="large")
    c1.markdown(f'<div class="metric"><div class="tag">Denial risk</div><div class="v">{risk0} → '
                f'<span style="color:var(--blue)">{risk1}</span></div><div class="d">{state.preflight_rounds} audit '
                f'rounds</div></div>', unsafe_allow_html=True)
    c2.markdown("**What an insurer would have rejected in the first drafts — and the fix applied**")
    c2.dataframe(pd.DataFrame([{"Severity": f.severity, "Packet": f.packet_id, "Issue": f.message, "Fix": f.fix}
                               for f in state.initial_findings]), hide_index=True, width="stretch")
    st.markdown("**Claim packets**")
    st.dataframe(pd.DataFrame([{"Packet": p.packet_id, "Insurer": p.insurer_name, "Role": p.role,
                                "Purpose": p.purpose,
                                "Status": "Submitted" if p.submitted_ref else f"Held — {p.hold_reason or 'not submitted'}",
                                "Reference": p.submitted_ref or "—",
                                "Revisions": " · ".join(p.revisions)} for p in state.packets]),
                 hide_index=True, width="stretch")

with tabs[5]:
    st.markdown(" → ".join(f"`{e.node}`" for e in state.trace if e.kind == "start"))
    counts = {k: sum(e.kind == k for e in state.trace) for k in ("loop", "retry", "fallback")}
    st.caption(f"{len(state.trace)} events · {counts['loop']} self-correction loops · {counts['retry']} API retries · "
               f"{counts['fallback']} fallbacks · goals: "
               + ", ".join(f"{g} {'✓' if ok else '✗'}" for g, ok in state.goals_met.items()))
    st.dataframe(pd.DataFrame([{"": KIND_ICON[e.kind], "Step": e.node, "Event": e.kind, "Detail": e.message}
                               for e in state.trace if e.kind != "end"]), hide_index=True, width="stretch", height=520)

with tabs[6]:
    inputs = Path(state.inputs_dir)
    for kind, doc in state.documents.items():
        with st.expander(f"{kind.replace('_', ' ').title()} — read via {doc.source}, confidence {doc.confidence:.2f}",
                         expanded=kind == "pt_invoice"):
            left, right = st.columns([1, 2], gap="large")
            src = inputs / DOC_FILES[kind]
            if src.suffix.lower() in {".png", ".jpg", ".jpeg"}:
                left.image(str(src), width="stretch")
            else:
                left.markdown("\n".join(f"- {f}" for f in doc.findings) or "—")
            right.json(doc.model_dump(mode="json", exclude={"raw_text"}), expanded=1)
    st.markdown("**Your request**")
    st.info(state.query_text)

st.markdown('<div class="foot">Fictitious people, providers and policies. Decision support only — amounts follow the '
            'mock policy terms. Money maths is deterministic Python; the AI never computes amounts.</div>',
            unsafe_allow_html=True)
