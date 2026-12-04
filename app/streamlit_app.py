"""DuCO-Agent dashboard — run the agent and explore every output.  Launch with ``make ui``."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from duco.agent import MissingInputError, run
from duco.agent.trace import TraceEvent
from duco.models import inr
from duco.outputs import build_figure
from duco.outputs.breakdown import KIND_LABEL

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
KIND_ICON = {"start": "▶️", "tool": "🔧", "decision": "✅", "retry": "🔁", "fallback": "↪️", "loop": "🔄",
             "warning": "⚠️", "end": "·"}

st.set_page_config(page_title="DuCO-Agent", page_icon="🩺", layout="wide")
st.markdown("""
<style>
  .block-container { padding-top: 1.6rem; }
  div[data-testid="stMetricValue"] { font-variant-numeric: tabular-nums; }
  .small { color:#64748b; font-size:0.9rem; }
</style>""", unsafe_allow_html=True)

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("DuCO-Agent")
    st.caption("Dual-coverage coordination of benefits for Priya & Aarav Sen")
    mode = st.selectbox("Mode", ["auto", "offline", "online"], index=0,
                        help="auto = Gemini when GEMINI_API_KEY is set, otherwise fully offline")
    has_key = bool(os.getenv("GEMINI_API_KEY", "").strip())
    st.markdown(f"Gemini key: {'🟢 configured' if has_key else '⚪ not set (offline OCR + templates)'}")
    inputs_dir = st.text_input("Inputs folder", str(ROOT / "inputs"))
    out_dir = st.text_input("Output folder", str(ROOT / "outputs" / "ui-run"))
    go = st.button("▶ Run DuCO-Agent", type="primary", use_container_width=True)

st.title("🩺 DuCO-Agent")
st.markdown('<span class="small">Agentic, multi-modal coordination of benefits · reads the bills and MRI, asks both '
            "insurers, works out who pays first, red-teams the claims and writes the letters.</span>",
            unsafe_allow_html=True)

# ------------------------------------------------------------------ run
if go:
    events: list[TraceEvent] = []
    with st.status("Agent running…", expanded=True) as status_box:
        def on_event(ev: TraceEvent) -> None:
            events.append(ev)
            if ev.kind != "end":
                status_box.write(f"{KIND_ICON[ev.kind]} **{ev.node}** — {ev.message}")
        try:
            state = run(inputs_dir, out_dir, mode=mode, on_event=on_event)
        except MissingInputError as exc:
            status_box.update(label=str(exc), state="error")
            st.stop()
        label = {"done": "Done — all goals met", "incomplete": "Finished with unmet goals",
                 "needs_human_review": "Stopped for human review"}[state.status]
        status_box.update(label=label, state="complete" if state.status == "done" else "error", expanded=False)
    st.session_state["duco_state"] = state

state = st.session_state.get("duco_state")
if state is None:
    st.info("Press **Run DuCO-Agent** in the sidebar. The run takes ~20 s offline (OCR) and shows every step live.")
    st.stop()

if state.status == "needs_human_review":
    st.error("The agent stopped instead of guessing. Please review:")
    for r in state.review_reasons:
        st.markdown(f"- {r}")
    st.stop()

# ------------------------------------------------------------------ overview metrics
billed = sum(r.billed for r in state.results)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Family pays", inr(state.family_oop))
c2.metric("Insurers pay", inr(billed - state.family_oop), f"of {inr(billed)} billed", delta_color="off")
c3.metric("Saved by coordinating", inr(state.baseline - state.family_oop), f"vs {inr(state.baseline)}")
c4.metric("Claim-denial risk", f"{state.risk_history[-1]}/100", f"{state.risk_history[-1] - state.risk_history[0]}",
          delta_color="inverse")

tabs = st.tabs(["💸 Cost flow", "🧮 Breakdown", "🛡️ Pre-flight", "✉️ Letters", "🔊 Audio", "🧠 Agent trace",
                "📄 Inputs"])

with tabs[0]:
    st.plotly_chart(build_figure(state), use_container_width=True)
    st.caption(state.results[0].citation)

with tabs[1]:
    rows = [{"Bill": KIND_LABEL[r.kind], "Billed": inr(r.billed),
             "Primary": f"Plan {r.primary.plan_id}: {inr(r.primary.paid)}",
             "Secondary": f"Plan {r.secondary.plan_id}: {inr(r.secondary.paid)}" if r.secondary else "—",
             "You pay": inr(r.patient_pays)} for r in state.results]
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    cols = st.columns(len(state.results))
    for col, r in zip(cols, state.results, strict=True):
        with col:
            st.subheader(KIND_LABEL[r.kind])
            for pay in filter(None, [r.primary, r.secondary]):
                st.markdown(f"**Plan {pay.plan_id} — {pay.role}**")
                st.markdown("\n".join(f"{i}. {s}" for i, s in enumerate(pay.steps, 1)))
            st.success(f"Check: {inr(r.primary.paid)} + {inr(r.secondary.paid if r.secondary else 0)} + "
                       f"{inr(r.patient_pays)} = {inr(r.billed)}")

with tabs[2]:
    a, b = st.columns([1, 3])
    a.metric("Risk before", f"{state.risk_history[0]}/100")
    a.metric("Risk after", f"{state.risk_history[-1]}/100")
    a.metric("Audit rounds", state.preflight_rounds)
    b.markdown("**What an insurer would have rejected in the first drafts — and the fix applied**")
    b.dataframe(pd.DataFrame([{"Severity": f.severity, "Packet": f.packet_id, "Issue": f.message, "Fix": f.fix}
                              for f in state.initial_findings]), hide_index=True, use_container_width=True)
    st.markdown("**Claim packets**")
    st.dataframe(pd.DataFrame([{"Packet": p.packet_id, "Insurer": p.insurer_name, "Role": p.role,
                                "Purpose": p.purpose,
                                "Status": "Submitted" if p.submitted_ref else f"Held — {p.hold_reason or 'not submitted'}",
                                "Reference": p.submitted_ref or "—",
                                "Revisions": " · ".join(p.revisions)} for p in state.packets]),
                 hide_index=True, use_container_width=True)

with tabs[3]:
    for pdf in state.outputs.get("letters", []):
        pdf = Path(pdf)
        md = pdf.with_suffix(".md")
        with st.expander(md.read_text(encoding="utf-8").splitlines()[0].lstrip("# ") + f" — {pdf.stem[7:]}"):
            st.download_button("Download PDF", pdf.read_bytes(), file_name=pdf.name, mime="application/pdf",
                               key=f"dl-{pdf.stem}")
            st.markdown(md.read_text(encoding="utf-8"))

with tabs[4]:
    for lang, label in (("en", "English"), ("hi", "हिन्दी (Hindi)")):
        st.subheader(label)
        audio = state.outputs.get(f"audio_{lang}")
        if audio:
            st.audio(str(audio))
        else:
            st.caption("No speech engine available — transcript only.")
        st.write((Path(state.out_dir) / f"briefing_{lang}.txt").read_text(encoding="utf-8"))

with tabs[5]:
    nodes = [e.node for e in state.trace if e.kind == "start"]
    st.markdown(" → ".join(f"`{n}`" for n in nodes))
    loops = sum(e.kind == "loop" for e in state.trace)
    retries = sum(e.kind == "retry" for e in state.trace)
    st.caption(f"{len(state.trace)} events · {loops} self-correction loops · {retries} API retries · goals: "
               + ", ".join(f"{g} {'✅' if ok else '❌'}" for g, ok in state.goals_met.items()))
    st.dataframe(pd.DataFrame([{"": KIND_ICON[e.kind], "Node": e.node, "Event": e.kind, "Detail": e.message}
                               for e in state.trace if e.kind != "end"]),
                 hide_index=True, use_container_width=True, height=560)

with tabs[6]:
    i1, i2, i3 = st.columns(3)
    inputs = Path(state.inputs_dir)
    i1.image(str(inputs / "priya_pt_invoice.png"), caption="priya_pt_invoice.png")
    i2.image(str(inputs / "surgeon_estimate.jpg"), caption="surgeon_estimate.jpg")
    with i3:
        st.markdown("**aarav_mri_report.pdf — extracted findings**")
        for f in state.documents["mri_report"].findings:
            st.markdown(f"- {f}")
        st.markdown(f"ICD-10: {', '.join(state.documents['mri_report'].diagnoses)}")
        st.markdown("**user_query.txt**")
        st.info(state.query_text)
    for kind, doc in state.documents.items():
        with st.expander(f"{kind}: via {doc.source}, confidence {doc.confidence:.2f}"):
            st.json(doc.model_dump(mode="json", exclude={"raw_text"}))
