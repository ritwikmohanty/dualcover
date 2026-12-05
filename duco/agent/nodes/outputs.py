"""Output generation: breakdown, letters, cost-flow Sankey, bilingual audio, HTML report, trace."""

from __future__ import annotations

import json
import os
from pathlib import Path

from langgraph.runtime import Runtime

from duco.agent.state import DucoState, RunContext
from duco.agent.trace import Tracer
from duco.outputs import render_audio, render_breakdown, render_letters, render_report, render_sankey
from duco.outputs.audio import DEFAULT_ENGINES

OFFLINE_ENGINES = ("say", "pyttsx3", "gtts")  # local speech first: offline mode should not send data out


def _engines(mode: str = "offline") -> tuple[str, ...]:
    raw = os.getenv("DUCO_AUDIO_ENGINES")
    if raw is None:
        return DEFAULT_ENGINES if mode == "online" else OFFLINE_ENGINES
    return tuple(e.strip() for e in raw.split(",") if e.strip() and e.strip() != "none")


def outputs_node(state: DucoState, runtime: Runtime[RunContext]) -> dict:
    t = Tracer("outputs", runtime.context.on_event)
    out = Path(state.out_dir)
    llm = runtime.context.llm
    t.log("start", f"Rendering outputs to {out}")
    outputs: dict = {}

    bd = render_breakdown(state, out)
    outputs["breakdown"] = str(bd["markdown"])
    t.log("tool", "Financial breakdown → breakdown.json / breakdown.md")

    letters = render_letters(state, out, llm=llm)
    outputs["letters"] = [str(item["pdf"]) for item in letters]
    for item in letters:
        t.log("tool", f"Letter {item['packet_id']} → {item['insurer']} ({item['justification_source']})")

    sk = render_sankey(state, out)
    outputs["cost_flow"] = str(sk["html"])
    if "png" in sk:
        outputs["cost_flow_png"] = str(sk["png"])
    else:
        t.log("warning", f"Static PNG of the cost flow skipped ({sk.get('png_error')}); the interactive chart is unaffected")
    t.log("tool", "Cost-flow Sankey → cost_flow.html")

    audio = render_audio(state, out, llm=llm, engines=_engines(state.mode))
    for lang, path in audio["audio"].items():
        outputs[f"audio_{lang}"] = str(path)
        t.log("tool", f"Audio briefing ({lang}) via {audio['engine'][lang]} → {Path(path).name}")
    for err in audio["errors"]:
        t.log("fallback", f"TTS {err}")

    report = render_report(state, out, sk["div"], letters, audio, state.initial_findings)
    outputs["report"] = str(report)
    t.log("tool", "HTML report → report.html")
    events = t.done(f"{len(outputs)} outputs")
    (out / "trace.json").write_text(json.dumps([e.model_dump() for e in [*state.trace, *events]], indent=1,
                                               ensure_ascii=False, default=str), encoding="utf-8")
    outputs["trace"] = str(out / "trace.json")
    return {"outputs": outputs, "trace": events}
