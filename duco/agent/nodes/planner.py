"""Intake & planning: understand the request and decide what the run must deliver."""

from __future__ import annotations

from pathlib import Path

from langgraph.runtime import Runtime

from duco.agent.state import QUERY_FILE, DucoState, RunContext
from duco.agent.trace import Tracer
from duco.extract import parse_query

GOAL_PLAN = {
    "primacy_surgery": "Determine primary/secondary plan for Aarav's ACL surgery",
    "primacy_pt": "Determine primary/secondary plan for Priya's physiotherapy bill",
    "oop_estimate": "Compute exact out-of-pocket amounts across both plans",
    "preauth_letters": "Draft and red-team pre-authorization letters for both insurers",
}


def plan_goals(state: DucoState, runtime: Runtime[RunContext]) -> dict:
    t = Tracer("planner", runtime.context.on_event)
    t.log("start", "Reading the user's request")
    text = (Path(state.inputs_dir) / QUERY_FILE).read_text(encoding="utf-8").strip()
    intent = parse_query(text, llm=runtime.context.llm)
    t.log("tool", f"Parsed request with {intent.source}", goals=intent.goals, concerns=intent.concerns)
    plan = [GOAL_PLAN[g] for g in intent.goals]
    # Always-on safety steps the user did not ask for but every claim needs.
    plan += ["Validate extracted clinical data (re-extract on inconsistency)",
             "Reconcile every rupee before reporting", "Produce cost flow, audio briefing and report"]
    t.log("decision", f"Plan: {len(plan)} steps for {', '.join(intent.patients)}", plan=plan)
    return {"query_text": text, "intent": intent, "plan": plan, "trace": t.done()}
