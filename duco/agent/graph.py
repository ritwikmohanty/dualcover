"""DuCO-Agent LangGraph: nodes, conditional edges and validation loops."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from duco.agent.nodes.cob import coordinate_benefits
from duco.agent.nodes.coverage import fetch_coverage, route_after_coverage
from duco.agent.nodes.extraction import extract_documents
from duco.agent.nodes.goal_check import check_goals, human_review
from duco.agent.nodes.planner import plan_goals
from duco.agent.nodes.reconcile import reconcile, route_after_reconcile
from duco.agent.nodes.validation import route_after_validation, validate
from duco.agent.state import DOC_FILES, QUERY_FILE, DucoState, RunContext
from duco.agent.trace import TraceEvent, Tracer
from duco.insurers.client import InsurerClient
from duco.llm.gemini import GeminiClient, resolve_mode
from duco.mock_insurers.app import create_app


def _preflight_passthrough(state: DucoState, runtime: Runtime[RunContext]) -> dict:
    return {"trace": Tracer("preflight", runtime.context.on_event).done("not yet enabled")}


def _outputs_passthrough(state: DucoState, runtime: Runtime[RunContext]) -> dict:
    return {"trace": Tracer("outputs", runtime.context.on_event).done("not yet enabled")}


def build_graph(preflight=_preflight_passthrough, outputs=_outputs_passthrough, fix=None, route_preflight=None):
    g = StateGraph(DucoState, context_schema=RunContext)
    g.add_node("planner", plan_goals)
    g.add_node("extract", extract_documents)
    g.add_node("validate", validate)
    g.add_node("coverage", fetch_coverage)
    g.add_node("cob", coordinate_benefits)
    g.add_node("reconcile", reconcile)
    g.add_node("preflight", preflight)
    g.add_node("outputs", outputs)
    g.add_node("goal_check", check_goals)
    g.add_node("human_review", human_review)

    g.add_edge(START, "planner")
    g.add_edge("planner", "extract")
    g.add_edge("extract", "validate")
    g.add_conditional_edges("validate", route_after_validation,
                            {"extract": "extract", "coverage": "coverage", "human_review": "human_review"})
    g.add_conditional_edges("coverage", route_after_coverage, {"cob": "cob", "human_review": "human_review"})
    g.add_edge("cob", "reconcile")
    g.add_conditional_edges("reconcile", route_after_reconcile,
                            {"preflight": "preflight", "human_review": "human_review"})
    if fix is not None and route_preflight is not None:
        g.add_node("fix_packets", fix)
        g.add_conditional_edges("preflight", route_preflight, {"fix": "fix_packets", "outputs": "outputs"})
        g.add_edge("fix_packets", "preflight")
    else:
        g.add_edge("preflight", "outputs")
    g.add_edge("outputs", "goal_check")
    g.add_edge("goal_check", END)
    g.add_edge("human_review", END)
    return g.compile()


class MissingInputError(FileNotFoundError):
    pass


def check_inputs(inputs_dir: Path) -> None:
    for name in [*DOC_FILES.values(), QUERY_FILE]:
        if not (inputs_dir / name).is_file():
            raise MissingInputError(f"Missing input file: {inputs_dir / name}")


def run(
    inputs_dir: Path | str = "inputs",
    out_dir: Path | str = "outputs",
    mode: str | None = None,
    on_event: Callable[[TraceEvent], None] | None = None,
    graph=None,
) -> DucoState:
    inputs_dir, out_dir = Path(inputs_dir), Path(out_dir)
    check_inputs(inputs_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    resolved = resolve_mode(mode)
    ctx = RunContext(insurer=InsurerClient(create_app()), llm=GeminiClient.from_env(resolved), on_event=on_event,
                     extras={"out_dir": str(out_dir)})
    graph = graph or default_graph()
    initial = DucoState(inputs_dir=str(inputs_dir), out_dir=str(out_dir), mode=resolved)
    final = graph.invoke(initial, context=ctx, config={"recursion_limit": 60})
    return DucoState.model_validate(final)


def default_graph():
    """The full graph with every optional stage that is installed."""
    kwargs = {}
    try:
        from duco.agent.nodes.preflight import fix_node, preflight_node, route_after_preflight

        kwargs.update(preflight=preflight_node, fix=fix_node, route_preflight=route_after_preflight)
    except ImportError:
        pass
    try:
        from duco.agent.nodes.outputs import outputs_node

        kwargs["outputs"] = outputs_node
    except ImportError:
        pass
    return build_graph(**kwargs)
