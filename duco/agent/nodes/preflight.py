"""Denial pre-flight loop: audit → fix → re-audit, then submit the clean packets to the insurer APIs."""

from __future__ import annotations

from langgraph.runtime import Runtime

from duco.agent.state import MAX_PREFLIGHT_ROUNDS, DucoState, RunContext
from duco.agent.trace import Tracer
from duco.insurers.client import InsurerError
from duco.preflight import audit, build_packets, fix, risk_score

BLOCKING = {"high", "medium"}


def _ctx(state: DucoState) -> dict:
    return {"claims": state.claims, "results": state.results, "policies": state.policies,
            "enrollments": state.enrollments}


def preflight_node(state: DucoState, runtime: Runtime[RunContext]) -> dict:
    t = Tracer("preflight", runtime.context.on_event)
    packets = state.packets or build_packets(**_ctx(state))
    if not state.packets:
        t.log("tool", f"Drafted {len(packets)} packets from extracted data",
              packets=[p.packet_id for p in packets])
    t.log("start", f"Red-team audit round {state.preflight_rounds + 1}: would an insurer reject these?")
    findings = audit(packets, **_ctx(state))
    score = risk_score(findings)
    for f in findings:
        t.log("warning", f"[{f.severity}] {f.packet_id} {f.code}: {f.message}")
    t.log("decision", f"Denial risk score {score}/100", score=score)
    update = {"packets": packets, "findings": findings, "risk_history": [*state.risk_history, score],
              "preflight_rounds": state.preflight_rounds + 1}
    if state.preflight_rounds == 0:
        update["initial_findings"] = findings

    blocking = [f for f in findings if f.severity in BLOCKING]
    if blocking and state.preflight_rounds + 1 < MAX_PREFLIGHT_ROUNDS:
        t.log("loop", f"{len(blocking)} blocking findings → sending packets to the fixer")
        return {**update, "trace": t.done("needs fixes")}
    if blocking:
        t.log("warning", "Blocking findings remain after maximum rounds; packets will NOT be submitted")
        return {**update, "trace": t.done("unresolved")}

    # Clean: submit primaries first so secondaries can quote the primary reference.
    refs = dict(state.preauth_refs)
    client = runtime.context.insurer
    previous_hook, client.on_event = client.on_event, t.insurer_hook
    try:
        for p in sorted(packets, key=lambda p: p.role != "primary"):
            if p.hold_reason:
                t.log("decision", f"Held {p.packet_id} for {p.insurer_name}: {p.hold_reason}")
                continue
            if p.role == "secondary" and p.purpose == "preauth_surgery" and not p.primary_eob_ref:
                primary = next((q for q in packets if q.claim_id == p.claim_id and q.role == "primary"), None)
                if primary and primary.submitted_ref:
                    p.primary_eob_ref = primary.submitted_ref
                    p.revisions.append(f"Quoted primary pre-auth reference {primary.submitted_ref}")
            p.submitted_ref = client.submit_preauth(p.insurer, p.model_dump(mode="json"))
            refs[p.packet_id] = p.submitted_ref
            t.log("tool", f"Submitted {p.packet_id} to {p.insurer_name} → {p.submitted_ref}")
    except InsurerError as exc:
        t.log("warning", f"Submission failed: {exc}")
    finally:
        client.on_event = previous_hook
    remaining = audit(packets, **_ctx(state))
    final_score = risk_score(remaining)
    t.log("decision", f"Post-submission risk score {final_score}/100", score=final_score)
    return {**update, "packets": packets, "findings": remaining, "preauth_refs": refs,
            "risk_history": [*update["risk_history"], final_score], "trace": t.done("cleared and submitted")}


def fix_node(state: DucoState, runtime: Runtime[RunContext]) -> dict:
    t = Tracer("packet_fixer", runtime.context.on_event)
    t.log("start", f"Fixing {len(state.findings)} findings")
    packets = fix(state.packets, state.findings, documents=state.documents, **_ctx(state))
    for p in packets:
        for rev in p.revisions:
            t.log("tool", f"{p.packet_id}: {rev}")
    return {"packets": packets, "trace": t.done()}


def route_after_preflight(state: DucoState) -> str:
    blocking = [f for f in state.findings if f.severity in BLOCKING]
    if blocking and state.preflight_rounds < MAX_PREFLIGHT_ROUNDS:
        return "fix"
    return "outputs"
