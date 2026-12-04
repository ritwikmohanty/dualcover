from decimal import Decimal as D

import pytest
from typer.testing import CliRunner

from duco.agent import build_graph, run
from duco.cli import app
from tests.conftest import INPUTS


@pytest.fixture(scope="module")
def state(tmp_path_factory):
    return run(INPUTS, tmp_path_factory.mktemp("out"), mode="offline", graph=build_graph())


def test_end_to_end_offline_golden(state):
    by = {r.claim_id: r for r in state.results}
    pt, sx = by["CLM-PT-PRIYA"], by["CLM-SX-AARAV"]
    assert (pt.primary.plan_id, pt.primary.paid, pt.secondary.paid, pt.patient_pays) == ("A", D(15200), D(9000), D(5800))
    assert (sx.primary.plan_id, sx.primary.paid, sx.secondary.paid, sx.patient_pays) == ("B", D(291000), D(159000), D(0))
    assert state.family_oop == D(5800) and state.baseline == D(164800)
    assert state.reconciled


def test_trace_shows_agentic_behaviour(state):
    kinds = [(e.node, e.kind) for e in state.trace]
    assert ("coverage", "retry") in kinds                       # 503 from Insurer2 handled
    assert ("validator", "loop") in kinds                       # crumpled invoice re-extracted
    assert sum(1 for n, k in kinds if n == "cob_engine" and k == "decision") >= 2
    assert state.extraction_attempts == 2
    assert state.goals_met["primacy_surgery"] and state.goals_met["primacy_pt"] and state.goals_met["oop_estimate"]


def test_inconsistent_totals_escalates(tmp_path, monkeypatch):
    import duco.agent.nodes.extraction as ex

    real = ex.extract_document

    def corrupt(path, kind, llm=None, variant="standard"):
        doc = real(path, kind, llm=llm, variant=variant)
        if kind == "pt_invoice":
            doc.total = D(31000)
        return doc

    monkeypatch.setattr(ex, "extract_document", corrupt)
    s = run(INPUTS, tmp_path, mode="offline", graph=build_graph())
    assert s.status == "needs_human_review" and not s.results
    assert any("≠ document total" in r for r in s.review_reasons)
    assert any(e.node == "human_review" for e in s.trace)


def test_missing_input_message(tmp_path):
    (tmp_path / "user_query.txt").write_text("hi")
    result = CliRunner().invoke(app, ["run", "--inputs", str(tmp_path), "--out", str(tmp_path / "o"), "--quiet"])
    assert result.exit_code == 2
    assert "Missing input file" in result.output and "priya_pt_invoice.png" in result.output


def test_rerun_idempotent(state, tmp_path):
    again = run(INPUTS, tmp_path, mode="offline", graph=build_graph())
    assert [(r.claim_id, r.primary.paid, r.patient_pays) for r in again.results] == \
           [(r.claim_id, r.primary.paid, r.patient_pays) for r in state.results]


def test_missing_surgery_date_escalates_not_crashes(tmp_path, monkeypatch):
    import duco.agent.nodes.extraction as ex

    real = ex.extract_document

    def no_date(path, kind, llm=None, variant="standard"):
        doc = real(path, kind, llm=llm, variant=variant)
        if kind == "surgeon_estimate":
            doc.service_dates = []
        return doc

    monkeypatch.setattr(ex, "extract_document", no_date)
    s = run(INPUTS, tmp_path, mode="offline", graph=build_graph())
    assert s.status == "needs_human_review"
    assert any("planned procedure date" in r for r in s.review_reasons)


def test_unreadable_input_exits_2(tmp_path):
    import shutil

    for f in INPUTS.iterdir():
        shutil.copy(f, tmp_path / f.name)
    (tmp_path / "priya_pt_invoice.png").write_bytes(b"not an image")
    result = CliRunner().invoke(app, ["run", "--inputs", str(tmp_path), "--out", str(tmp_path / "o"), "--quiet",
                                      "--mode", "offline"])
    assert result.exit_code == 2
    assert "priya_pt_invoice.png" in result.output and "Traceback" not in result.output


def test_run_does_not_leak_mode_into_environment(tmp_path, monkeypatch):
    import os

    monkeypatch.delenv("DUCO_MODE", raising=False)
    s = run(INPUTS, tmp_path, mode="offline", graph=build_graph())
    assert s.mode == "offline" and "DUCO_MODE" not in os.environ


def test_reconciler_cross_checks_ledger():
    import tests.fixtures as fx
    from duco.agent.nodes.reconcile import audit_results
    from duco.agent.state import DucoState
    from duco.cob import adjudicate_all

    claims, led0 = [fx.pt_claim(), fx.surgery_claim()], fx.ledger()
    led1 = led0.copy_deep()
    results = adjudicate_all(claims, fx.enrollments(), fx.policies(), led1)
    st = DucoState(inputs_dir=".", out_dir=".", claims=claims, results=results, policies=fx.policies(),
                   enrollments=fx.enrollments(), ledger_start=led0, ledger_end=led1)
    assert audit_results(st) == []
    led1.floater_used["B"] += 1  # ledger no longer agrees with the payments reported
    assert any("floater" in i for i in audit_results(st))
