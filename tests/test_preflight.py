import pytest

from duco.agent import default_graph, run
from duco.cob import adjudicate_all
from duco.coding import resolve_codes
from duco.extract import extract_document
from duco.preflight import audit, build_packets, fix, risk_score
from tests import fixtures as fx
from tests.conftest import INPUTS


@pytest.fixture(scope="module")
def ctx():
    claims = [fx.pt_claim(), fx.surgery_claim()]
    results = adjudicate_all(claims, fx.enrollments(), fx.policies(), fx.ledger())
    return {"claims": claims, "results": results, "policies": fx.policies(), "enrollments": fx.enrollments()}


@pytest.fixture(scope="module")
def documents():
    kinds = {"pt_invoice": "priya_pt_invoice.png", "mri_report": "aarav_mri_report.pdf",
             "surgeon_estimate": "surgeon_estimate.jpg"}
    variant = {"pt_invoice": "aggressive"}  # mirrors the agent: only the flagged invoice is re-read aggressively
    return {k: resolve_codes(extract_document(INPUTS / f, k, variant=variant.get(k, "standard")))
            for k, f in kinds.items()}


def test_initial_packets_flagged(ctx):
    packets = build_packets(**ctx)
    assert sorted(p.packet_id for p in packets) == ["CL-B-PT", "PA-A-SURGERY", "PA-B-SURGERY"]
    codes = {f.code for f in audit(packets, **ctx)}
    assert {"PT_SESSION_LIMIT", "MISSING_COB_DISCLOSURE", "MISSING_PRIMARY_EOB", "MISSING_MEDICAL_NECESSITY"} <= codes
    assert "DX_PROCEDURE_MISMATCH" not in codes
    assert risk_score(audit(packets, **ctx)) == 100


def test_fixer_clears_blocking_findings(ctx, documents):
    packets = build_packets(**ctx)
    fixed = fix(packets, audit(packets, **ctx), documents=documents, **ctx)
    remaining = audit(fixed, **ctx)
    assert all(f.severity == "low" for f in remaining)
    assert len(fixed) == 4
    retro = next(p for p in fixed if p.purpose == "retro_auth_pt")
    assert retro.plan_id == "A" and retro.role == "primary" and "Sessions 11–12" in retro.clinical_summary
    sx = next(p for p in fixed if p.packet_id == "PA-B-SURGERY")
    assert "complete tear of the anterior cruciate ligament" in sx.clinical_summary.lower()
    assert sx.cob_disclosure and "Plan A" in sx.other_coverage
    sec_pt = next(p for p in fixed if p.packet_id == "CL-B-PT")
    assert sec_pt.primary_eob_ref is None  # never invent a settlement that has not happened
    assert "Plan A" in sec_pt.hold_reason and "15,200" in sec_pt.hold_reason


def test_dx_mismatch_detected(ctx):
    packets = build_packets(**ctx)
    packets[0].icd10 = ["Z00.00"]
    assert any(f.code == "DX_PROCEDURE_MISMATCH" and f.packet_id == packets[0].packet_id
               for f in audit(packets, **ctx))


def test_graph_preflight_loop_in_trace(tmp_path):
    s = run(INPUTS, tmp_path, mode="offline", graph=default_graph())
    assert s.risk_history[0] == 100 and s.risk_history[-1] == 0
    assert any(e.node == "packet_fixer" for e in s.trace)
    assert set(s.preauth_refs) == {"PA-B-SURGERY", "PA-A-SURGERY", "RA-A-PT"} and not s.findings
    held = next(p for p in s.packets if p.packet_id == "CL-B-PT")
    assert held.submitted_ref is None and held.hold_reason
    assert any(e.node == "preflight" and "Held CL-B-PT" in e.message for e in s.trace)
    eob = next(f for f in s.initial_findings if f.code == "MISSING_PRIMARY_EOB")
    assert eob.fix.startswith("Hold the claim until the primary plan settles")
    sec = next(p for p in s.packets if p.packet_id == "PA-A-SURGERY")
    assert sec.primary_eob_ref == s.preauth_refs["PA-B-SURGERY"]
