from decimal import Decimal as D

from duco.cob import adjudicate_all, determine_order, no_coordination_baseline
from tests import fixtures as fx


def run():
    claims = [fx.surgery_claim(), fx.pt_claim()]  # deliberately unsorted: engine sorts by service date
    led = fx.ledger()
    results = adjudicate_all(claims, fx.enrollments(), fx.policies(), led)
    return {r.claim_id: r for r in results}, led, results


def test_processing_order_is_by_service_date():
    _, _, results = run()
    assert [r.claim_id for r in results] == ["CLM-PT-PRIYA", "CLM-SX-AARAV"]


def test_pt_golden():
    r = run()[0]["CLM-PT-PRIYA"]
    assert r.primary.plan_id == "A" and r.secondary.plan_id == "B"
    assert (r.primary.allowed, r.primary.deductible_applied, r.primary.coinsurance, r.primary.paid) == (
        D(25000), D(6000), D(3800), D(15200))
    assert (r.secondary.allowed, r.secondary.deductible_credit, r.secondary.deductible_applied) == (
        D(15000), D(10000), D(5000))
    assert (r.secondary.normal_benefit, r.secondary.paid) == (D(9000), D(9000))
    assert r.patient_pays == D(5800)


def test_surgery_golden():
    r = run()[0]["CLM-SX-AARAV"]
    assert r.primary.plan_id == "B" and r.secondary.plan_id == "A"
    assert (r.primary.deductible_applied, r.primary.coinsurance, r.primary.cost_share) == (D(15000), D(43500), D(50000))
    # Plan B is a family floater: Priya's PT secondary payment (9,000) already used part of it.
    assert r.primary.normal_benefit == D(291000) and r.primary.paid == D(291000)
    assert r.secondary.deductible_credit == D(15000) and r.secondary.deductible_applied == D(0)
    assert (r.secondary.cost_share, r.secondary.normal_benefit, r.secondary.paid) == (D(60000), D(390000), D(159000))
    assert r.patient_pays == D(0)


def test_family_total_and_ledger():
    by_id, led, _ = run()
    assert sum(r.patient_pays for r in by_id.values()) == D(5800)
    assert led.floater("A") == D(15200) + D(159000)
    assert led.floater("B") == D(300000)  # exhausted: 9,000 (PT secondary) + 2,91,000 (surgery primary)
    assert led.get("A", "priya").deductible_met == D(10000)


def test_baseline_164800():
    claims = [fx.pt_claim(), fx.surgery_claim()]
    led = fx.ledger()
    assert no_coordination_baseline(claims, fx.enrollments(), fx.policies(), led) == D(164800)
    assert led.get("A", "priya").deductible_met == D(4000)  # baseline must not mutate the caller's ledger


def test_primacy_citations():
    ens = fx.enrollments()
    o_pt = determine_order(fx.pt_claim(), ens)
    o_sx = determine_order(fx.surgery_claim(), ens)
    assert (o_pt.primary, o_pt.secondary) == ("A", "B")
    assert (o_sx.primary, o_sx.secondary) == ("B", "A")
    for o in (o_pt, o_sx):
        assert "NAIC" in o.citation and "dependent" in o.rule.lower()


def test_single_coverage_has_no_secondary():
    ens = [e for e in fx.enrollments() if e.plan_id == "A"]
    o = determine_order(fx.surgery_claim(), ens)
    assert (o.primary, o.secondary) == ("A", None)


def _pt(claim_id, day, amount):
    from datetime import date

    from duco.models import Claim, LineItem
    return Claim(claim_id=claim_id, patient="priya", kind="outpatient_pt", service_date=date(2026, 11, day),
                 line_items=[LineItem(description="PT", cpt="97110", amount=D(amount))], total=D(amount),
                 icd10=["M54.50"])


def test_deductible_credit_not_double_counted_across_claims():
    """The ₹3,000 Priya paid on claim 1 sits in both Plan A's met amount (credited) and Plan B's own met amount;
    Plan B must count it once: remaining = 15,000 − max(own 3,000, credit 10,000) = 5,000."""
    rs = adjudicate_all([_pt("C1", 1, 3000), _pt("C2", 2, 20000)], fx.enrollments(), fx.policies(), fx.ledger())
    assert rs[1].secondary.deductible_applied == D(5000)
    assert sum(r.primary.paid + r.secondary.paid + r.patient_pays for r in rs) == D(23000)


def test_pt_sublimit_is_annual():
    led = fx.ledger()
    rs = adjudicate_all([_pt("C1", 1, 20000), _pt("C2", 2, 20000)], fx.enrollments(), fx.policies(), led)
    assert sum(r.primary.allowed for r in rs) == D(25000)          # Plan A annual sub-limit
    assert sum(r.secondary.allowed for r in rs) == D(15000)        # Plan B annual sub-limit
