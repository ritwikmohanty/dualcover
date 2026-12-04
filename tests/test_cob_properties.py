from datetime import date
from decimal import Decimal as D

from hypothesis import given, settings
from hypothesis import strategies as st

from duco.cob import adjudicate_claim, determine_order
from duco.models import Claim, Ledger, LineItem
from tests import fixtures as fx

money = st.integers(min_value=0, max_value=2_000_000)


@settings(max_examples=300, deadline=None)
@given(
    billed=money,
    kind=st.sampled_from(["outpatient_pt", "surgery"]),
    patient=st.sampled_from(["priya", "aarav"]),
    ded_a=st.integers(0, 20000), ded_b=st.integers(0, 20000),
    oop_a=st.integers(0, 80000), oop_b=st.integers(0, 80000),
    float_a=st.integers(0, 600000), float_b=st.integers(0, 400000),
)
def test_invariants(billed, kind, patient, ded_a, ded_b, oop_a, oop_b, float_a, float_b):
    claim = Claim(claim_id="X", patient=patient, kind=kind, service_date=date(2026, 12, 1),
                  line_items=[LineItem(description="x", amount=D(billed))], total=D(billed), icd10=["Z00.00"])
    led = Ledger()
    led.get("A", patient).deductible_met, led.get("A", patient).oop_met = D(ded_a), D(oop_a)
    led.get("B", patient).deductible_met, led.get("B", patient).oop_met = D(ded_b), D(oop_b)
    led.floater_used.update({"A": D(float_a), "B": D(float_b)})
    pols = fx.policies()
    floater_before = dict(led.floater_used)
    r = adjudicate_claim(claim, determine_order(claim, fx.enrollments()), pols, led)

    assert r.primary.paid + r.secondary.paid + r.patient_pays == D(billed)
    assert min(r.primary.paid, r.secondary.paid, r.patient_pays) >= 0
    assert r.secondary.paid <= r.secondary.normal_benefit
    for pay in (r.primary, r.secondary):
        cap = max(D(0), pols[pay.plan_id].sum_insured - floater_before[pay.plan_id])
        assert pay.paid <= cap
