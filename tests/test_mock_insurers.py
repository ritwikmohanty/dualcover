from decimal import Decimal

from duco.insurers.client import InsurerClient
from duco.mock_insurers.app import create_app


def make_client(events=None, fail_first=True):
    hook = events.append if events is not None else None
    return InsurerClient(create_app(fail_first_eligibility=fail_first), on_event=hook)


def test_policy_values_match_spec():
    c = make_client(fail_first=False)
    a, b = c.policy("insurer1"), c.policy("insurer2")
    assert (a.plan_id, a.sum_insured, a.deductible, a.plan_share, a.oop_max, a.pt_sublimit) == (
        "A", Decimal(500000), Decimal(10000), Decimal("0.80"), Decimal(60000), Decimal(25000))
    assert a.preauth_cpts == {"29888", "29881"} and a.pt_preauth_session_threshold == 10
    assert (b.plan_id, b.sum_insured, b.deductible, b.plan_share, b.oop_max, b.pt_sublimit) == (
        "B", Decimal(300000), Decimal(15000), Decimal("0.90"), Decimal(50000), Decimal(15000))
    assert b.preauth_cpts == {"29888", "29881"} and b.pt_preauth_session_threshold is None


def test_eligibility_retry_after_503():
    events = []
    c = make_client(events)
    enrollments = c.eligibility("insurer2", "priya")
    assert [(e.plan_id, e.member, e.relationship) for e in enrollments] == [("B", "priya", "dependent")]
    kinds = [e["kind"] for e in events if e["endpoint"].startswith("/insurer2/eligibility")]
    assert kinds == ["retry", "ok"]


def test_eligibility_both_members_each_plan():
    c = make_client(fail_first=False)
    rel = {(e.plan_id, e.member): e.relationship for ins in ("insurer1", "insurer2")
           for m in ("priya", "aarav") for e in c.eligibility(ins, m)}
    assert rel == {("A", "priya"): "employee", ("A", "aarav"): "dependent",
                   ("B", "aarav"): "employee", ("B", "priya"): "dependent"}


def test_priya_accumulator_A_4000():
    c = make_client(fail_first=False)
    assert c.accumulators("insurer1", "priya").deductible_met == Decimal(4000)
    assert c.accumulators("insurer2", "priya").deductible_met == Decimal(0)
    assert c.accumulators("insurer1", "aarav").deductible_met == Decimal(0)


def test_submit_preauth_returns_reference():
    c = make_client(fail_first=False)
    ref1 = c.submit_preauth("insurer2", {"patient": "aarav", "cpts": ["29888", "29881"]})
    ref2 = c.submit_preauth("insurer2", {"patient": "aarav", "cpts": ["29888"]})
    assert ref1 == "PA-INSURER2-0001" and ref2 == "PA-INSURER2-0002"


def test_unknown_insurer_raises():
    import pytest

    from duco.insurers.client import InsurerError

    with pytest.raises(InsurerError):
        make_client(fail_first=False).policy("insurer9")
