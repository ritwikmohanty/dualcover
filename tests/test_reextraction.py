"""Re-extraction keeps what any reading of a document got right, and a reviewer can supply what none could."""

import json
from datetime import date
from decimal import Decimal as D

import pytest

from duco.agent import run
from duco.agent.state import CORRECTIONS_FILE
from duco.extract import extract_document, fill_missing
from duco.models import ClinicalDocument
from tests.conftest import INPUTS, copy_without_planned_date

ESTIMATE = INPUTS / "surgeon_estimate.jpg"


def _doc(**kw) -> ClinicalDocument:
    return ClinicalDocument(kind="surgeon_estimate", patient="aarav", total=D(450000), **kw)


def test_retry_read_takes_a_field_it_cannot_read_from_the_standard_read():
    # Aggressive cleanup reads the planned date on this photo as 48-12-2026, which is not a date.
    doc = extract_document(ESTIMATE, "surgeon_estimate", llm=None, variant="aggressive")
    assert doc.service_dates == [date(2026, 12, 18)]
    assert any("service dates" in n.lower() and "standard" in n for n in doc.notes), doc.notes


def test_a_missing_field_is_filled_only_when_the_other_readings_agree():
    filled = fill_missing(_doc(), [("previous", _doc(service_dates=[date(2026, 12, 18)])),
                                   ("standard OCR", _doc(service_dates=[date(2026, 12, 18)]))])
    assert filled.service_dates == [date(2026, 12, 18)]

    conflict = fill_missing(_doc(), [("previous", _doc(service_dates=[date(2026, 12, 18)])),
                                     ("standard OCR", _doc(service_dates=[date(2026, 12, 19)]))])
    assert conflict.service_dates == []
    assert any("disagree" in n for n in conflict.notes)


def test_a_value_the_read_has_is_never_replaced():
    own = fill_missing(_doc(service_dates=[date(2026, 12, 18)], laterality="right"),
                       [("other", _doc(service_dates=[date(2026, 12, 1)], laterality="left"))])
    assert own.service_dates == [date(2026, 12, 18)] and own.laterality == "right"


def test_a_partial_date_list_is_completed_by_a_consistent_fuller_read():
    first, last = date(2026, 10, 5), date(2026, 11, 20)
    doc = fill_missing(_doc(service_dates=[last]), [("other", _doc(service_dates=[first, last]))])
    assert doc.service_dates == [first, last]


@pytest.fixture(scope="module")
def no_date_inputs(tmp_path_factory):
    return copy_without_planned_date(tmp_path_factory.mktemp("no-date"))


def test_reviewer_supplies_what_no_reading_could_and_the_run_completes(no_date_inputs, tmp_path):
    stopped = run(no_date_inputs, tmp_path / "first", mode="offline")
    assert stopped.status == "needs_human_review"
    assert any("planned procedure date" in r for r in stopped.review_reasons)

    (no_date_inputs / CORRECTIONS_FILE).write_text(
        json.dumps({"surgeon_estimate": {"service_dates": ["2026-12-18"]}}), encoding="utf-8")
    done = run(no_date_inputs, tmp_path / "second", mode="offline")
    assert done.status == "done" and done.family_oop == D(5800)
    assert done.documents["surgeon_estimate"].service_dates == [date(2026, 12, 18)]
    assert any(e.node == "extraction" and "reviewer" in e.message for e in done.trace)
