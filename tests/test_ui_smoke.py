import os
from pathlib import Path

from streamlit.testing.v1 import AppTest

from tests.conftest import ROOT, copy_without_planned_date


def test_app_runs_and_shows_results():
    os.environ["DUCO_AUDIO_ENGINES"] = "none"
    os.environ["DUCO_MODE"] = "offline"
    os.environ["DUCO_UI_OUT_DIR"] = str(ROOT / "outputs" / "ui-test")
    try:
        at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=300)
        at.run()
        assert not at.exception
        assert "Physiotherapy invoice" in "".join(m.value for m in at.markdown)
        at.selectbox(key="engine").set_value("offline")
        at.button(key="run").click()
        at.run()
        assert not at.exception
        state = at.session_state["duco_state"]
        assert state.status == "done"
        out = Path(state.out_dir)
        assert out.parent == ROOT / "outputs" / "ui-test" and out.name == Path(state.inputs_dir).name  # one folder per run
        page = "".join(m.value for m in at.markdown)
        assert "₹5,800" in page and "on hold" in page
        packets = next(df.value for df in at.dataframe if "Status" in df.value.columns)
        held = packets.set_index("Packet").loc["CL-B-PT"]
        assert held["Status"].startswith("Held") and held["Reference"] == "Not yet"
        assert (packets.set_index("Packet").drop("CL-B-PT")["Status"] == "Submitted").all()
    finally:
        os.environ.pop("DUCO_AUDIO_ENGINES", None)
        os.environ.pop("DUCO_UI_OUT_DIR", None)
        os.environ["DUCO_MODE"] = "offline"


def _upload_mode() -> AppTest:
    at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=300)
    at.run()
    at.session_state["source"] = "Upload my own"
    at.run()
    return at


def _ready_rows(at: AppTest) -> str:
    return next(m.value for m in at.markdown if "Ready to run" in m.value)


def test_upload_mode_lists_what_is_missing_and_blocks_the_run():
    at = _upload_mode()
    assert not at.exception
    assert at.button(key="run").disabled
    rows = _ready_rows(at)
    for title in ("Physiotherapy invoice", "MRI / radiology report", "Surgeon's cost estimate"):
        assert title in rows
    assert rows.count("missing") == 3
    assert any("Still needed" in c.value and "MRI" in c.value for c in at.caption)
    assert at.text_area(key="query_text").value == ""  # the sample request is not carried into upload mode


def test_upload_mode_fills_gaps_with_samples_and_runs_from_ticked_goals():
    os.environ["DUCO_AUDIO_ENGINES"] = "none"
    os.environ["DUCO_UI_OUT_DIR"] = str(ROOT / "outputs" / "ui-test")
    try:
        at = _upload_mode()
        for kind in ("pt_invoice", "mri_report", "surgeon_estimate"):
            at.checkbox(key=f"fill-{kind}").check()
        at.run()
        assert not at.exception and not at.button(key="run").disabled
        rows = _ready_rows(at)
        assert rows.count("sample ·") == 3 and "missing" not in rows
        understood = next(m.value for m in at.markdown if "will work out" in m.value)
        assert "who pays first for the surgery" in understood and "pre-authorization letters" in understood
        at.selectbox(key="engine").set_value("offline")
        at.button(key="run").click()
        at.run()
        assert not at.exception
        state = at.session_state["duco_state"]
        assert state.status == "done" and all(state.goals_met.values())
        assert str(state.family_oop) == "5800"
    finally:
        os.environ.pop("DUCO_AUDIO_ENGINES", None)
        os.environ.pop("DUCO_UI_OUT_DIR", None)


def test_review_page_takes_the_missing_date_and_finishes_the_run(tmp_path):
    from datetime import date

    from duco.agent import run

    os.environ["DUCO_AUDIO_ENGINES"] = "none"
    os.environ["DUCO_UI_OUT_DIR"] = str(ROOT / "outputs" / "ui-test")
    try:
        folder = copy_without_planned_date(tmp_path)
        stopped = run(folder, tmp_path / "out", mode="offline")
        assert stopped.status == "needs_human_review"
        at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=300)
        at.run()
        at.session_state["duco_state"] = stopped
        at.session_state["duco_engine"] = "offline"
        at.run()
        assert not at.exception
        page = "".join(m.value for m in at.markdown)
        assert "Why the agent stopped" in page and "Surgeon's cost estimate" in page
        at.date_input(key="fix-est-date").set_value(date(2026, 12, 18))
        next(b for b in at.button if "Continue with these details" in b.label).click()
        at.run()
        assert not at.exception
        state = at.session_state["duco_state"]
        assert state.status == "done" and str(state.family_oop) == "5800"
        assert "₹5,800" in "".join(m.value for m in at.markdown)
    finally:
        os.environ.pop("DUCO_AUDIO_ENGINES", None)
        os.environ.pop("DUCO_UI_OUT_DIR", None)
