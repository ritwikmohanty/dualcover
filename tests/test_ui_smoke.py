import os
from pathlib import Path

from streamlit.testing.v1 import AppTest

from tests.conftest import ROOT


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
        assert held["Status"].startswith("Held") and held["Reference"] == "—"
        assert (packets.set_index("Packet").drop("CL-B-PT")["Status"] == "Submitted").all()
    finally:
        os.environ.pop("DUCO_AUDIO_ENGINES", None)
        os.environ.pop("DUCO_UI_OUT_DIR", None)
        os.environ["DUCO_MODE"] = "offline"


def test_upload_mode_asks_for_missing_documents():
    at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=60)
    at.run()
    at.session_state["source"] = "Upload my own"
    at.run()
    at.button(key="run").click()
    at.run()
    assert not at.exception
    assert any("Please add" in e.value and "MRI" in e.value for e in at.error)
