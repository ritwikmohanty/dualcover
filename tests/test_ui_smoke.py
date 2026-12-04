import os

from streamlit.testing.v1 import AppTest

from tests.conftest import ROOT


def test_app_runs_and_shows_results():
    os.environ["DUCO_AUDIO_ENGINES"] = "none"
    os.environ["DUCO_MODE"] = "offline"
    try:
        at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=300)
        at.run()
        assert not at.exception
        at.sidebar.selectbox[0].set_value("offline")
        at.sidebar.text_input[1].set_value(str(ROOT / "outputs" / "ui-test"))
        at.sidebar.button[0].click()
        at.run()
        assert not at.exception
        state = at.session_state["duco_state"]
        assert state.status == "done"
        assert [m.value for m in at.metric][0] == "₹5,800"
    finally:
        os.environ.pop("DUCO_AUDIO_ENGINES", None)
        os.environ["DUCO_MODE"] = "offline"
