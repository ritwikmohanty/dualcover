import os
from decimal import Decimal as D

import pdfplumber
import pytest

from duco.agent import default_graph, run
from duco.outputs import build_figure, lakh_words
from tests.conftest import INPUTS


@pytest.fixture(scope="module")
def state(tmp_path_factory):
    os.environ["DUCO_AUDIO_ENGINES"] = "none"  # keep tests offline and fast; engines are exercised in the demo
    try:
        return run(INPUTS, tmp_path_factory.mktemp("out"), mode="offline", graph=default_graph())
    finally:
        os.environ.pop("DUCO_AUDIO_ENGINES", None)


def _pdf_text(path) -> str:
    with pdfplumber.open(path) as pdf:
        return "\n".join(p.extract_text() or "" for p in pdf.pages)


def test_run_completes_with_all_goals(state):
    assert state.status == "done" and all(state.goals_met.values()) and len(state.goals_met) == 4


def test_letters_contain_codes_and_cob(state):
    letters = state.outputs["letters"]
    assert len(letters) == 4
    expected = {
        "PA-B-SURGERY": ["29888", "29881", "S83.511A", "S83.241A", "Insurer2", "primary payer", "Rs. 2,91,000"],
        "PA-A-SURGERY": ["29888", "29881", "Insurer1", "secondary payer", "Rs. 1,59,000", "PA-INSURER2-0001"],
        "RA-A-PT": ["97161", "97110", "M54.50", "Insurer1", "Sessions 11–12", "primary payer"],
        "CL-B-PT": ["97161", "97110", "Insurer2", "secondary payer", "expected", "Rs. 15,200", "Rs. 14,800",
                    "to be enclosed on receipt"],
    }
    for path in letters:
        text = " ".join(_pdf_text(path).split())
        pid = path.split("letter_")[1].removesuffix(".pdf")
        assert "Coordination of benefits" in text
        for token in expected[pid]:
            assert token in text, (pid, token)
        assert "₹" not in text  # PDFs use "Rs." so the symbol never renders as a missing glyph
        assert "passed a pre-submission denial audit" in text
        if pid == "CL-B-PT":
            assert "settled" not in text and "EOB-" not in text  # no claim that the primary has already paid


def test_sankey_values_sum_to_billed(state):
    fig = build_figure(state)
    assert sum(fig.data[0].link.value) == 480000


def test_audio_transcripts_written_and_short(state):
    out = state.out_dir
    en = open(f"{out}/briefing_en.txt", encoding="utf-8").read()
    hi = open(f"{out}/briefing_hi.txt", encoding="utf-8").read()
    assert len(en.split()) <= 180
    assert "5 thousand 8 hundred" not in en and "5 thousand 800 rupees" in en
    assert "प्रिया" in hi and "5,800" in hi


def test_report_contains_key_facts(state):
    html = open(state.outputs["report"], encoding="utf-8").read()
    assert "Held until Plan A settles" in html
    tokens = ("₹5,800", "₹1,64,800", "₹1,59,000", "₹2,91,000", "letter_PA-B-SURGERY.pdf", "Audio briefing",
              "requires authorization for physiotherapy beyond 10 sessions", "100/100", "0/100")
    for token in tokens:
        assert token in html, token


def test_lakh_words():
    assert lakh_words(D(450000)) == "4 lakh 50 thousand rupees"
    assert lakh_words(D(291000)) == "2 lakh 91 thousand rupees"
    assert lakh_words(D(5800)) == "5 thousand 800 rupees"
    assert lakh_words(D(0)) == "zero rupees"


def test_offline_audio_prefers_local_engines():
    from duco.agent.nodes.outputs import _engines

    assert _engines("offline")[:2] == ("say", "pyttsx3")
    assert _engines("online")[0] == "gemini"
