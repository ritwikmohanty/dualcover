"""Plain-language audio briefing in English and Hindi.

Engines are tried in order until one works. Online: Gemini TTS → gTTS → macOS ``say`` → pyttsx3. Offline: local
engines first (``say`` → pyttsx3), gTTS only as a last resort.
Transcripts are always written, so the briefing is available even if no speech engine is.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from duco.llm.gemini import LLMUnavailable
from duco.models import inr
from duco.outputs.breakdown import lakh_words

DEFAULT_ENGINES = ("gemini", "gtts", "say", "pyttsx3")


def _amt(x) -> str:
    return lakh_words(x)


def _results(state):
    sx = next(r for r in state.results if r.kind == "surgery")
    pt = next(r for r in state.results if r.kind == "outpatient_pt")
    return sx, pt


def script_en(state) -> str:
    sx, pt = _results(state)
    return (
        "Hi Priya and Aarav. Here is your insurance plan, in plain words. "
        f"First, Aarav's knee surgery. It is estimated at {_amt(sx.billed)}. "
        f"Aarav's own work policy, Plan {sx.primary.plan_id}, pays first: {_amt(sx.primary.paid)}. "
        f"Priya's policy, Plan {sx.secondary.plan_id}, then pays the rest: {_amt(sx.secondary.paid)}. "
        f"So Aarav pays {_amt(sx.patient_pays)}. "
        f"Next, Priya's physiotherapy bill of {_amt(pt.billed)}. "
        f"Priya's own policy, Plan {pt.primary.plan_id}, pays first: {_amt(pt.primary.paid)}. "
        f"Aarav's policy then adds {_amt(pt.secondary.paid)}. Priya pays {_amt(pt.patient_pays)}. "
        f"Altogether, your family pays {_amt(state.family_oop)}, instead of {_amt(state.baseline)} "
        "if you only used one plan for each bill. "
        "What to do next: we have prepared four letters. Before the surgery date, send the surgery approval "
        "requests to Insurer 2 first, then to Insurer 1. Send Priya's physiotherapy approval request to Insurer 1, "
        "and once Insurer 1 has paid, send her second claim to Insurer 2 with Insurer 1's settlement letter. "
        "Keep every bill and receipt. Take care, and good luck with the surgery."
    )


def script_hi(state) -> str:
    sx, pt = _results(state)

    def r(x) -> str:
        return f"{inr(x).lstrip('₹')} रुपये"

    return (
        "नमस्ते प्रिया और आरव। यह आपकी बीमा योजना का आसान सारांश है। "
        f"पहले, आरव की घुटने की सर्जरी। इसका अनुमानित खर्च {r(sx.billed)} है। "
        f"आरव की अपनी कंपनी की पॉलिसी, प्लान {sx.primary.plan_id}, पहले भुगतान करेगी: {r(sx.primary.paid)}। "
        f"बाकी {r(sx.secondary.paid)} प्रिया की पॉलिसी, प्लान {sx.secondary.plan_id}, देगी। "
        f"आरव को अपनी जेब से {r(sx.patient_pays)} देने होंगे। "
        f"अब, प्रिया का फिज़ियोथेरेपी बिल, {r(pt.billed)}। "
        f"प्रिया की अपनी पॉलिसी, प्लान {pt.primary.plan_id}, पहले {r(pt.primary.paid)} देगी। "
        f"फिर आरव की पॉलिसी {r(pt.secondary.paid)} देगी। प्रिया को {r(pt.patient_pays)} देने होंगे। "
        f"कुल मिलाकर, आपके परिवार को केवल {r(state.family_oop)} देने होंगे, "
        f"जबकि दोनों पॉलिसियों का तालमेल न करने पर {r(state.baseline)} देने पड़ते। "
        "आगे क्या करें: हमने चार पत्र तैयार किए हैं। सर्जरी से पहले, पहले इंश्योरर 2 को और फिर इंश्योरर 1 को "
        "मंज़ूरी का पत्र भेजें। प्रिया की फिज़ियोथेरेपी की मंज़ूरी का पत्र इंश्योरर 1 को भेजें, और दूसरा क्लेम "
        "इंश्योरर 1 के सेटलमेंट पत्र के साथ इंश्योरर 2 को भेजें। सभी बिल और रसीदें संभाल कर रखें। धन्यवाद।"
    )


def _speak(engine: str, text: str, lang: str, base: Path, llm) -> Path:
    if engine == "gemini":
        if llm is None:
            raise RuntimeError("offline")
        path = base.with_suffix(".wav")
        voice = "Kore" if lang == "en" else "Aoede"
        try:
            path.write_bytes(llm.tts(text, voice=voice))
        except LLMUnavailable as exc:
            raise RuntimeError(str(exc)) from exc
        return path
    if engine == "gtts":
        from gtts import gTTS

        path = base.with_suffix(".mp3")
        gTTS(text=text, lang=lang, tld="co.in" if lang == "en" else "com").save(str(path))
        return path
    if engine == "say":
        if not shutil.which("say"):
            raise RuntimeError("say not available")
        voice = {"en": "Rishi", "hi": "Lekha"}[lang]
        aiff = base.with_suffix(".aiff")
        subprocess.run(["say", "-v", voice, "-o", str(aiff), text], check=True, capture_output=True, timeout=120)
        if shutil.which("ffmpeg"):
            mp3 = base.with_suffix(".mp3")
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(aiff), str(mp3)], check=True, timeout=120)
            aiff.unlink(missing_ok=True)
            return mp3
        return aiff
    if engine == "pyttsx3":
        import pyttsx3

        path = base.with_suffix(".wav")
        tts = pyttsx3.init()
        tts.save_to_file(text, str(path))
        tts.runAndWait()
        if not path.exists() or path.stat().st_size == 0:
            raise RuntimeError("pyttsx3 produced no audio")
        return path
    raise ValueError(engine)


def render_audio(state, out: Path, llm=None, engines: tuple[str, ...] = DEFAULT_ENGINES) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    result: dict = {"transcripts": {}, "audio": {}, "engine": {}, "errors": []}
    for lang, script in (("en", script_en(state)), ("hi", script_hi(state))):
        tpath = out / f"briefing_{lang}.txt"
        tpath.write_text(script, encoding="utf-8")
        result["transcripts"][lang] = tpath
        for engine in engines:
            try:
                result["audio"][lang] = _speak(engine, script, lang, out / f"briefing_{lang}", llm)
                result["engine"][lang] = engine
                break
            except Exception as exc:  # try the next engine
                result["errors"].append(f"{lang}/{engine}: {str(exc)[:120]}")
    return result
