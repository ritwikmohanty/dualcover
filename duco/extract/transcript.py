"""Understand the user's voice-to-text request."""

from __future__ import annotations

import re

from duco.llm.gemini import LLMUnavailable
from duco.models import QueryIntent

_PRIMACY = re.compile(r"pays?\s+first|primary|which\s+(plan|insurance)", re.I)
_SURGERY = re.compile(r"surgery|operat|knee|acl", re.I)
_PT = re.compile(r"physical\s+therapy|physio|\bPT\b|her\s+bills|bills", re.I)
_OOP = re.compile(r"out\s+of\s+(our\s+)?(own\s+)?pocket|how\s+much|cost\s+us", re.I)
_PREAUTH = re.compile(r"pre-?\s?auth|prior\s+auth|authori[sz]ation", re.I)


def parse_query_rules(text: str) -> QueryIntent:
    goals = []
    if _PRIMACY.search(text):
        if _SURGERY.search(text):
            goals.append("primacy_surgery")
        if _PT.search(text):
            goals.append("primacy_pt")
    if _OOP.search(text):
        goals.append("oop_estimate")
    if _PREAUTH.search(text):
        goals.append("preauth_letters")
    insurers = [i for i, pat in (("insurer1", r"insurer\s*1|plan\s*a\b"), ("insurer2", r"insurer\s*2|plan\s*b\b"))
                if re.search(pat, text, re.I)]
    patients = [p for p in ("priya", "aarav") if p in text.lower()]
    if re.search(r"\b(my|i)\b", text, re.I) and "aarav" not in patients:
        patients.append("aarav")  # the transcript is spoken by Aarav
    concerns = ["claim rejection"] if re.search(r"reject|denial|denied", text, re.I) else []
    return QueryIntent(goals=goals, insurers=insurers, patients=patients, concerns=concerns, source="rules")


def parse_query(text: str, llm=None) -> QueryIntent:
    rules = parse_query_rules(text)
    if llm is None:
        return rules
    try:
        intent = llm.generate_json(
            "Decompose this patient request into goals. Allowed goals: primacy_surgery (which plan pays first for "
            "the surgery), primacy_pt (which plan pays first for the physical therapy bills), oop_estimate "
            "(out-of-pocket amount), preauth_letters (pre-authorization letters). insurers: insurer1/insurer2. "
            "patients: priya/aarav (the speaker is Aarav). concerns: short phrases.\n\nRequest:\n" + text,
            QueryIntent,
        )
    except LLMUnavailable:
        return rules
    # Union with the rule-based reading so a model omission can never drop a goal the user asked for.
    intent.goals = list(dict.fromkeys([*intent.goals, *rules.goals]))
    intent.insurers = list(dict.fromkeys([*intent.insurers, *rules.insurers]))
    intent.patients = list(dict.fromkeys([*intent.patients, *rules.patients]))
    intent.source = "gemini"
    return intent
