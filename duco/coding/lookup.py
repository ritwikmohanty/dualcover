"""Clinical code resolution: billing descriptions → CPT, clinical findings → ICD-10-CM.

A curated table is the source of truth. Matching is keyword-first, fuzzy second; the LLM is only consulted for
descriptions the table cannot place, and its suggestions are flagged as unverified.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from rapidfuzz import fuzz

from duco.llm.gemini import LLMUnavailable
from duco.models import ClinicalDocument


@dataclass(frozen=True)
class CptCode:
    code: str
    descriptor: str
    keywords: tuple[str, ...]
    category: str


CPT_TABLE: dict[str, CptCode] = {c.code: c for c in [
    CptCode("97161", "Physical therapy evaluation: low complexity", ("therapy", "evaluat"), "pt"),
    CptCode("97162", "Physical therapy evaluation: moderate complexity", ("moderate", "evaluat"), "pt"),
    CptCode("97163", "Physical therapy evaluation: high complexity", ("high", "evaluat"), "pt"),
    CptCode("97110", "Therapeutic procedure, each 15 minutes; therapeutic exercises", ("therap", "exercis"), "pt"),
    CptCode("97140", "Manual therapy techniques, each 15 minutes", ("manual", "therapy"), "pt"),
    CptCode("97530", "Therapeutic activities, each 15 minutes", ("therapeutic", "activit"), "pt"),
    CptCode("29888", "Arthroscopically aided anterior cruciate ligament repair/augmentation or reconstruction",
            ("acl|anterior cruciate", "reconstruct|repair"), "surgery"),
    CptCode("29881", "Arthroscopy, knee, surgical; with meniscectomy (medial OR lateral)", ("menisc", "ectomy"),
            "surgery"),
]}

ICD10: dict[str, str] = {
    "M54.50": "Low back pain, unspecified",
    "G89.29": "Other chronic pain",
    "S83.511A": "Sprain of anterior cruciate ligament of right knee, initial encounter",
    "S83.512A": "Sprain of anterior cruciate ligament of left knee, initial encounter",
    "S83.241A": "Other tear of medial meniscus, current injury, right knee, initial encounter",
    "S83.242A": "Other tear of medial meniscus, current injury, left knee, initial encounter",
}

# Which diagnosis supports which procedure (medical-necessity linkage used by letters and pre-flight).
CPT_TO_DX_FAMILY = {"29888": "acl", "29881": "meniscus", "97161": "lbp", "97110": "lbp"}


def _norm(s: str) -> str:
    return re.sub(r"[^a-z ]", " ", s.lower().replace("|", "l"))


def match_cpt(description: str, category: str | None = None) -> tuple[str | None, str]:
    """Return (code, method) for a billing description, or (None, reason)."""
    text = _norm(description)
    candidates = [c for c in CPT_TABLE.values() if category is None or c.category == category]
    # Keyword rule; evaluations default to low complexity unless the text says otherwise.
    for c in candidates:
        if all(re.search(k, text) for k in c.keywords):
            if c.code == "97161" and re.search(r"moderate|high", text):
                continue
            return c.code, "keyword"
    best = max(candidates, key=lambda c: fuzz.token_set_ratio(text, _norm(c.descriptor)))
    score = fuzz.token_set_ratio(text, _norm(best.descriptor))
    if score >= 80:
        return best.code, f"fuzzy {score:.0f}"
    return None, f"no confident match (best {best.code} at {score:.0f})"


def diagnoses_for(doc: ClinicalDocument) -> dict[str, str]:
    """Map document evidence to ICD-10 codes keyed by diagnosis family."""
    side = doc.laterality or "right"
    out: dict[str, str] = {}
    evidence = " ".join([*doc.findings, *doc.notes, doc.raw_text]).lower()
    if re.search(r"low back pain|\blbp\b|back pain", evidence):
        out["lbp"] = "M54.50"
        if "chronic" in evidence:
            out["chronic_pain"] = "G89.29"
    if re.search(r"anterior cruciate|\bacl\b", evidence) and re.search(r"tear", evidence):
        out["acl"] = "S83.511A" if side == "right" else "S83.512A"
    if re.search(r"medial menisc", evidence) and re.search(r"tear", evidence):
        out["meniscus"] = "S83.241A" if side == "right" else "S83.242A"
    return out


def resolve_codes(doc: ClinicalDocument, llm=None) -> ClinicalDocument:
    doc = doc.model_copy(deep=True)
    dx = diagnoses_for(doc)
    category = "pt" if doc.kind == "pt_invoice" else "surgery"

    for li in doc.line_items:
        code, method = match_cpt(li.description, category)
        if li.cpt:  # printed on the source document: verify it agrees with its description
            if code and code != li.cpt:
                doc.notes.append(f"Printed CPT {li.cpt} does not match description '{li.description}' (looks like {code})")
            elif code:
                doc.notes.append(f"CPT {li.cpt} verified against description ({method})")
        elif code:
            li.cpt = code
            doc.notes.append(f"Inferred CPT {code} for '{li.description}' ({method})")
        else:
            suggestion = None
            if llm is not None:
                try:
                    suggestion = llm.generate_text(
                        f"Give only the single most likely CPT code (5 digits) for this billing line: {li.description}")
                    found = re.search(r"\b\d{5}\b", suggestion)
                    suggestion = found.group(0) if found else None
                except LLMUnavailable:
                    suggestion = None
            if suggestion:
                li.cpt = suggestion
                doc.notes.append(f"LLM-suggested CPT {suggestion} for '{li.description}' (unverified)")
            else:
                doc.notes.append(f"No code found for '{li.description}' ({method})")
        family = CPT_TO_DX_FAMILY.get(li.cpt or "")
        if family and family in dx:
            li.icd10 = [dx[family]]

    order = ["lbp", "chronic_pain", "acl", "meniscus"]
    doc.diagnoses = [dx[k] for k in order if k in dx]
    return doc
