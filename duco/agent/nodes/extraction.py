"""Multi-modal extraction + clinical coding (re-runs only the documents the validator flagged)."""

from __future__ import annotations

import json
from pathlib import Path

from langgraph.runtime import Runtime

from duco.agent.state import CORRECTIONS_FILE, DOC_FILES, DucoState, RunContext
from duco.agent.trace import Tracer
from duco.coding import resolve_codes
from duco.extract import FILLABLE, extract_document, fill_missing
from duco.models import ClinicalDocument


def load_corrections(inputs_dir: Path) -> dict[str, dict]:
    """Values a person entered after a run stopped for review, keyed by document kind."""
    path = Path(inputs_dir) / CORRECTIONS_FILE
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {kind: {f: v for f, v in fields.items() if f in FILLABLE} for kind, fields in data.items()
            if kind in DOC_FILES and isinstance(fields, dict)}


def apply_correction(doc: ClinicalDocument, fields: dict) -> tuple[ClinicalDocument, list[str]]:
    data = doc.model_dump()
    data.update(fields)
    fixed = ClinicalDocument.model_validate(data)
    changed = [f"{FILLABLE[f]} = {', '.join(map(str, v)) if isinstance(v, list) else v}"
               for f, v in ((f, getattr(fixed, f)) for f in fields)]
    fixed.notes.append("Supplied by the reviewer: " + "; ".join(changed))
    return fixed, changed


def extract_documents(state: DucoState, runtime: Runtime[RunContext]) -> dict:
    t = Tracer("extraction", runtime.context.on_event)
    attempt = state.extraction_attempts + 1
    pending = [k for k in DOC_FILES if k not in state.documents or k in state.extraction_variant]
    t.log("start", f"Extraction pass {attempt}: {', '.join(pending)}")
    corrections = load_corrections(Path(state.inputs_dir))
    docs = dict(state.documents)
    for kind in pending:
        variant = state.extraction_variant.get(kind, "standard")
        path = Path(state.inputs_dir) / DOC_FILES[kind]
        doc = extract_document(path, kind, llm=runtime.context.llm, variant=variant)
        if kind in state.documents:  # a retry: keep what the earlier reading got right
            doc = fill_missing(doc, [("previous", state.documents[kind])])
        for note in doc.notes:
            if "fallback" in note.lower():
                t.log("fallback", f"{kind}: {note}")
            elif " taken from the " in note or "readings disagree" in note:
                t.log("decision", f"{kind}: {note}")
        if kind in corrections:
            doc, changed = apply_correction(doc, corrections[kind])
            t.log("decision", f"{kind}: applied the reviewer's correction — {'; '.join(changed)}")
        doc = resolve_codes(doc, llm=runtime.context.llm)
        t.log("tool", f"{kind} via {doc.source}"
              + (f" ({variant} preprocessing)" if doc.source == "ocr" else "")
              + (f": {len(doc.findings)} findings → ICD-10 {', '.join(doc.diagnoses)}" if doc.kind == "mri_report"
                 else f": {len(doc.line_items)} lines, total ₹{doc.total:,}")
              + f", confidence {doc.confidence:.2f}",
              kind=kind, source=doc.source, variant=variant, confidence=doc.confidence,
              cpts=[li.cpt for li in doc.line_items], diagnoses=doc.diagnoses, notes=doc.notes)
        docs[kind] = doc
    return {"documents": docs, "extraction_attempts": attempt, "extraction_variant": {}, "trace": t.done()}
