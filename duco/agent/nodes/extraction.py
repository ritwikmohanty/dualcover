"""Multi-modal extraction + clinical coding (re-runs only the documents the validator flagged)."""

from __future__ import annotations

from pathlib import Path

from langgraph.runtime import Runtime

from duco.agent.state import DOC_FILES, DucoState, RunContext
from duco.agent.trace import Tracer
from duco.coding import resolve_codes
from duco.extract import extract_document


def extract_documents(state: DucoState, runtime: Runtime[RunContext]) -> dict:
    t = Tracer("extraction", runtime.context.on_event)
    attempt = state.extraction_attempts + 1
    pending = [k for k in DOC_FILES if k not in state.documents or k in state.extraction_variant]
    t.log("start", f"Extraction pass {attempt}: {', '.join(pending)}")
    docs = dict(state.documents)
    for kind in pending:
        variant = state.extraction_variant.get(kind, "standard")
        path = Path(state.inputs_dir) / DOC_FILES[kind]
        doc = extract_document(path, kind, llm=runtime.context.llm, variant=variant)
        for note in doc.notes:
            if "fallback" in note.lower():
                t.log("fallback", f"{kind}: {note}")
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
