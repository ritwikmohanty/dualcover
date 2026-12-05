# DuCO-Agent architecture

## The graph

Generated from the compiled LangGraph (`default_graph().get_graph().draw_mermaid()`). Dotted edges are conditional.

```mermaid
graph TD;
	__start__([start]):::first
	__start__ --> planner;
	planner --> extract;
	extract --> validate;
	validate -.-> extract;
	validate -.-> coverage;
	validate -.-> human_review;
	coverage -.-> cob;
	coverage -.-> human_review;
	cob --> reconcile;
	reconcile -.-> preflight;
	reconcile -.-> human_review;
	preflight -. fix .-> fix_packets;
	fix_packets --> preflight;
	preflight -.-> outputs;
	outputs --> goal_check;
	goal_check --> __end__([end]);
	human_review --> __end__;
```

## Nodes

| Node | Module | Tools it uses | Decides |
|---|---|---|---|
| `planner` | `agent/nodes/planner.py` | Gemini or rules transcript parser | Goals to satisfy, plan of steps |
| `extract` | `agent/nodes/extraction.py` | Gemini vision · OpenCV + Tesseract · pdfplumber · CPT/ICD resolver | Structured documents with confidence |
| `validate` | `agent/nodes/validation.py` | (rules only) | Re-extract (which documents, which strategy), proceed, or escalate |
| `coverage` | `agent/nodes/coverage.py` | Insurer API client (retry/backoff) | Enrollments, policy terms, year-to-date accumulators |
| `cob` | `agent/nodes/cob.py` | Order-of-benefit rules, adjudicator (calculator) | Primary/secondary per claim and every rupee |
| `reconcile` | `agent/nodes/reconcile.py` | Cross-check against documents and the accumulator ledger | Release results or escalate |
| `preflight` | `agent/nodes/preflight.py` | Denial audit rules, risk score, insurer pre-auth API | Fix, submit, or hold |
| `fix_packets` | `agent/nodes/preflight.py` | Fixer (facts from documents and adjudication only) | How each finding is resolved |
| `outputs` | `agent/nodes/outputs.py` | ReportLab, Plotly, TTS engines, Jinja2 | (none) |
| `goal_check` | `agent/nodes/goal_check.py` | (rules only) | `done` vs `incomplete` |
| `human_review` | `agent/nodes/goal_check.py` | (rules only) | Safe stop with the reasons; the web app asks for the missing value and re-runs with `corrections.json` |

## Loops and limits

| Loop | Trigger | Limit | On exhaustion |
|---|---|---|---|
| validate → extract | Low confidence, totals mismatch, uncoded line, laterality conflict, unsupported CPT, missing date | 2 extraction passes; a retry keeps fields other readings agree on | `human_review` |
| Insurer API retry | 429 / 5xx / network error | 3 attempts, exponential backoff | `human_review` |
| preflight ↔ fix_packets | Any high/medium finding | 3 audit rounds | Outputs produced, packets **not** submitted, goal unmet |

The reconciler is deliberately **not** a loop: adjudication is deterministic, so re-running it would return the same
numbers. If any check fails, the run stops for human review instead of reporting figures that may be wrong. It checks:

- every claim's payments sum exactly to the bill, and none is negative
- the secondary plan never pays more than its normal benefit
- each billed amount equals the source document total, and every claim is adjudicated exactly once
- each plan's floater moved by exactly what that plan paid, and never past its sum insured
- each member's deductible ledger moved by exactly the deductible applied, and never past the plan deductible

**Held packets.** The secondary physiotherapy claim to Insurer2 needs Insurer1's settlement letter (EOB). That letter
does not exist until Insurer1 pays, so the fixer never invents one: it marks the packet *held until Plan A settles*,
quotes the expected primary benefit (₹15,200) and lists the EOB as an enclosure to follow. The letter is still
written; the packet is not submitted.

## State

`DucoState` (pydantic) carries:
- the intent and plan
- documents and validation issues
- claims, enrollments, policies and ledgers
- COB orders and results
- packets, findings and risk history
- outputs, goals and status
- an append-only `trace` (LangGraph reducer)

Tools that are not data (the insurer client, the Gemini client and the live event callback) live in the `RunContext`
passed as LangGraph runtime context.

## Online / offline

`DUCO_MODE=auto` uses Gemini when `GEMINI_API_KEY` is set. Every Gemini call raises `LLMUnavailable` on any failure, and
the caller falls back. Calls use the `v1beta` API (the SDK's default `v1` rejects speech settings), time out after
`GEMINI_TIMEOUT_S`, retry an overload (5xx/429) twice, and then skip that model for the rest of the run:

| Capability | Online | Offline fallback |
|---|---|---|
| Invoice and estimate extraction | Gemini vision, JSON schema | OpenCV + Tesseract + parsers |
| MRI report | pdfplumber text layer; OCR when the PDF is a scan or a photo (deterministic) | same |
| Voice-note request (web app) | Gemini transcription into the editable request box | type it or upload a `.txt` |
| Request understanding | Gemini, unioned with rules | rules |
| Unknown billing line → CPT | Gemini suggestion, flagged unverified | left uncoded, flagged |
| Letter justification prose | Gemini polish, accepted only if all codes and amounts survive | template |
| Audio | Gemini TTS → gTTS → macOS `say` → pyttsx3 | macOS `say` → pyttsx3 → gTTS → transcript (local engines first, so offline runs keep data on the machine) |

## Testing

| Suite | What it proves |
|---|---|
| `test_cob_golden.py` | Exact INR amounts for both claims, processing order, ledger roll-forward, baseline |
| `test_cob_properties.py` | 300 random cases: conservation, non-negativity, secondary ≤ normal benefit, floater caps |
| `test_extract.py`, `test_coding.py` | OCR/PDF parsing on the real inputs, unreadable-field handling, code inference, LLM fallback |
| `test_mock_insurers.py` | Policy data, 503 retry, enrollments, accumulators |
| `test_graph.py` | End-to-end run, retry and re-extraction loops in the trace, escalation (incl. missing surgery date, tampered ledger), CLI exit codes, no environment leaks |
| `test_preflight.py` | Findings on drafts, fixer clears them, graph loop, primary reference quoted by the secondary, held claim with no invented EOB |
| `test_outputs.py` | Letter contents per insurer, held-claim wording, audit footer, Sankey totals, audio scripts and engine order, report facts |
| `test_ui_smoke.py` | Streamlit dashboard runs the agent and shows ₹5,800 |
