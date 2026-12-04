# DuCO-Agent — Architecture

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
	reconcile -.-> cob;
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
| `validate` | `agent/nodes/validation.py` | — | Re-extract (which documents, which strategy), proceed, or escalate |
| `coverage` | `agent/nodes/coverage.py` | Insurer API client (retry/backoff) | Enrollments, policy terms, year-to-date accumulators |
| `cob` | `agent/nodes/cob.py` | Order-of-benefit rules, adjudicator (calculator) | Primary/secondary per claim and every rupee |
| `reconcile` | `agent/nodes/reconcile.py` | Independent replay | Release results, recompute or escalate |
| `preflight` | `agent/nodes/preflight.py` | Denial audit rules, risk score, insurer pre-auth API | Fix, submit, or hold |
| `fix_packets` | `agent/nodes/preflight.py` | Fixer (facts from documents and adjudication only) | How each finding is resolved |
| `outputs` | `agent/nodes/outputs.py` | ReportLab, Plotly, TTS engines, Jinja2 | — |
| `goal_check` | `agent/nodes/goal_check.py` | — | `done` vs `incomplete` |
| `human_review` | `agent/nodes/goal_check.py` | — | Safe stop with the reasons |

## Loops and limits

| Loop | Trigger | Limit | On exhaustion |
|---|---|---|---|
| validate → extract | Low confidence, totals mismatch, uncoded line, laterality conflict, unsupported CPT | 2 extraction passes | `human_review` |
| Insurer API retry | 429 / 5xx / network error | 3 attempts, exponential backoff | `human_review` |
| reconcile → cob | Conservation, caps, non-negativity or independent replay disagrees | 2 attempts | `human_review` |
| preflight ↔ fix_packets | Any high/medium finding | 3 audit rounds | Outputs produced, packets **not** submitted, goal unmet |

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
the caller falls back:

| Capability | Online | Offline fallback |
|---|---|---|
| Invoice and estimate extraction | Gemini vision, JSON schema | OpenCV + Tesseract + parsers |
| MRI report | pdfplumber (deterministic) | same |
| Request understanding | Gemini, unioned with rules | rules |
| Unknown billing line → CPT | Gemini suggestion, flagged unverified | left uncoded, flagged |
| Letter justification prose | Gemini polish, accepted only if all codes and amounts survive | template |
| Audio | Gemini TTS | gTTS → macOS `say` → pyttsx3 → transcript |

## Testing

| Suite | What it proves |
|---|---|
| `test_cob_golden.py` | Exact INR amounts for both claims, processing order, ledger roll-forward, baseline |
| `test_cob_properties.py` | 300 random cases: conservation, non-negativity, secondary ≤ normal benefit, floater caps |
| `test_extract.py`, `test_coding.py` | OCR/PDF parsing on the real inputs, unreadable-field handling, code inference, LLM fallback |
| `test_mock_insurers.py` | Policy data, 503 retry, enrollments, accumulators |
| `test_graph.py` | End-to-end run, retry and re-extraction loops in the trace, escalation, CLI errors, idempotence |
| `test_preflight.py` | Findings on drafts, fixer clears them, graph loop, primary reference quoted by the secondary |
| `test_outputs.py` | Letter contents per insurer, Sankey totals, audio scripts, report facts |
| `test_ui_smoke.py` | Streamlit dashboard runs the agent and shows ₹5,800 |
