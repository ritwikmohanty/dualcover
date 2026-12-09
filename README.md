# DuCO-Agent

**An agentic, multi-modal Coordination-of-Benefits assistant for dual-covered families.**

Priya and Aarav Sen each have an employer health policy and are enrolled as dependents on each other's plan.
Aarav needs ACL reconstruction (₹4,50,000), and Priya has an unpaid physiotherapy bill (₹30,000). DuCO-Agent:

1. reads their four documents: a crumpled scanned invoice, an MRI PDF, a phone photo of the surgeon's estimate and a voice transcript;
2. queries both insurers' APIs;
3. works out which plan pays first and the exact rupees each party pays;
4. red-teams the claim packets for denial risk and fixes them;
5. writes the pre-authorization letters, a cost-flow diagram, a bilingual audio briefing and a report.

| | Without coordination | **With DuCO-Agent** |
|---|---:|---:|
| Aarav: knee surgery ₹4,50,000 | ₹1,50,000 | **₹0** |
| Priya: physiotherapy ₹30,000 | ₹14,800 | **₹5,800** |
| **Family out of pocket** | **₹1,64,800** | **₹5,800** |
| Claim-denial risk (pre-flight score) | 100 / 100 | **0 / 100** |

![Cost flow](docs/assets/cost_flow.png)

---

## Quick start

Requirements: macOS or Linux, **Python 3.12**, Tesseract, poppler (`brew install python@3.12 tesseract poppler`).

```bash
make setup     # .venv + dependencies + git hooks
make test      # 94 tests: golden INR amounts, invariants, OCR, agent loops, outputs, UI
make demo      # full agent run → outputs/
make ui        # web app at http://localhost:8501 (upload documents or use the sample case)
```

**What the web app accepts.** Every upload is opened and checked before the run, and problems are reported on its
card in plain words. The run button stays disabled until all four inputs are usable.

| Input | Accepted | Handling |
|---|---|---|
| Invoice, surgeon's estimate | PNG, JPG, HEIC, WEBP, TIFF, BMP, PDF | Phone photos are turned upright from EXIF; photos over 3000 px are scaled down; a scanned PDF keeps its original page image, other PDFs are rendered at 200 dpi; extra pages are flagged |
| MRI / radiology report | PDF with a text layer, scanned PDF, or a photo | Text layer when present, otherwise OCR at 300 dpi |
| Your request | Typed, a `.txt` transcript (UTF-8, UTF-16 or Windows-1252), or a voice note recorded or uploaded (WAV, MP3, M4A, OGG, WEBM, AAC, FLAC) | Voice notes are transcribed by Gemini into the request box, where they can be edited. Tick boxes add any goal the text leaves out |

Low-resolution photos get a warning. Damaged, empty, password-protected or unsupported files get a reason. A card
left empty can use the sample file, and the samples can be downloaded as a zip to try the upload path.

**Online vs offline.** `cp .env.example .env` and add a `GEMINI_API_KEY` to turn on Gemini for:
- vision extraction
- request understanding
- polishing the letter prose
- natural TTS

With no key, every step falls back to local OCR, rules and templates. The demo never breaks, and the money
math is identical in both modes. Each Gemini call times out after `GEMINI_TIMEOUT_S` (default 45 s); an overloaded model is retried twice
and then skipped for the rest of the run, so a busy model costs one fallback, not a stalled run. Force a mode with `--mode offline|online` or `DUCO_MODE`.

```bash
.venv/bin/duco run --inputs inputs --out outputs --mode auto
```

## Deploy (Streamlit Community Cloud)

The repo is ready to deploy as is: `requirements.txt` installs this project, and `packages.txt` installs Tesseract and
poppler on the server.

1. On [share.streamlit.io](https://share.streamlit.io), create an app from this repository, branch `main`, main file
   `app/streamlit_app.py`. Under **Advanced settings**, choose **Python 3.12**.
2. In **Secrets**, add:
   ```toml
   GEMINI_API_KEY = "your-key"
   GEMINI_MODEL = "gemini-2.5-flash"
   GEMINI_TIMEOUT_S = "25"
   ```
   Without a key the app still runs fully offline (OCR, templates, gTTS audio).
3. If you set a key, limit who can open the app: every visitor spends your Gemini quota.

Each run writes to its own folder, so several people can use the deployed app at once. Vercel is not suitable: the
agent needs system OCR binaries and a long-running server.

## What you get (`outputs/`)

| File | What it is |
|---|---|
| `report.html` | One-page report: headline numbers, Sankey, step-by-step math, letters, audio, pre-flight, trace |
| `letter_PA-B-SURGERY.pdf` | Pre-auth to **Insurer2 (primary)** for CPT 29888 + 29881 |
| `letter_PA-A-SURGERY.pdf` | Pre-auth to **Insurer1 (secondary)**, quoting the primary reference and deductible credit |
| `letter_RA-A-PT.pdf` | Retrospective authorization to Insurer1 for PT sessions 11–12 (found by the pre-flight) |
| `letter_CL-B-PT.pdf` | Secondary PT claim to Insurer2, **held** until Insurer1 settles (EOB enclosed on receipt) |
| `cost_flow.html / .png` | Interactive and static Sankey of who pays what |
| `briefing_en.mp3`, `briefing_hi.mp3` | ~60-second plain-language audio in English and Hindi (+ transcripts) |
| `breakdown.json / .md` | Every adjudication step, with the rule cited |
| `trace.json` | Every node, tool call, retry, fallback, loop and decision |

<p float="left">
  <img src="docs/assets/report.png" width="49%" alt="HTML report">
  <img src="docs/assets/letter_retro_auth_pt.png" width="49%" alt="Retrospective authorization letter">
</p>

## How it works

```mermaid
graph TD
  planner --> extract --> validate
  validate -. "inconsistent → re-extract (aggressive OCR)" .-> extract
  validate -. "still inconsistent" .-> human_review
  validate --> coverage
  coverage -. "API down after retries" .-> human_review
  coverage --> cob --> reconcile
  reconcile -. "figures do not reconcile" .-> human_review
  reconcile --> preflight
  preflight -. "blocking findings" .-> fix_packets --> preflight
  preflight --> outputs --> goal_check
```

- **Planner:** turns the transcript into goals: which plan pays first for each bill, out-of-pocket amounts and pre-auth letters. The run finishes only when all goals are met.
- **Extraction (multi-modal):**
  - Gemini vision with schema-constrained JSON when a key is set.
  - Otherwise OpenCV cleanup (lighting flattening, deskew, table-rule removal) feeds Tesseract.
  - pdfplumber reads the MRI report's text layer; a scanned or photographed report is read with OCR.
  - CPT/ICD-10 codes are inferred from descriptions (97161, 97110 → M54.50; MRI findings → S83.511A, S83.241A).
- **Validator (reflection):** checks that line items sum to totals, every CPT has a supporting diagnosis, the knee side matches across documents and confidence is high enough.
  - On a live run the crumpled invoice fails this check: one amount is unreadable.
  - The agent re-extracts that invoice with aggressive preprocessing and it then passes.
  - A retry never throws away what an earlier reading got right: a field one reading cannot make out is taken from
    another reading of the same document (the previous attempt, or standard OCR when the retry used aggressive
    cleanup), but only when those readings agree.
  - If a document still can't be fixed, the run escalates to human review. It never guesses. In the web app the
    review page asks for exactly what is missing (for example the planned surgery date), records it in
    `corrections.json` next to the inputs, and continues the run; the trace marks the value as supplied by the reviewer.
- **Coverage:** retrying client for the FastAPI mock insurers. Insurer2 deliberately returns a 503 once, so you can see the retry in the trace.
- **COB engine:** deterministic `Decimal` math (see [docs/COB_RULES.md](docs/COB_RULES.md)) covering:
  - which plan pays first (NAIC rule: your employer's plan before your spouse's)
  - deductible credit across the two plans
  - coinsurance, out-of-pocket caps and the PT sub-limit
  - **shared family sum insured**: Priya's PT claim on Plan B reduces what Plan B has left for Aarav's surgery.
- **Reconciler (critic):** checks that every claim's payments add up exactly to the bill, nothing is negative, every cap holds, each billed amount matches its source document and the accumulator ledger moved by exactly what was paid. Any mismatch stops the run for human review.
- **Denial pre-flight (red team):** an auditor reviews the draft packets the way an insurer would. It finds 8 issues (risk 100/100), including:
  - Plan A's 10-session limit, which Priya's 12 sessions exceed
  - missing medical-necessity justification
  - undisclosed other coverage
  - a missing primary settlement letter (EOB)

  A fixer resolves them using only facts from the documents, and the auditor re-checks: risk 0/100. Primary packets are submitted first so the secondary letters can quote their references.
  Priya's secondary claim to Insurer2 needs Insurer1's settlement letter, which does not exist yet, so the agent **holds** that packet rather than inventing one: 3 packets are submitted, and all 4 letters are written.
- **Outputs:** letters, Sankey, audio and report. Gemini may polish the letter prose, but its version is used only if every code and amount survives unchanged.

More detail: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Design principles

- **The LLM never does arithmetic.** It reads and writes text; Python computes the money, and tests lock it.
- **Never guess silently.** Low-confidence fields lower the confidence score and trigger a retry; unresolved issues stop the run.
- **Works without network.** Every LLM call has an offline path, and the trace records each fallback.
- **Explainable.** Every amount traces back to a calculation step and a cited rule.

## Repository workflow

- Feature branches merged through pull requests, one per feature:
  - `feature/mock-inputs`, `feature/mock-insurer-apis`, `feature/cob-logic`, `feature/intake-agent`
  - `feature/agent-graph`, `feature/denial-preflight`, `feature/multi-modal-outputs`, `feature/streamlit-ui`
  - `docs/readme-and-architecture`
- [Conventional Commits](https://www.conventionalcommits.org/).
- A versioned `pre-push` hook (`scripts/hooks/pre-push`, installed by `make setup`) blocks direct pushes to `main`. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Project layout

```
duco/
  agent/        LangGraph state, trace, graph and nodes
  extract/      OpenCV + Tesseract, pdfplumber, Gemini vision, transcript parsing
  coding/       CPT / ICD-10 resolver
  insurers/     retrying insurer API client
  mock_insurers/ FastAPI mock of Insurer1 and Insurer2
  cob/          order-of-benefit rules and adjudicator
  preflight/    packet drafting, denial audit rules, fixer
  outputs/      breakdown, letters, Sankey, audio, HTML report
  llm/          Gemini wrapper
app/            Streamlit dashboard
scripts/        mock input generator, git hooks
inputs/         the four mock inputs
tests/          94 tests (pytest + hypothesis + Streamlit AppTest)
```

> All people, providers, policies and identifiers are fictitious. Decision support only; amounts follow the
> mock policy terms.

## Author

Designed and built by [Ritwik Mohanty](https://github.com/ritwikmohanty).
