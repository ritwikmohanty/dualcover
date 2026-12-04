# DuCO-Agent Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build DuCO-Agent — a LangGraph agent that ingests 4 multi-modal mock inputs, coordinates benefits across two mock insurers, computes exact INR payouts, red-teams the claim packets, and emits letters, a Sankey cost flow, bilingual audio and an HTML report.

**Architecture:** Deterministic core (pydantic models, Decimal COB engine, FastAPI mock insurers) wrapped by a LangGraph state machine whose nodes call tools (OCR/Gemini vision, code lookup, insurer client, calculator, renderers) and loop through validators. Gemini is optional; every LLM call has an offline path.

**Tech Stack:** Python 3.12, LangGraph, pydantic v2, FastAPI + httpx TestClient, google-genai, OpenCV + pytesseract, pdfplumber, Pillow, ReportLab, Jinja2, Plotly (+kaleido), gTTS/pyttsx3, Typer + Rich, Streamlit, pytest + hypothesis, ruff.

**Spec:** `docs/superpowers/specs/2026-12-04-duco-agent-design.md`

## Global Constraints

- Python `>=3.12,<3.13`; venv at `.venv`; deps in `pyproject.toml`.
- All money is `decimal.Decimal`, quantized to `Decimal("1")` with `ROUND_HALF_UP` after every adjudication step. LLM output never feeds arithmetic except as extracted line amounts that pass validation.
- `DUCO_MODE=auto|online|offline` (default `auto`); `GEMINI_API_KEY`, `GEMINI_MODEL` (default `gemini-2.5-flash`) read from env / `.env`; `.env` git-ignored, `.env.example` committed.
- Golden numbers (spec §9) are test-locked: PT A 15,200 / B 9,000 / Priya 5,800; surgery B 2,91,000 / A 1,59,000 / Aarav 0 (Plan B floater shared with Priya's PT); family OOP 5,800; no-coordination 1,64,800.
- Commits: Conventional Commits, no `Co-Authored-By` trailers, never push. One branch per task below, each branched from the previous one.
- `make demo` must succeed offline with no key.

## Review Focus

1. Gemini key present but API errors/quota/invalid JSON → node falls back to offline path, trace records `fallback`, run still completes. (Task 4 test `test_gemini_failure_falls_back`.)
2. OCR misreads an amount so line items don't sum to the total → validator triggers re-extraction with alternate preprocessing; if still inconsistent, run ends with `needs_human_review` rather than paying on a wrong number. (Task 6 test `test_inconsistent_totals_escalates`.)
3. Primary pays everything or the claim exceeds both plans' caps → secondary pays ≥ 0, patient pays ≥ 0, conservation holds. (Task 5 hypothesis test.)
4. Missing/unreadable input file → CLI exits code 2 with a one-line message naming the file. (Task 6 test `test_missing_input_message`.)
5. Running twice in one process → accumulators reset per run (ledger built fresh from mock API), identical results. (Task 6 test `test_rerun_idempotent`.)

---

### Task 0: Repository bootstrap (on `main`)

**Files:** Create `pyproject.toml`, `Makefile`, `.gitignore`, `.env.example`, `README.md` (stub), `CONTRIBUTING.md`, `scripts/hooks/pre-push`, `scripts/install-hooks.sh`, `duco/__init__.py`, `tests/__init__.py`; add spec + this plan.

- [ ] Create `.venv` with `python3.12 -m venv .venv`; install `-e .[dev]`; `pytest -q` → "no tests ran" (exit 5 acceptable).
- [ ] `scripts/hooks/pre-push` rejects any push whose remote ref is `refs/heads/main` (exit 1, message "Direct pushes to main are blocked — open a PR"). `install-hooks.sh` sets `git config core.hooksPath scripts/hooks`. Verify: `echo "refs/heads/x 0 refs/heads/main 0" | scripts/hooks/pre-push origin url; echo $?` → `1`.
- [ ] Commit `chore: initialize repository with tooling and design docs`.

### Task 1: Mock multi-modal inputs — `feature/mock-inputs`

**Files:** Create `scripts/generate_inputs.py`, `inputs/{priya_pt_invoice.png,aarav_mri_report.pdf,surgeon_estimate.jpg,user_query.txt}`, `tests/test_inputs.py`.

**Interfaces:** Produces `generate_all(out_dir: Path) -> dict[str, Path]` and the four files (content per spec §6; invoice amounts printed as `Rs. 3,000` / `Rs. 27,000` / `Rs. 30,000`; handwriting via `Bradley Hand` if present else default font; crumple = displacement noise + shading + ±2° rotation; estimate JPEG quality 70 with slight perspective).

- [ ] Test: `test_inputs_exist_and_typed` (PNG/PDF/JPEG magic bytes), `test_invoice_has_no_codes` (generator's source text list contains no `97161`/`97110`), `test_query_verbatim` (file text == brief text).
- [ ] Implement, run `python scripts/generate_inputs.py`, tests pass, eyeball images.
- [ ] Commits: `feat(inputs): add mock input generator`, `chore(inputs): add generated mock input files`, `test(inputs): verify mock inputs`.

### Task 2: Domain models + mock insurer APIs — `feature/mock-insurer-apis`

**Files:** Create `duco/models.py`, `duco/mock_insurers/{__init__,data,app}.py`, `duco/insurers/client.py`, `tests/test_mock_insurers.py`.

**Interfaces (Produces):**
- `models.py`: `LineItem(description, cpt: str|None, units: int, amount: Decimal, icd10: list[str])`; `ClinicalDocument(kind: Literal["pt_invoice","mri_report","surgeon_estimate"], patient: Literal["priya","aarav"], line_items, findings: list[str], laterality: str|None, service_dates: list[date], total: Decimal, raw_text: str, source: Literal["gemini","ocr","pdf"], confidence: float)`; `Claim(claim_id, patient, kind: Literal["outpatient_pt","surgery"], service_date: date, line_items, total, icd10: list[str], sessions: int)`; `PlanPolicy(plan_id: Literal["A","B"], insurer: str, sum_insured, deductible, plan_share: Decimal, oop_max, pt_sublimit, preauth_cpts: set[str], pt_preauth_session_threshold: int|None)`; `Enrollment(plan_id, member: str, relationship: Literal["employee","dependent"], member_id: str)`; `MemberAccumulator(deductible_met, oop_met)`; `Ledger(member: dict[(plan,member)->MemberAccumulator], floater_used: dict[plan->Decimal])` with `copy()`.
- FastAPI app `create_app(fail_first_eligibility: bool = True) -> FastAPI` routes: `GET /{insurer}/eligibility/{member}`, `GET /{insurer}/policy`, `GET /{insurer}/accumulators/{member}`, `POST /{insurer}/preauth` (returns ref `PA-<insurer>-<n>`). Insurer2 eligibility returns 503 on first call per app instance. Data exactly spec §8 (Priya A deductible_met 4,000).
- `InsurerClient(app_or_base_url, max_retries=3, backoff=0.05)` methods `eligibility(insurer, member) -> list[Enrollment]`, `policy(insurer) -> PlanPolicy`, `accumulators(insurer, member) -> MemberAccumulator`, `submit_preauth(insurer, payload: dict) -> str`; records each attempt via optional `on_event(dict)` callback.

- [ ] Tests: `test_policy_values_match_spec` (A: 500000/10000/0.80/60000/25000/{29888,29881}/10; B: 300000/15000/0.90/50000/15000/{29888,29881}/None); `test_eligibility_retry_after_503` (client returns enrollments, events show 1 failure + 1 success); `test_priya_accumulator_A_4000`.
- [ ] Implement; tests pass.
- [ ] Commits: `feat(models): add domain models`, `feat(mock-insurers): add FastAPI mock insurer service with fault injection`, `feat(insurers): add retrying insurer client`, `test(...)`.

### Task 3: COB engine — `feature/cob-logic`

**Files:** Create `duco/cob/{__init__,primacy,adjudicator}.py`, `tests/test_cob_golden.py`, `tests/test_cob_properties.py`, `docs/COB_RULES.md`.

**Interfaces (Produces):**
- `determine_order(patient: str, enrollments: list[Enrollment]) -> CobOrder(primary: str, secondary: str|None, rule: str, citation: str)`; rule text cites NAIC non-dependent/dependent rule.
- `normal_benefit(claim, policy, acc: MemberAccumulator, floater_used: Decimal, deductible_credit: Decimal) -> PlanPayment(plan_id, role, allowed, deductible_applied, coinsurance, cost_share, normal_benefit, paid, steps: list[str])` — algorithm spec §9 steps 1–5 (sub-limit only for `outpatient_pt`).
- `adjudicate_claim(claim, order, policies: dict[str,PlanPolicy], ledger: Ledger) -> ClaimResult(claim_id, patient, billed, primary: PlanPayment, secondary: PlanPayment|None, patient_pays, citation)`; deductible credit for secondary = `ledger[(primary_plan, member)].deductible_met` after primary posts; posts deductible/oop/floater to ledger for both plans.
- `adjudicate_all(claims, enrollments, policies, ledger) -> list[ClaimResult]` (sorted by service_date); `no_coordination_baseline(claims, enrollments, policies, ledger) -> Decimal`.

- [ ] Golden tests with spec §9 claims/ledger: `test_pt_golden` (15200, 9000, 5800, A primary), `test_surgery_golden` (291000, 159000, 0, B primary), `test_family_total` (5800), `test_baseline_164800`, `test_primacy_citations`.
- [ ] Property tests (hypothesis, billed 0–20,00,000, random accumulators): conservation `primary+secondary+patient == billed`; all ≥ 0; `secondary.paid <= secondary.normal_benefit`; `paid <= sum_insured - floater_used`.
- [ ] Implement; all pass. Write `docs/COB_RULES.md` with the formulas and the worked example.
- [ ] Commits: `feat(cob): add primacy determination`, `feat(cob): add adjudicator with deductible credit and caps`, `test(cob): lock golden numbers and invariants`, `docs(cob): document COB rules`.

### Task 4: Multi-modal intake — `feature/intake-agent`

**Files:** Create `duco/llm/gemini.py`, `duco/extract/{__init__,preprocess,image_ocr,pdf_reader,transcript,gemini_vision,parsers}.py`, `duco/coding/{__init__,lookup}.py`, `tests/test_extract.py`, `tests/test_coding.py`.

**Interfaces (Produces):**
- `GeminiClient.from_env() -> GeminiClient|None`; `.generate_json(prompt: str, schema: type[BaseModel], images: list[Path] = []) -> BaseModel`; `.generate_text(prompt) -> str`; `.tts(text, lang) -> bytes|None`. Raises `LLMUnavailable` on any failure.
- `preprocess(img_path, variant: Literal["standard","aggressive"]) -> np.ndarray` (grayscale, deskew, denoise, adaptive threshold; aggressive adds morphology + upscale 2×).
- `extract_document(path: Path, kind, llm: GeminiClient|None, variant="standard") -> ClinicalDocument` — Gemini first if available, fallback OCR/pdfplumber, `source` set accordingly.
- `parse_query(text) -> QueryIntent(goals: list[str], insurers: list[str], patients: list[str])` — keyword offline, Gemini online. Goals: `primacy_surgery`, `primacy_pt`, `oop_estimate`, `preauth_letters`.
- `resolve_codes(doc: ClinicalDocument, llm) -> ClinicalDocument` — curated table (spec §7) by fuzzy match on description/findings (rapidfuzz ≥ 85), LLM fallback for unknowns, unknown stays `None` and is reported.

- [ ] Tests (offline, using generated inputs): `test_invoice_ocr_total_30000_lines_3000_27000_sessions_12`; `test_mri_findings_acl_meniscus_right`; `test_estimate_codes_29888_350000_29881_100000`; `test_query_goals_all_four`; `test_codes_pt_97161_97110_m5450`; `test_codes_knee_s83511a_s83241a`; `test_gemini_failure_falls_back` (fake client raising `LLMUnavailable` → `source=="ocr"`).
- [ ] Implement; tests pass.
- [ ] Commits: `feat(llm): add Gemini client wrapper`, `feat(extract): add OCR/PDF/transcript extractors`, `feat(coding): add CPT/ICD-10 resolver`, `test(extract): ...`.

### Task 5: Agent graph + CLI — `feature/agent-graph`

**Files:** Create `duco/agent/{__init__,state,graph,trace}.py`, `duco/agent/nodes/{planner,extraction,validation,coverage,cob,reconcile,goal_check}.py`, `duco/cli.py`, `tests/test_graph.py`.

**Interfaces (Produces):**
- `DucoState` (pydantic): `inputs_dir, mode, intent, documents: dict[str,ClinicalDocument], claims, validation_issues: list[str], extraction_attempts: dict[str,int], enrollments, policies, order: dict[claim_id,CobOrder], results: list[ClaimResult], baseline: Decimal, reconciled: bool, preflight: list[Finding], packets: list[PreauthPacket], outputs: dict[str,Path], status: Literal["running","done","needs_human_review"], trace: list[TraceEvent]`.
- `TraceEvent(node, kind: Literal["start","tool","decision","retry","fallback","loop","end"], message, ms, data: dict)`.
- `build_graph() -> CompiledGraph`; `run(inputs_dir: Path, mode: str, out_dir: Path, on_event=None) -> DucoState`.
- Edges: planner → extraction → validation —(issues & attempts<2)→ extraction (variant aggressive) | (issues & attempts≥2)→ goal_check(needs_human_review) | ok → coverage → cob → reconcile —(fail & <2)→ cob | ok → preflight (Task 6, stub passthrough here) → outputs (Task 7, stub) → goal_check → END.
- Validation checks: line sum == total (±0); every CPT has an ICD-10; MRI laterality == estimate laterality (right); claims built: PT (priya, 2026-11-20, 12 sessions), surgery (aarav, 2026-12-18).
- CLI: `duco run --inputs inputs --out outputs --mode auto` prints Rich trace + summary; exit 2 with message for missing inputs.

- [ ] Tests: `test_end_to_end_offline` (status done, golden payouts, trace contains a `retry` event from the 503 and a `decision` for each primacy); `test_inconsistent_totals_escalates` (corrupt OCR via monkeypatch → status needs_human_review after 2 loops); `test_missing_input_message`; `test_rerun_idempotent`.
- [ ] Implement; tests pass.
- [ ] Commits: `feat(agent): add state and trace`, `feat(agent): add nodes`, `feat(agent): wire LangGraph with validation loops`, `feat(cli): add duco run`, `test(agent): ...`.

### Task 6: Denial pre-flight — `feature/denial-preflight`

**Files:** Create `duco/preflight/{__init__,rules,fixer,packet}.py`, modify `duco/agent/graph.py` (replace stub), `tests/test_preflight.py`.

**Interfaces (Produces):**
- `PreauthPacket(packet_id, insurer, plan_id, role: Literal["primary","secondary"], purpose: Literal["preauth_surgery","retro_auth_pt","secondary_claim_pt"], patient, cpts, icd10, clinical_summary: str, attachments: list[str], cob_disclosure: bool, primary_eob_ref: str|None)`.
- `build_packets(state) -> list[PreauthPacket]` → initially 3 packets (B preauth surgery, A preauth surgery secondary, B secondary claim PT) and deliberately minimal (no attachments, no COB disclosure).
- `audit(packet, policy, state) -> list[Finding(code, severity: Literal["high","medium","low"], message, fix: str)]`; rules: `PREAUTH_REQUIRED`, `DX_PROCEDURE_MISMATCH`, `MISSING_MEDICAL_NECESSITY` (no MRI attachment / summary lacks findings), `MISSING_COB_DISCLOSURE`, `MISSING_PRIMARY_EOB` (secondary without EOB), `PT_SESSION_LIMIT` (A, sessions 12 > 10 → requires retro-auth packet).
- `risk_score(findings) -> int` (high 30, medium 15, low 5, capped 100).
- `fix(packets, findings, state) -> list[PreauthPacket]` (adds attachments, disclosure, EOB ref, creates `retro_auth_pt` packet for A). Graph loops audit→fix until no high/medium findings or 3 iterations; trace records before/after scores; final 4 packets submitted via `InsurerClient.submit_preauth` → refs stored.
- [ ] Tests: `test_initial_packets_flagged` (finds PT_SESSION_LIMIT, MISSING_COB_DISCLOSURE, MISSING_PRIMARY_EOB, MISSING_MEDICAL_NECESSITY); `test_fixer_clears_findings` (score → 0, 4 packets, retro_auth_pt present); `test_graph_preflight_loop_in_trace`.
- [ ] Implement; tests pass. Commits: `feat(preflight): add packet builder and audit rules`, `feat(preflight): add fixer and risk scoring`, `feat(agent): wire pre-flight loop`, `test(preflight): ...`.

### Task 7: Multi-modal outputs — `feature/multi-modal-outputs`

**Files:** Create `duco/outputs/{__init__,breakdown,letters,sankey,audio,report}.py`, `duco/outputs/templates/{letter.md.j2,report.html.j2,briefing_en.txt.j2,briefing_hi.txt.j2}`, modify output node in graph, `tests/test_outputs.py`.

**Interfaces (Produces):** `render_breakdown(state, out) -> Path` (JSON + Markdown table); `render_letters(state, out, llm) -> list[Path]` (4 PDFs + .md; LLM polishes clinical justification only, facts from state; offline template); `render_sankey(state, out) -> tuple[Path,Path]` (HTML + PNG; nodes: each claim → Plan B/Plan A/Family, values golden); `render_audio(state, out, llm) -> dict[str,Path]` (en+hi scripts → Gemini TTS → gTTS → pyttsx3; always writes transcripts even if no audio engine works); `render_report(state, out) -> Path` (self-contained HTML embedding sankey, table, letters, audio, trace, pre-flight before/after).
- Letters content per spec §12 (member/policy IDs `I1-PRI-0001`/`I2-AAR-0001` etc., provider, dates, code table, justification citing MRI findings, COB statement, attachments, signature, disclaimer).
- Audio script ≤ 180 words EN, plain language, states who pays what and next steps.
- [ ] Tests: `test_letters_contain_codes_and_cob` (each PDF text via pdfplumber contains its CPTs/ICDs, insurer name, "Coordination of Benefits"); `test_sankey_values_sum_to_billed`; `test_audio_transcripts_written_and_short`; `test_report_contains_family_total_5800`.
- [ ] Implement; tests pass; open report in browser and inspect. Commits: `feat(outputs): ...` per renderer, `test(outputs): ...`.

### Task 8: Streamlit UI — `feature/streamlit-ui`

**Files:** Create `app/streamlit_app.py`, `.streamlit/config.toml`, `tests/test_ui_smoke.py`.
- Tabs: Inputs (thumbnails + extracted fields), Agent Trace (timeline, retries/fallbacks/loops highlighted), Breakdown, Cost Flow, Pre-flight (before→after risk), Letters (preview + download), Audio (players + transcripts). Sidebar: mode, Gemini key status, Run button; streams trace via `on_event`.
- [ ] Test: `test_app_runs` with `streamlit.testing.v1.AppTest` (no exception, clicking Run sets status done). Verify visually with `make ui` in the browser pane. Commit `feat(ui): add Streamlit dashboard`.

### Task 9: Docs — `docs/readme-and-architecture`

**Files:** Rewrite `README.md` (what, quickstart, offline/online, results table, screenshots, git workflow), create `docs/ARCHITECTURE.md` (graph diagram in Mermaid, node table, loops, fallbacks).
- [ ] Verify: fresh `make setup && make test && make demo` passes; commit `docs: add README and architecture guide`.
