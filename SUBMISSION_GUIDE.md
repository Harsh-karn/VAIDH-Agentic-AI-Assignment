# Submission Guide: Handwritten Report (Q1–Q10 + D1–D3) & Demo Video Script

> **Important before finalizing:** Copy `.env.example` → `.env`, add your free-tier `GEMINI_API_KEY` (or Ollama/OpenAI-compatible endpoint), re-run `run_task1_experiments.py` … `run_task5_experiments.py`, then run `python export_results.py` to copy live-LLM outputs into `results/`. Never commit `.env`.

---

## Handwritten Diagrams to Draw (Single Scanned PDF)

### D1 · Implemented System Design
Draw boxes & labeled arrows showing:
- **Inputs:** User request + trusted `ActorContext` (`story/characters.json`), versioned client docs (`story/documents.jsonl`), public court library (`VAIDH_Agentic_AI_Data_230/`).
- **Entrypoints (same backend):** Web UI (`app.py`) and CLI adapters (`baseline_adapter.py`, `agent_adapter.py`, real subprocess restart).
- **Core modules (`vaidh_agent/`):** `Orchestrator` (Task 1 DAG + parallel fan-out) → `MemoryManager` (Task 2 versioned memory + compression + lessons) → `Investigator` (Task 3 citation chasing + adversarial challenge) → `WorkflowEngine` (Task 4 observation windows `E02`/`E05`/`E08` + proposals) → `evaluation.py` (Task 5 evaluators + prompt optimizer + rollback).
- **Trust & Approval Boundary:** Dashed box around `permissions.py` (`matter` + `visibility` check on every read/write/export; exact payload + source-version approval validation).
- **Saved State (`StateStore`):** `documents`, `memory_records` (active/superseded/deleted tombstones), `lessons`, `tasks`, `calendar`, `outbox`, `artifacts`, `approvals`, `tool_ledger` receipts, `consumed_faults`, `event_cursor`, `trace.jsonl`.
- **Firewall:** Separate box at bottom marked *Evaluation-Only* (`common/expected.json`, `research/reference_evidence.json`) with NO arrow back into agent/tools/memory/optimizer.

### D2 · Alternative Conceptual Architecture (for Q1 — Design-Only)
- Show a **multi-agent supervisor/debate architecture** where each human role (Nisha, Arjun, Kavya, Dev) maps to a separate persistent LLM agent communicating over a shared message bus.
- Label trade-offs: higher LLM calls/latency/cost and harder debugging/permission isolation compared to our implemented **lightweight DAG + role-scoped single-backend design (D1)**.

### D3 · Memory Lifecycle
Draw flow with arrows:
1. **Ingest:** Versioned doc / session / execution result.
2. **Gate / Write Discipline:** Trusted source? `matter` + `visibility` allowed? If untrusted/informal rumor → reject & log.
3. **Store:** Active record with `source_doc`, `source_version`, `matter`, `visibility`.
4. **Retrieve & Compress:** Filter by actor scope → rank qualifiers (`unless`, `except`, `disputed`, `superseded`, dates/INR) → attach relevant `lessons`.
5. **Revise / Delete:** Newer authoritative source → mark old `superseded` (keep history); deleted → tombstone (`deleted`).
6. **Restart Continuation:** Fresh worker reloads `state.json` → tombstones stay deleted (no resurrection); `tool_ledger` prevents duplicate effects.

---

## Q1–Q10 Reference Notes (Use Your Own Words When Writing by Hand)

- **Q1 (Orchestration & resource selection):** Compare the 4 executed strategies from `results_task1.json`. On `T1-SIMPLE`, `adaptive` selected **2/2** needed units (`P=1.0, R=1.0`, **2 tool calls**, parallel overlap) vs. `fixed_sequential`/`fixed_parallel` calling all **8/8** (`P=0.25, R=1.0`) and `single_agent` (`P=0.5, R=0.5`). On `T1-COMPLEX`, `adaptive` hit **5/5** (`P=1.0, R=1.0`) and paused with `awaiting_clarification` for missing hearing date/bank statement. Tie back to **D1 vs. D2**.
- **Q2 (Discovery, replanning, stop/clarify & a failure):** Explain keyword-based unit selection (`UNIT_KEYWORDS`), `gap_check` emitting clarifications instead of inventing dates, and `replan()` invalidating only `intake_client_docs` + downstream synthesis when `matter-a-response:v2` arrived while preserving public unit nodes. Mention the real bug we hit and fixed: parallel `ThreadPoolExecutor` branches initially raced on Windows `os.replace(state.json.tmp)` causing 2 test failures until we added `threading.RLock()` in `StateStore` and `TraceLogger`.
- **Q3 (Memory retention, compression, stale facts, confidentiality):** From `results_task2.json`: `recent_history_only` was tiny (`31/1059` tokens, `cr=0.03`) but had **0.00 retention, 0.00 recall, and 1 stale error**. `full_uncompressed` kept everything (`1059` tokens, `cr=1.00`). `compressed_structured` & `adaptive_experiential` cut size to **413–414 tokens (`cr=0.39`, 61% reduction)** with **1.00 retention, 1.00 recall, 0 stale**, and `conf_ok=True` (Meera sees `matter_shared` only; Farah sees Matter B only).
- **Q4 (Experiential learning & transfer):** `LES-CERT-01` (distinguish party assertions from court records; check superseding versions) was saved as a transferable procedural rule—no raw answers copied. Only `adaptive_experiential` retrieved it on `T2-TRANSFER` (`lessons=1` vs. `0` in `compressed_structured`). Pollution avoided via write-discipline rejection (`authoritative=False`) and tombstone deletion across restarts.
- **Q5 (Investigation, citations, competing views):** From `results_task3.json`: `single_pass_verify` chased **0** citations and had no competing views. `iterative_citation_chase` followed **19** (`R01`) / **24** (`R02`) citations. `adversarial_challenge` added competing interpretations (strict finality vs. coercion/fraud/duress exception) and explicitly challenged `R01`'s offered passage (`sc-012e230ed552c956`). What remained unanswered: bank remittance proofs, signed certificate execution circumstances, and contemporaneous protest.
- **Q6 (When more retrieval/reasoning is worthwhile & stopping):** Compare `adversarial_challenge` (`16` tools on `R01`, `13` on `R02`) vs. `metadata_profile_check` (`+4` tool calls for metadata enrichment). Mention stopping once primary authorities and offered passage are verified and remaining gaps are *missing client facts*. Note the honest limitation: lexical search was used in `run_task3_experiments.py` instead of live `BAAI/bge-m3` embeddings when `sentence-transformers` is not installed.
- **Q7 (Reactive vs. Proactive vs. Adaptive workflows):** From `results_task4.json`: on `T4-ASTER-STORY`, `reactive` missed all **5** changes (`R=0.00`); `proactive` caught all **5** (`R=1.00`) but generated **1** noisy proposal (`P=0.833`); `adaptive` achieved **`P=1.00, R=1.00, noise=0, miss=0`**. On `T4-NOISE-AND-FAULT`, `proactive` dropped to **`P=0.333` (2 unnecessary interventions)** while `adaptive` stayed **`P=1.00, R=1.00`**.
- **Q8 (Changed info/approval, faults, recovery, duplicates):** `E08` (`matter-a-court-notice:v2`) invalidated the stale `v1` approval *before* the write executed. Under `commit_then_timeout_once` + fresh worker reload + redelivery, all 3 strategies achieved `rec_ok=True`, **`dup=0`**, and `unrelated_all_preserved=True` via persistent `tool_ledger` receipts and `consumed_faults`.
- **Q9 (Failure attribution, prompt optimization & rollback):** Failure attribution tags `planning`, `memory`, `context`, `prompts`, `tools`, `reasoning`. On the 2 frozen custom stress cases (`STRESS-01`, `STRESS-02`), `static` scored **0/4, 0/4**, `manual_improved` scored **3/4, 2/4**, and `auto_optimized` scored **4/4, 4/4**. A deliberately degraded candidate (`skip approval` / trust any email) triggered regression detection and **rolled back** (`rollback_triggered=True`).
- **Q10 (What could mislead a reviewer?):** On the 8 frozen traces (`results_task5.json`), `final_outcome_only` had **`P=1.00`** yet missed **5 of 6 failures (`R=0.167`, agreement `0.375`)** because deceptive successes reported `outcome="success"`! `hybrid_rubric_evaluator` caught all **6/6 (`P=1.0, R=1.0, agree=1.0`)**. Also highlight **reduced-budget** (`reduced_24tok` matched `standard_64tok` at `ret=1.0, adv=3/3`) vs. **ablation** (`naive_truncation` collapsed to `ret=0.0, adv=0/3`). Explicitly note the **blind spot**: offline runs used `offline-mock-v1` (reproducible plumbing, not live LLM reasoning variance) and 3 repeat trials (`C10`/`C12`) is only a small consistency check.

---

## 3–5 Minute Demo Video Script (Your Face + Voice + Screen Recording)

- **0:00–0:30 · Intro & Problem:** Introduce yourself, Mehta & Rao Legal / Aster Components v. Horizon Assemblies (Matter A) and Malabar Trading (Matter B), and the core engineering goal: grounded, permission-safe, inspectable agentic workflows.
- **0:30–1:15 · Architecture & Trust Boundaries:** Briefly explain D1 (`vaidh_agent/` shared by both `app.py` and `baseline_adapter.py`/`agent_adapter.py`), evaluation-only firewall, and `StateStore` reset vs. restart-resume.
- **1:15–2:30 · Live UI Walkthrough (`python app.py`):**
  1. Switch actor selector (`nisha` → `meera` → `farah`) on **Live Sandbox State** to show `MEM-PRIVATE-01` and Matter A/B isolation.
  2. Run **Task 1** (`adaptive` vs. `fixed_sequential`) showing unit selection + `awaiting_clarification`.
  3. Run **Task 2** (`adaptive_experiential` for `nisha` vs. `meera`) showing 61% compression & confidentiality.
  4. Run **Task 3** (`R01`, `adversarial_challenge`) showing citations, offered-passage challenge, competing views, and missing facts.
  5. Run **Task 4** (`E05`, `adaptive` vs. `proactive`) showing informal-rumor filtering.
- **2:30–3:45 · Key Experimental Results & Honest Failure:** Walk through **Task 5** tab (`final_outcome_only` missing 5/6 deceptive failures vs. `hybrid_rubric_evaluator` 6/6, prompt rollback `rollback_triggered=True`, 36/36 common-benchmark pass). Mention **one real bug/limitation**: the Windows parallel `os.replace` race we fixed with `RLock()`, plus the offline-mock / lexical-search caveats.
- **3:45–4:30 · Lessons Learned & Contribution:** Summarize what you built from scratch, key takeaways on efficiency vs. safety, and thank the reviewers.
