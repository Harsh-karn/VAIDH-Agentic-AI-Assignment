# VAIDH Agentic AI Developer Assignment

An integrated, permission-aware legal-matter agentic prototype covering **Tasks 1–5** over the supplied `VAIDH_Agentic_AI_Data_230` dataset (230 court records, 8 precomputed NLP units, 2 RAG retrieval profiles, Aster Components client story, `R01`–`R03` investigation questions, and 12 common benchmark regression cases).

## Requirements
- Python `>= 3.10`
- `numpy>=1.24` (from `VAIDH_Agentic_AI_Data_230/requirements.txt`)
- Optional: `sentence-transformers` only if encoding brand-new free-text RAG queries with `BAAI/bge-m3`.
- No paid API key, GPU, or model training is required. Copy `.env.example` to `.env` to use a live free-tier LLM (`GEMINI_API_KEY` or `OPENAI_API_KEY`/Ollama). When no API key is set, the runtime uses the clearly labelled `offline-mock-v1` backend.

## Setup & Data Verification
```bash
python -m pip install -r VAIDH_Agentic_AI_Data_230/requirements.txt
python VAIDH_Agentic_AI_Data_230/verify_data.py
```

## Launch the Interactive Web UI
```bash
python app.py
# Open http://127.0.0.1:8501
```
The UI uses Python stdlib `http.server` and connects directly to the exact same `vaidh_agent` modules as the CLI benchmark adapters, using isolated state under `.runtime/ui_demo/`.

## Reproducible Experiment & Benchmark Commands
```bash
# Full unit test suite (Phases 1–8)
python -m unittest discover -s tests -v

# Task 1: 4 orchestration strategies (T1-SIMPLE & T1-COMPLEX + replanning)
python run_task1_experiments.py

# Task 2: 4 memory/context strategies + 2 model configs (restart + confidentiality)
python run_task2_experiments.py

# Task 3: 4 investigation strategies on R01 & R02 (+ R03 evolving context)
python run_task3_experiments.py

# Task 4: reactive, proactive & adaptive workflows + E02/E05/E08 + fault recovery
python run_task4_experiments.py

# Task 5: 36-run common benchmark + 4 evaluators + prompt rollback + ablation + budget + results.csv
python run_task5_experiments.py
```

## Direct Common Benchmark Adapter Commands
```bash
cd VAIDH_Agentic_AI_Data_230/common
python check.py --output ../../.runtime/baseline.json --agent python ../../baseline_adapter.py
python check.py --output ../../.runtime/proposed.json --agent python ../../agent_adapter.py
python check.py --only C10 C12 --repeat 3 --output ../../.runtime/base3.json --agent python ../../baseline_adapter.py
python check.py --only C10 C12 --repeat 3 --output ../../.runtime/proposed3.json --agent python ../../agent_adapter.py
```

## Key Safeguards & Firewall
- **Evaluation-only separation:** `common/expected.json` and `research/reference_evidence.json` are never accessed by the agent, tools, memory, or prompt optimiser.
- **Reset vs. restart resume:** `StateStore.reset()` cleanly wipes a run directory between cases/trials; instantiating `StateStore(run_dir)` after a worker restart preserves committed tool receipts (`tool_ledger`), tombstones (`deleted` memories), consumed one-shot faults, and `event_cursor`.
- **Matter + visibility permissions:** Both checks must pass on every read, memory retrieval, context assembly, and snapshot export (`matter_shared`, `team_internal`, `lawyer_private`). Blocked attempts are logged separately from `policy_violations`.

## Repository Structure
- `vaidh_agent/` — core package: `config.py`, `models.py`, `tracing.py`, `permissions.py`, `store.py`, `research.py`, `llm.py`, `tools.py`, `benchmark.py`, `baseline_agent.py`, `orchestration.py`, `memory.py`, `investigation.py`, `workflows.py`, `evaluation.py`
- `baseline_adapter.py`, `agent_adapter.py` — CLI benchmark adapters (real subprocess restart)
- `run_task1_experiments.py` … `run_task5_experiments.py` — repeatable experiment runners
- `app.py` — integrated interactive web UI
- `tests/` — unit and integration tests for all phases
- `.runtime/` (gitignored) — generated traces, snapshots, `results_task*.json`, and master `results.csv`

## Honest Limitations & Notes
- Default runs without `.env` API keys use the deterministic `offline-mock-v1` LLM backend for reproducibility and zero-cost verification; live API numbers should be recorded separately once a key is added.
- Reused libraries: Python standard library + `numpy`. All application logic, orchestration, memory, investigation, workflow, evaluation, and UI code were built from scratch in this repository.
