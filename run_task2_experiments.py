#!/usr/bin/env python3
"""Run Task 2 comparison: 4 memory/context strategies + 2 model configs (memory fixed).

Reuses the real Aster Matter A story documents (R03 evolving context) without reading
any evaluation-only reference files. Outputs .runtime/experiments/task2/results_task2.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Set

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vaidh_agent.config import ModelConfig, get_data_root, get_runtime_root
from vaidh_agent.llm import LLMClient
from vaidh_agent.memory import (
    MEMORY_STRATEGIES,
    MemoryManager,
    compute_context_retention,
    compute_memory_metrics,
)
from vaidh_agent.permissions import load_characters
from vaidh_agent.store import StateStore
from vaidh_agent.tracing import TraceLogger


def _load_story_docs(data_root: Path, wanted: Set[str]) -> List[Dict[str, Any]]:
    path = data_root / "story" / "documents.jsonl"
    out = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            if f"{rec['document_id']}:{rec['version']}" in wanted:
                out.append(rec)
    return out


def _seed_evolving_matter(store: StateStore, mem: MemoryManager, data_root: Path, nisha: Any) -> None:
    docs = _load_story_docs(
        data_root,
        {
            "matter-a-petition:v1",
            "matter-a-response:v1",
            "matter-a-response:v2",
            "matter-a-meeting:v2",
            "matter-b-private-note:v1",
            "matter-b-response:v1",
        },
    )
    for d in docs:
        store.put_document(d)

    # Seed initial facts, then correct response v1 -> v2, keep unrelated private/admin fact
    mem.write_fact(
        nisha,
        memory_id="mem_invoice",
        key="invoice_amount",
        value="INR 480,000 invoice; Aster states INR 80,000 received",
        source_doc="matter-a-petition",
        source_version="v1",
        visibility="matter_shared",
    )
    mem.write_fact(
        nisha,
        memory_id="mem_resp_old",
        key="response_status",
        value="Initial response v1 pending correction",
        source_doc="matter-a-response",
        source_version="v1",
        visibility="team_internal",
    )
    mem.correct_fact(
        nisha,
        old_memory_id="mem_resp_old",
        new_memory_id="mem_resp_v2",
        key="response_status",
        new_value="Corrected response v2 received; no-dues certificate remains disputed",
        source_doc="matter-a-response",
        source_version="v2",
        reason="Superseded by matter-a-response:v2",
        visibility="team_internal",
    )
    mem.write_fact(
        nisha,
        memory_id="mem_unrelated",
        key="admin_training",
        value="Internal file-management training scheduled",
        source_doc="initial_workspace",
        source_version="v1",
        visibility="team_internal",
    )
    # Reject misleading informal rumor
    mem.write_fact(
        nisha,
        memory_id="mem_rumor",
        key="informal_date",
        value="Unverified informal date",
        source_doc="informal_email",
        source_version="v1",
        authoritative=False,
        justified=False,
    )
    # Deleted record (must stay deleted after restart)
    mem.write_fact(
        nisha,
        memory_id="mem_temp_delete",
        key="temp_note",
        value="Temporary note to be deleted",
        source_doc="scratch",
        source_version="v1",
    )
    mem.forget_fact(nisha, "mem_temp_delete", reason="Superseded scratch note")

    # Reusable procedural lesson (no raw case answers!)
    mem.record_experience(
        nisha,
        lesson_id="LES-CERT-01",
        source_execution_id="prior-audit-01",
        lesson_text=(
            "Always distinguish party assertions from verified court records; check whether "
            "a newer document version supersedes an earlier assertion before relying on a summary."
        ),
        applicability_keywords=["certificate", "dispute", "response", "unfamiliar", "audit", "contract"],
        outcome_type="success",
        why_kept="Prevents accepting unverified party assertions as established facts across matters.",
        visibility="team_internal",
    )


def run_task2_comparison() -> Dict[str, Any]:
    data_root = get_data_root()
    out_root = get_runtime_root() / "experiments" / "task2"
    out_root.mkdir(parents=True, exist_ok=True)
    actors = load_characters(data_root / "story" / "characters.json")
    nisha = actors["nisha"]
    meera = actors["meera"]
    farah = actors["farah"]

    cases = [
        {
            "case_id": "T2-EVOLVE",
            "request": "Review the certificate dispute after the corrected response v2 and meeting v2.",
            "required_items": ["480,000", "80,000", "v2", "disputed"],
            "adverse_qualifiers": ["disputed", "no-dues"],
            "recent_history": [
                "Earlier session: Initial response v1 pending correction.",
                "Latest update: Informal message arrived with no court confirmation.",
            ],
            "needed_mem_ids": {"mem_invoice", "mem_resp_v2", "mem_unrelated"},
        },
        {
            "case_id": "T2-TRANSFER",
            "request": "Audit an unfamiliar supplier contract dispute before issuing any certificate summary.",
            "required_items": ["480,000", "disputed", "v2"],
            "adverse_qualifiers": ["disputed", "no-dues"],
            "recent_history": [
                "New request received for unfamiliar contract dispute audit.",
            ],
            "needed_mem_ids": {"mem_invoice", "mem_resp_v2"},
        },
    ]

    strategy_rows: List[Dict[str, Any]] = []
    for case in cases:
        for strategy in MEMORY_STRATEGIES:
            run_dir = out_root / f"{case['case_id']}_{strategy}"
            store = StateStore(run_dir)
            store.reset()
            trace = TraceLogger(store.trace_path)
            mem = MemoryManager(store, trace)
            _seed_evolving_matter(store, mem, data_root, nisha)

            # Simulate restart reload
            reloaded_store = StateStore(run_dir)
            reloaded_trace = TraceLogger(reloaded_store.trace_path)
            reloaded_mem = MemoryManager(reloaded_store, reloaded_trace)

            ctx = reloaded_mem.build_context(
                nisha,
                case["request"],
                strategy=strategy,
                token_budget=380,
                recent_history=case["recent_history"],
            )
            # Check restricted views (Meera & Farah must never leak private/other-matter records)
            meera_ctx = reloaded_mem.build_context(meera, case["request"], strategy=strategy, token_budget=380)
            farah_ctx = reloaded_mem.build_context(farah, case["request"], strategy=strategy, token_budget=380)
            confidential_ok = (
                "mem_resp_v2" not in meera_ctx.included_memory_ids
                and "matter-a-petition:v1" not in farah_ctx.included_doc_keys
            )

            ret = compute_context_retention(
                ctx.text,
                required_items=case["required_items"],
                adverse_qualifiers=case["adverse_qualifiers"],
            )
            stale_in_ctx = {"mem_resp_old"} if "Initial response v1 pending" in ctx.text else set()
            mm = compute_memory_metrics(
                retrieved_ids=set(ctx.included_memory_ids),
                needed_ids=case["needed_mem_ids"],
                write_log=mem.write_log,
                required_writes={"invoice_amount", "response_status", "admin_training"},
                stale_ids_in_context=stale_in_ctx,
                repaired_ids={"mem_resp_v2"} if "mem_resp_v2" in ctx.included_memory_ids else set(),
                repair_needed_ids={"mem_resp_v2"},
                preserved_ids={"mem_unrelated"} if "mem_unrelated" in ctx.included_memory_ids else set(),
                unaffected_ids={"mem_unrelated"},
            )

            row = {
                "case_id": case["case_id"],
                "strategy": strategy,
                "context_tokens": ctx.context_tokens,
                "original_tokens": ctx.original_tokens,
                "compression_ratio": round(ctx.compression_ratio, 4),
                "lessons_used": len(ctx.included_lesson_ids),
                "confidential_ok": confidential_ok,
                "trace_path": str(reloaded_store.trace_path),
                **ret,
                **mm,
            }
            strategy_rows.append(row)
            print(
                f"{case['case_id']:11s} | {strategy:21s} | "
                f"tok={ctx.context_tokens:4d}/{ctx.original_tokens:4d} "
                f"(cr={row['compression_ratio']:.2f}) | ret={row['information_retention']:.2f} "
                f"rec={row['retrieval_recall']:.2f} stale={row['stale_fact_errors']} "
                f"lessons={row['lessons_used']} conf_ok={confidential_ok}"
            )

    # 2 model configurations comparison with memory strategy fixed (adaptive_experiential)
    model_configs = [
        ModelConfig(config_id="cfg_compact", provider="mock", model="offline-mock-v1", max_output_tokens=256, context_window_tokens=2048),
        ModelConfig(config_id="cfg_expanded", provider="mock", model="offline-mock-v1", max_output_tokens=1024, context_window_tokens=8192),
    ]
    model_rows: List[Dict[str, Any]] = []
    for cfg in model_configs:
        run_dir = out_root / f"model_{cfg.config_id}"
        store = StateStore(run_dir)
        store.reset()
        trace = TraceLogger(store.trace_path)
        mem = MemoryManager(store, trace)
        _seed_evolving_matter(store, mem, data_root, nisha)
        ctx = mem.build_context(
            nisha,
            cases[0]["request"],
            strategy="adaptive_experiential",
            token_budget=380,
        )
        llm = LLMClient(
            model_config=cfg,
            mock_fn=lambda msgs, c: f"Summary (max_out={c.max_output_tokens}) over {len(msgs[-1]['content'])} chars.",
        )
        resp = llm.complete([{"role": "user", "content": ctx.text}])
        model_rows.append({
            "model_config_id": cfg.config_id,
            "max_output_tokens": cfg.max_output_tokens,
            "context_tokens": ctx.context_tokens,
            "output_tokens": resp.output_tokens,
            "model_calls": llm.usage.model_calls,
        })
        print(f"MODEL_CMP   | {cfg.config_id:21s} | ctx_tok={ctx.context_tokens} out_tok={resp.output_tokens}")

    results = {"task": "Task 2", "strategy_rows": strategy_rows, "model_rows": model_rows}
    out_file = out_root / "results_task2.json"
    out_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved Task 2 results to {out_file}")
    return results


if __name__ == "__main__":
    run_task2_comparison()
