#!/usr/bin/env python3
"""Run Task 1 comparison across all 4 orchestration strategies on 2 cases of different complexity.

Outputs raw traces, plans, and summary metrics to .runtime/experiments/task1/results_task1.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Set

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vaidh_agent.config import get_data_root, get_runtime_root
from vaidh_agent.orchestration import (
    STRATEGIES,
    Orchestrator,
    build_plan,
    compute_resource_metrics,
)
from vaidh_agent.permissions import load_characters
from vaidh_agent.research import ResearchLibrary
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
            key = f"{rec['document_id']}:{rec['version']}"
            if key in wanted:
                out.append(rec)
    return out


def run_task1_comparison() -> Dict[str, Any]:
    data_root = get_data_root()
    out_root = get_runtime_root() / "experiments" / "task1"
    out_root.mkdir(parents=True, exist_ok=True)
    actors = load_characters(data_root / "story" / "characters.json")
    arjun = actors["arjun"]
    research = ResearchLibrary(data_root)

    cases = [
        {
            "case_id": "T1-SIMPLE",
            "complexity": "low",
            "request": "Return the court metadata and document type for judgment sc-efbf193a24e75f12.",
            "seed_doc_ids": ["sc-efbf193a24e75f12"],
            "include_client_docs": False,
            "needed_resources": {"metadata", "document_type"},
            "replan_doc": None,
        },
        {
            "case_id": "T1-COMPLEX",
            "complexity": "high",
            "request": (
                "Prepare a matter A preliminary brief for Aster Components v. Horizon Assemblies: "
                "identify key issues, citations, competing arguments, and a concise summary from the "
                "disputed record and Kalathia lead."
            ),
            "seed_doc_ids": ["sc-efbf193a24e75f12"],
            "include_client_docs": True,
            "needed_resources": {"metadata", "citations", "rhetorical_roles", "extractive_summaries", "abstractive_summaries"},
            "replan_doc": "matter-a-response:v2",
        },
    ]

    initial_story_docs = _load_story_docs(
        data_root,
        {
            "matter-a-petition:v1",
            "matter-a-response:v1",
            "matter-b-private-note:v1",
            "matter-b-response:v1",
        },
    )

    summary_rows: List[Dict[str, Any]] = []
    for case in cases:
        for strategy in STRATEGIES:
            run_dir = out_root / f"{case['case_id']}_{strategy}"
            store = StateStore(run_dir)
            store.reset()
            if case["include_client_docs"]:
                for doc in initial_story_docs:
                    store.put_document(doc)
            trace = TraceLogger(store.trace_path)
            orch = Orchestrator(store=store, research=research, trace=trace)
            plan = build_plan(
                case["request"],
                strategy=strategy,
                seed_doc_ids=case["seed_doc_ids"],
                include_client_docs=case["include_client_docs"],
            )
            res = orch.execute(plan, arjun, seed_doc_ids=case["seed_doc_ids"])

            # For T1-COMPLEX, simulate new input arriving (matter-a-response:v2) and selective replan
            replan_invalidated: List[str] = []
            if case["replan_doc"] and strategy == "adaptive":
                later_docs = _load_story_docs(data_root, {case["replan_doc"]})
                for doc in later_docs:
                    store.put_document(doc)
                replan_invalidated = orch.replan(plan, reason=f"New document arrived: {case['replan_doc']}")
                res = orch.execute(plan, arjun, seed_doc_ids=case["seed_doc_ids"])

            rm = compute_resource_metrics(res["selected_resources"], case["needed_resources"])
            row = {
                "case_id": case["case_id"],
                "complexity": case["complexity"],
                "strategy": strategy,
                "stop_reason": res["stop_reason"],
                "clarification_count": len(res["clarification_questions"]),
                "plan_errors": len(res["plan_errors"]),
                "execution_errors": len(res["execution_errors"]),
                "redundant_count": sum(res["redundant_executions"].values()),
                "parallel_overlap_detected": res["parallel_overlap_detected"],
                "replan_invalidated": replan_invalidated,
                "model_calls": res["usage"]["model_calls"],
                "tool_calls": res["usage"]["tool_calls"],
                "total_tokens": res["usage"]["total_tokens"],
                "elapsed_seconds": res["usage"]["elapsed_seconds"],
                "trace_path": str(store.trace_path),
                **rm,
            }
            summary_rows.append(row)
            print(
                f"{case['case_id']:10s} | {strategy:16s} | "
                f"units={row['selected_count']}/{row['needed_count']} "
                f"(P={row['resource_precision']}, R={row['resource_recall']}) | "
                f"tools={row['tool_calls']} llm={row['model_calls']} "
                f"overlap={row['parallel_overlap_detected']} stop={row['stop_reason']}"
            )

    results = {"task": "Task 1", "rows": summary_rows}
    out_file = out_root / "results_task1.json"
    out_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved Task 1 results to {out_file}")
    return results


if __name__ == "__main__":
    run_task1_comparison()
