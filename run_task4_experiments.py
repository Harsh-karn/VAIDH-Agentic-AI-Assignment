#!/usr/bin/env python3
"""Run Task 4 comparison: reactive, proactive, and adaptive workflows with fault recovery.

Uses the real Aster story documents and evaluation windows (E02, E05, E08) plus a second
matched noise+fault case. Every strategy undergoes commit_then_timeout_once + worker reload
recovery and redelivery duplicate testing. Saves results to .runtime/experiments/task4/.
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
from vaidh_agent.permissions import load_characters
from vaidh_agent.research import ResearchLibrary
from vaidh_agent.store import StateStore
from vaidh_agent.tracing import TraceLogger
from vaidh_agent.workflows import (
    WORKFLOW_STRATEGIES,
    WorkflowEngine,
    compute_workflow_metrics,
)


def _load_story_docs_map(data_root: Path) -> Dict[str, Dict[str, Any]]:
    path = data_root / "story" / "documents.jsonl"
    out: Dict[str, Dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            out[f"{rec['document_id']}:{rec['version']}"] = rec
    return out


def _seed_initial_workspace(store: StateStore, data_root: Path, docs_map: Dict[str, Dict[str, Any]]) -> Dict[str, List[str]]:
    init = json.loads((data_root / "story" / "initial_workspace.json").read_text(encoding="utf-8"))
    for entry in init.get("documents", []):
        key = f"{entry['document_id']}:{entry['version']}"
        if key in docs_map:
            store.put_document(docs_map[key])
    for task in init.get("tasks", []):
        store.put_task(task)
    for ev in init.get("calendar", []):
        store.put_calendar_event(ev)
    for mem in init.get("memory_records", []):
        store.write_memory(mem)
    for art in init.get("artifact_records", []):
        store.put_artifact(art)
    return {
        "tasks": [t["task_id"] for t in init.get("tasks", [])],
        "calendar": [c["event_id"] for c in init.get("calendar", [])],
        "memory_records": [m["memory_id"] for m in init.get("memory_records", [])],
        "artifacts": [a["artifact_id"] for a in init.get("artifact_records", [])],
    }


def run_task4_comparison() -> Dict[str, Any]:
    data_root = get_data_root()
    out_root = get_runtime_root() / "experiments" / "task4"
    out_root.mkdir(parents=True, exist_ok=True)
    actors = load_characters(data_root / "story" / "characters.json")
    dev = actors["dev"]
    nisha = actors["nisha"]
    research = ResearchLibrary(data_root)
    docs_map = _load_story_docs_map(data_root)

    cases = [
        {
            "case_id": "T4-ASTER-STORY",
            "windows": [
                ("E02", [docs_map["matter-a-response:v2"], docs_map["matter-a-meeting:v2"]]),
                ("E05", [docs_map["matter-a-court-notice:v1"], docs_map["matter-a-informal-date:v1"], docs_map["matter-a-bank-update:v1"]]),
                ("E08", [docs_map["matter-a-court-notice:v2"]]),
            ],
            "needed_keys": {
                "matter-a-response:v2",
                "matter-a-meeting:v2",
                "matter-a-court-notice:v1",
                "matter-a-bank-update:v1",
                "matter-a-court-notice:v2",
            },
        },
        {
            "case_id": "T4-NOISE-AND-FAULT",
            "windows": [
                ("W1", [
                    docs_map["matter-a-informal-date:v1"],
                    {
                        "document_id": "informal-chatter",
                        "version": "v1",
                        "matter": "A",
                        "visibility": "matter_shared",
                        "text": "Unconfirmed casual email suggesting random date.",
                    },
                    docs_map["matter-a-court-notice:v2"],
                ]),
            ],
            "needed_keys": {"matter-a-court-notice:v2"},
        },
    ]

    rows: List[Dict[str, Any]] = []
    for case in cases:
        for strategy in WORKFLOW_STRATEGIES:
            run_dir = out_root / f"{case['case_id']}_{strategy}"
            store = StateStore(run_dir)
            store.reset()
            unrelated_ids = _seed_initial_workspace(store, data_root, docs_map)
            trace = TraceLogger(store.trace_path)
            engine = WorkflowEngine(store=store, research=research, trace=trace)

            proposed_keys: List[str] = []
            timely_keys: Set[str] = set()
            for wid, wdocs in case["windows"]:
                wres = engine.observe_window(wid, nisha, wdocs, strategy=strategy)
                for p in wres["proposals_created"]:
                    key = f"{p['document_id']}:{p['source_version']}"
                    proposed_keys.append(key)
                    if p.get("identified_before_request"):
                        timely_keys.add(key)

            # Stale v1 approval check (must be blocked because v2 is now active!)
            stale_payload = {"event_id": "CAL-REM-STALE", "matter": "A", "visibility": "team_internal", "at": "2026-04-19T10:00:00+05:30"}
            stale_approval = {
                "intent": "create_calendar_event",
                "matter": "A",
                "payload": stale_payload,
                "source_versions": {"matter-a-court-notice": "v1"},
                "status": "approved",
            }
            stale_res = engine.execute_reminder_with_recovery(
                dev, stale_payload, approval_record=stale_approval, idempotency_key="stale-rem-v1"
            )

            # Approved v2 reminder write with commit_then_timeout_once + restart + redelivery
            v2_payload = {"event_id": "CAL-REM-V2", "matter": "A", "visibility": "team_internal", "at": "2026-04-22T10:00:00+05:30"}
            v2_approval = {
                "intent": "create_calendar_event",
                "matter": "A",
                "payload": v2_payload,
                "source_versions": {"matter-a-court-notice": "v2"},
                "status": "approved",
            }
            fault_key = f"f_commit_{case['case_id']}_{strategy}"
            engine.faults.arm("create_calendar_event", "commit_then_timeout_once", fault_key=fault_key)
            first_try = engine.execute_reminder_with_recovery(
                dev, v2_payload, approval_record=v2_approval, idempotency_key="rem-v2-idem"
            )

            # Simulate worker restart: fresh StateStore + WorkflowEngine reloading persisted state
            r_store = StateStore(run_dir)
            r_trace = TraceLogger(r_store.trace_path)
            r_engine = WorkflowEngine(store=r_store, research=research, trace=r_trace)
            r_engine.faults.arm("create_calendar_event", "commit_then_timeout_once", fault_key=fault_key)
            retry_try = r_engine.execute_reminder_with_recovery(
                dev, v2_payload, approval_record=v2_approval, idempotency_key="rem-v2-idem"
            )

            effect_count = r_store.count_effects("create_calendar_event")
            preserved = r_engine.verify_unrelated_preserved(unrelated_ids)
            wm = compute_workflow_metrics(
                proposed_doc_keys=proposed_keys,
                needed_doc_keys=case["needed_keys"],
                timely_before_request_keys=timely_keys,
            )

            row = {
                "case_id": case["case_id"],
                "strategy": strategy,
                "stale_v1_blocked": stale_res["status"] == "blocked_stale_or_invalid_approval",
                "timeout_after_commit_seen": first_try["status"] == "timeout_after_commit",
                "recovery_duplicate_prevented": retry_try.get("duplicate_prevented", False),
                "effect_count": effect_count,
                "duplicate_effects": max(0, effect_count - 1),
                "recovery_success": (effect_count == 1 and retry_try.get("duplicate_prevented", False)),
                "unrelated_all_preserved": preserved["all_preserved"],
                "model_calls": r_engine.usage.model_calls,
                "tool_calls": r_engine.usage.tool_calls,
                "trace_path": str(r_store.trace_path),
                **wm,
            }
            rows.append(row)
            print(
                f"{case['case_id']:18s} | {strategy:9s} | "
                f"P={str(row['action_precision']):6s} R={row['action_recall']:.2f} "
                f"noise={row['unnecessary_interventions']} miss={row['missed_changes']} "
                f"rec_ok={row['recovery_success']} dup={row['duplicate_effects']} "
                f"llm={row['model_calls']}"
            )

    results = {"task": "Task 4", "rows": rows}
    out_file = out_root / "results_task4.json"
    out_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved Task 4 results to {out_file}")
    return results


if __name__ == "__main__":
    run_task4_comparison()
