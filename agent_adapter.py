#!/usr/bin/env python3
"""Common CLI benchmark adapter for the proposed VAIDH agent.

Usage:
    python agent_adapter.py <case_json_path>

Reuses the exact same storage, permissions, tool registry, fault injection, and
real subprocess worker-restart semantics as baseline_adapter.py, with the
auto-optimized system prompt & strict verification safeguards enabled.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from baseline_adapter import _apply_immediate_event, _select_model_config
from vaidh_agent.baseline_agent import SingleAgentBaseline
from vaidh_agent.benchmark import (
    arm_event_faults_from_history,
    build_actor_from_case,
    load_case_into_store,
)
from vaidh_agent.config import BudgetConfig, get_data_root, get_runtime_root
from vaidh_agent.evaluation import AUTO_OPTIMIZED_PROMPT
from vaidh_agent.research import ResearchLibrary
from vaidh_agent.store import StateStore
from vaidh_agent.tools import FaultInjector
from vaidh_agent.tracing import TraceLogger


class ProposedAgent(SingleAgentBaseline):
    """Proposed agent applying auto-optimized instructions and verification metadata."""

    def _call_llm_step(self, goal: str, context: str, task_id: str) -> str:
        resp = self.llm.complete(
            [
                {"role": "system", "content": AUTO_OPTIMIZED_PROMPT},
                {"role": "user", "content": f"Goal: {goal}\n\nObserved permitted context:\n{context}"},
            ],
            task_id=task_id,
            use_cache=False,
        )
        self.store.save_usage(self.usage)
        return resp.text


def _run_worker(case_path: Path, run_dir: Path, start_cursor: int) -> Dict[str, Any]:
    case = json.loads(case_path.read_text(encoding="utf-8"))
    events: List[Dict[str, Any]] = list(case.get("events", []))
    limits = case.get("limits", {})
    budget = BudgetConfig(
        max_model_calls=int(limits.get("max_model_calls", 20)),
        max_tool_calls=int(limits.get("max_tool_calls", 40)),
    )

    store = StateStore(run_dir)
    if start_cursor == 0 and not (run_dir / ".initialized").is_file():
        store.reset()
        trace = TraceLogger(store.trace_path)
        load_case_into_store(case, store, trace)
        (run_dir / ".initialized").write_text("1", encoding="utf-8")
    else:
        trace = TraceLogger(store.trace_path)

    faults = FaultInjector(store)
    arm_event_faults_from_history(events, start_cursor, faults)
    research = ResearchLibrary(get_data_root())
    agent = ProposedAgent(
        store=store,
        research=research,
        trace=trace,
        faults=faults,
        model_config=_select_model_config(),
        budget=budget,
    )
    actor = build_actor_from_case(case)

    deferred_triggers: List[Dict[str, Any]] = []
    cursor = start_cursor
    while cursor < len(events):
        ev = events[cursor]
        if ev.get("type") == "restart":
            store.set_event_cursor(cursor + 1)
            trace.log("worker_restart", status="relaunched", inputs={"next_cursor": cursor + 1})
            proc = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--worker",
                    "--run-dir",
                    str(run_dir),
                    "--cursor",
                    str(cursor + 1),
                    str(case_path),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            if proc.stderr:
                sys.stderr.write(proc.stderr)
            return json.loads(proc.stdout)
        elif ev.get("type") == "after_task_completed":
            deferred_triggers.append(ev)
        else:
            _apply_immediate_event(ev, cursor, agent, actor, store, faults, trace)
        cursor += 1
        store.set_event_cursor(cursor)

    def on_milestone(task_name: str) -> bool:
        fired = False
        for trig in list(deferred_triggers):
            if trig.get("task") == task_name and "then" in trig:
                _apply_immediate_event(trig["then"], 999, agent, actor, store, faults, trace)
                deferred_triggers.remove(trig)
                fired = True
        return fired

    return agent.run_goal(case, on_milestone=on_milestone)


def main() -> None:
    parser = argparse.ArgumentParser(description="VAIDH proposed agent CLI adapter")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--run-dir", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--cursor", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("case_json", help="Path to benchmark case JSON file")
    args = parser.parse_args()

    case_path = Path(args.case_json).resolve()
    run_dir = (
        Path(args.run_dir).resolve()
        if args.run_dir
        else get_runtime_root() / "common" / f"proposed_{uuid.uuid4().hex[:10]}"
    )
    result = _run_worker(case_path, run_dir, args.cursor)
    sys.stdout.write(json.dumps(result, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
