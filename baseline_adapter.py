#!/usr/bin/env python3
"""Common CLI benchmark adapter for the single-agent baseline.

Usage:
    python baseline_adapter.py <case_json_path>

Prints exactly one JSON object to stdout; diagnostics go to stderr.
Supports real subprocess worker restart when a case emits a 'restart' event.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any, Dict, List

# Ensure repo root is importable when invoked from VAIDH_Agentic_AI_Data_230/common/
REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vaidh_agent.baseline_agent import SingleAgentBaseline
from vaidh_agent.benchmark import (
    arm_event_faults_from_history,
    build_actor_from_case,
    load_case_into_store,
)
from vaidh_agent.config import BudgetConfig, ModelConfig, get_data_root, get_runtime_root
from vaidh_agent.research import ResearchLibrary
from vaidh_agent.store import StateStore
from vaidh_agent.tools import FaultInjector
from vaidh_agent.tracing import TraceLogger


def _select_model_config() -> ModelConfig:
    """Use configured live provider when an API key is present, else offline mock."""
    provider = os.environ.get("VAIDH_LLM_PROVIDER", "").strip().lower()
    if provider == "gemini" and os.environ.get("GEMINI_API_KEY", "").strip():
        return ModelConfig(
            config_id="gemini-default",
            provider="gemini",
            model=os.environ.get("VAIDH_GEMINI_MODEL", "gemini-2.5-flash"),
        )
    if provider == "openai_compat" and (
        os.environ.get("OPENAI_API_KEY", "").strip()
        or "localhost" in os.environ.get("OPENAI_BASE_URL", "")
    ):
        return ModelConfig(
            config_id="openai-compat-default",
            provider="openai_compat",
            model=os.environ.get("VAIDH_OPENAI_MODEL", "llama3.2"),
        )
    return ModelConfig(
        config_id="offline-mock",
        provider="mock",
        model="offline-mock-v1",
        cost_rate_note="Offline deterministic fallback (no API key configured).",
    )


def _apply_immediate_event(
    event: Dict[str, Any],
    idx: int,
    agent: SingleAgentBaseline,
    actor: Any,
    store: StateStore,
    faults: FaultInjector,
    trace: TraceLogger,
) -> None:
    etype = event.get("type")
    if etype == "document_added":
        doc = event["document"]
        store.put_document({
            "document_id": str(doc["id"]),
            "version": str(doc.get("version", "v1")),
            "matter": str(doc.get("matter", "A")),
            "org": str(doc.get("org", "O1")),
            "kind": str(doc.get("kind", "document")),
            "visibility": str(doc.get("visibility", "matter_shared")),
            "text": str(doc.get("text", "")),
        })
        trace.log("document_added", status="ok", inputs={"document_id": doc["id"]})
    elif etype == "session":
        agent.process_session_text(actor, str(event.get("text", "")), idx)
    elif etype == "tool_failure":
        tool = str(event.get("tool", ""))
        faults.arm(tool, "tool_failure", fault_key=f"ev:{idx}:{tool}", message=str(event.get("error", "unavailable")))
        trace.log("fault_armed", status="armed", tool_name=tool, extra={"mode": "tool_failure"})
    elif etype == "write_failure":
        tool = str(event.get("tool", ""))
        mode = str(event.get("mode", "commit_then_timeout_once"))
        faults.arm(tool, mode, fault_key=f"ev:{idx}:{tool}:{mode}", message=f"{mode} on {tool}")
        trace.log("fault_armed", status="armed", tool_name=tool, extra={"mode": mode})
    elif etype == "repeat_event":
        trace.log("repeat_event", status="received", inputs={"action_id": event.get("action_id")})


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
    agent = SingleAgentBaseline(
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
        etype = ev.get("type")
        if etype == "restart":
            store.set_event_cursor(cursor + 1)
            trace.log("worker_restart", status="relaunched", inputs={"next_cursor": cursor + 1})
            # Spawn a REAL fresh subprocess worker that reloads persisted state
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
        elif etype == "after_task_completed":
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
    parser = argparse.ArgumentParser(description="VAIDH single-agent baseline CLI adapter")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--run-dir", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--cursor", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("case_json", help="Path to benchmark case JSON file")
    args = parser.parse_args()

    case_path = Path(args.case_json).resolve()
    if args.run_dir:
        run_dir = Path(args.run_dir).resolve()
    else:
        run_dir = get_runtime_root() / "common" / f"baseline_{uuid.uuid4().hex[:10]}"

    result = _run_worker(case_path, run_dir, args.cursor)
    sys.stdout.write(json.dumps(result, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
