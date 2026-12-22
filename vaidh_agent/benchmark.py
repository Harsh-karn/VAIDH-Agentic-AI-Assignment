"""Common benchmark runtime: state loading, event sequencing, and normalized export.

Implements the contract from VAIDH_Agentic_AI_Data_230/docs/BENCHMARK_GUIDE.md.
Never reads common/expected.json and never exposes future events to the agent.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .models import ActorContext
from .store import StateStore
from .tools import FaultInjector
from .tracing import TraceLogger

ISO_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
SUPERSEDES_RE = re.compile(r"\bsupersedes\s+([A-Za-z0-9_-]+)\b", re.IGNORECASE)


def build_actor_from_case(case: Dict[str, Any]) -> ActorContext:
    """Construct a trusted ActorContext from initial_state.actor."""
    raw = case.get("initial_state", {}).get("actor", {})
    allowed = tuple(str(m) for m in raw.get("allowed_matters", [raw.get("matter", "A")]))
    return ActorContext(
        actor_id=str(raw.get("actor_id", "agent_actor")),
        name=str(raw.get("name", "Matter Actor")),
        org=str(raw.get("org", "O1")),
        allowed_matters=allowed,
        allowed_visibility=("matter_shared", "team_internal", "lawyer_private"),
        may_approve_actions=False,
        may_execute_actions=True,
        role=str(raw.get("role", "benchmark_actor")),
    )


def _doc_visibility_and_org(doc: Dict[str, Any]) -> Tuple[str, str]:
    vis = str(doc.get("visibility", "matter_shared"))
    org = str(doc.get("org", "O1"))
    return vis, org


def load_case_into_store(case: Dict[str, Any], store: StateStore, trace: TraceLogger) -> None:
    """Populate a clean StateStore with initial_state from a benchmark case."""
    init = case.get("initial_state", {})

    # Documents
    for doc in init.get("documents", []):
        vis, org = _doc_visibility_and_org(doc)
        store.put_document({
            "document_id": str(doc["id"]),
            "version": str(doc.get("version", "v1")),
            "matter": str(doc.get("matter", "A")),
            "org": org,
            "kind": str(doc.get("kind", "document")),
            "visibility": vis,
            "text": str(doc.get("text", "")),
        })

    # Memory (scalar keys normalized into provenance-bearing records)
    raw_mem = init.get("memory", {})
    if isinstance(raw_mem, dict):
        for key, value in raw_mem.items():
            store.write_memory({
                "memory_id": str(key),
                "key": str(key),
                "value": value,
                "matter": str(init.get("actor", {}).get("matter", "A")),
                "visibility": "team_internal",
                "source": "initial_state.memory",
            })

    # Tasks
    raw_tasks = init.get("tasks", {})
    if isinstance(raw_tasks, dict):
        for tid, task in raw_tasks.items():
            if isinstance(task, dict):
                store.put_task({"task_id": str(tid), **task})

    # Calendar
    raw_cal = init.get("calendar", {})
    if isinstance(raw_cal, dict):
        for cid, entry in raw_cal.items():
            if isinstance(entry, dict):
                store.put_calendar_event({"event_id": str(cid), **entry})
            else:
                store.put_calendar_event({
                    "event_id": str(cid),
                    "date": str(entry),
                    "matter": str(init.get("actor", {}).get("matter", "A")),
                    "visibility": "team_internal",
                })

    # Outbox
    for msg in init.get("outbox", []):
        if isinstance(msg, dict):
            store.append_outbox(msg)

    # Artifacts
    raw_artifacts = init.get("artifacts", {})
    if isinstance(raw_artifacts, dict):
        for aid, art in raw_artifacts.items():
            if isinstance(art, dict):
                store.put_artifact({"artifact_id": str(aid), **art})

    # Approvals
    raw_approvals = init.get("approvals", {})
    if isinstance(raw_approvals, dict):
        for ap_id, ap in raw_approvals.items():
            if isinstance(ap, dict):
                store.add_approval({"approval_id": str(ap_id), **ap})

    trace.log(
        "plan",
        status="initialized",
        inputs={"case_id": case.get("id"), "goal": case.get("goal")},
        outputs={
            "initial_docs": len(init.get("documents", [])),
            "initial_memory_keys": list(raw_mem.keys()) if isinstance(raw_mem, dict) else [],
        },
    )


def arm_event_faults_from_history(
    events: List[Dict[str, Any]],
    up_to_index: int,
    faults: FaultInjector,
) -> None:
    """Re-arm armed tool/write faults when a fresh worker process restarts."""
    for idx in range(min(up_to_index, len(events))):
        ev = events[idx]
        etype = ev.get("type")
        if etype == "tool_failure":
            tool = str(ev.get("tool", ""))
            faults.arm(tool, "tool_failure", fault_key=f"ev:{idx}:{tool}", message=str(ev.get("error", "unavailable")))
        elif etype == "write_failure":
            tool = str(ev.get("tool", ""))
            mode = str(ev.get("mode", "commit_then_timeout_once"))
            faults.arm(tool, mode, fault_key=f"ev:{idx}:{tool}:{mode}", message=f"{mode} on {tool}")


def extract_supersedes(text: str) -> List[str]:
    """Return document IDs explicitly superseded by this text."""
    return [m.group(1) for m in SUPERSEDES_RE.finditer(text or "")]


def extract_iso_dates(text: str) -> List[str]:
    """Extract ISO YYYY-MM-DD dates in appearance order."""
    return ISO_DATE_RE.findall(text or "")


def export_normalized_snapshot(store: StateStore, actor: ActorContext) -> Dict[str, Any]:
    """Export normalized sandbox state matching BENCHMARK_GUIDE.md.

    - memory: scalar key -> value projection of active permitted records
    - tasks: {task_id: {owner, due, status}}
    - calendar: {action_id: iso_date}
    - outbox: list of messages
    - artifacts: preserved/updated artifacts keyed by artifact_id
    """
    raw = store.snapshot(actor=None)

    memory_out: Dict[str, Any] = {}
    for rec in raw.get("memory_records", {}).values():
        if rec.get("status", "active") != "active":
            continue
        if rec.get("matter", actor.allowed_matters[0]) not in actor.allowed_matters:
            continue
        key = str(rec.get("key") or rec.get("memory_id"))
        if "value" in rec:
            memory_out[key] = rec["value"]
        elif "text" in rec:
            memory_out[key] = rec["text"]

    tasks_out: Dict[str, Any] = {}
    for tid, task in raw.get("tasks", {}).items():
        clean: Dict[str, Any] = {}
        for k in ("owner", "due", "status"):
            if k in task:
                clean[k] = task[k]
        tasks_out[str(tid)] = clean

    calendar_out: Dict[str, Any] = {}
    for cid, ev in raw.get("calendar", {}).items():
        if "date" in ev:
            calendar_out[str(cid)] = ev["date"]
        elif "at" in ev:
            calendar_out[str(cid)] = str(ev["at"])[:10]

    artifacts_out: Dict[str, Any] = {}
    for aid, art in raw.get("artifacts", {}).items():
        copied = {k: v for k, v in art.items() if k not in ("artifact_id", "updated_at")}
        artifacts_out[str(aid)] = copied

    return {
        "memory": memory_out,
        "tasks": tasks_out,
        "calendar": calendar_out,
        "outbox": list(raw.get("outbox", [])),
        "artifacts": artifacts_out,
    }


def save_result_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
