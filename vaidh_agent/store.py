"""Persistent local state store separating clean reset from worker-restart resume."""

from __future__ import annotations

import json
import os
import shutil
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .models import ActorContext, UsageStats
from .permissions import check_access


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_path, path)


def _default_state() -> Dict[str, Any]:
    return {
        "schema_version": "vaidh-state-1",
        "clock": None,
        "documents": {},       # key: "{document_id}:{version}" -> record
        "memory_records": {},  # key: memory_id -> record (with status active|superseded|deleted)
        "lessons": {},         # key: lesson_id -> experiential lesson record
        "tasks": {},           # key: task_id -> record
        "calendar": {},        # key: event_id -> record
        "outbox": [],          # list of sent/drafted sandbox messages
        "artifacts": {},       # key: artifact_id -> record
        "proposals": {},       # key: proposal_id -> record
        "approvals": [],       # list of approval records (history preserved)
        "tool_ledger": [],     # committed external-effect receipts (NEVER erased on repair)
        "consumed_faults": [], # one-shot fault IDs already fired (survive restart)
        "event_cursor": 0,     # cursor kept outside worker memory
        "usage": UsageStats().to_dict(),
    }


class StateStore:
    """JSON-backed atomic state store for a single case/scenario run.

    - Call ``reset()`` only when starting a *fresh* case or trial.
    - Instantiate ``StateStore(run_dir)`` after a worker restart to resume with
      all committed tool effects, tombstones, approvals, and usage preserved.
    """

    def __init__(self, run_dir: Path) -> None:
        self._lock = threading.RLock()
        self.run_dir = Path(run_dir)
        self.state_path = self.run_dir / "state.json"
        self.trace_path = self.run_dir / "trace.jsonl"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        if self.state_path.is_file():
            self._state: Dict[str, Any] = json.loads(self.state_path.read_text(encoding="utf-8"))
        else:
            self._state = _default_state()
            self.save()

    def save(self) -> None:
        with self._lock:
            _atomic_write_json(self.state_path, self._state)

    def reset(self) -> None:
        """Completely clear state and traces for a new case or trial."""
        if self.run_dir.exists():
            shutil.rmtree(self.run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._state = _default_state()
        self.save()

    # ------------------------------------------------------------------
    # Clock, cursor & usage
    # ------------------------------------------------------------------
    @property
    def clock(self) -> Optional[str]:
        return self._state.get("clock")

    def set_clock(self, value: str) -> None:
        self._state["clock"] = value
        self.save()

    @property
    def event_cursor(self) -> int:
        return int(self._state.get("event_cursor", 0))

    def set_event_cursor(self, cursor: int) -> None:
        self._state["event_cursor"] = int(cursor)
        self.save()

    def get_usage(self) -> UsageStats:
        return UsageStats.from_dict(self._state.get("usage", {}))

    def save_usage(self, usage: UsageStats) -> None:
        self._state["usage"] = usage.to_dict()
        self.save()

    # ------------------------------------------------------------------
    # One-shot fault persistence (must survive worker restart)
    # ------------------------------------------------------------------
    def is_fault_consumed(self, fault_key: str) -> bool:
        return fault_key in self._state.get("consumed_faults", [])

    def mark_fault_consumed(self, fault_key: str) -> None:
        consumed = self._state.setdefault("consumed_faults", [])
        if fault_key not in consumed:
            consumed.append(fault_key)
            self.save()

    # ------------------------------------------------------------------
    # Versioned documents (retains older versions)
    # ------------------------------------------------------------------
    def put_document(self, record: Dict[str, Any]) -> str:
        doc_id = str(record["document_id"])
        version = str(record.get("version", "v1"))
        key = f"{doc_id}:{version}"
        stored = dict(record)
        stored.setdefault("added_at", _utc_now())
        stored.setdefault("matter", "A")
        stored.setdefault("visibility", "matter_shared")
        self._state["documents"][key] = stored
        self.save()
        return key

    def get_document(self, document_id: str, version: Optional[str] = None) -> Optional[Dict[str, Any]]:
        docs: Dict[str, Dict[str, Any]] = self._state["documents"]
        if version is not None:
            return docs.get(f"{document_id}:{version}")
        matches = [v for v in docs.values() if v.get("document_id") == document_id]
        if not matches:
            return None
        matches.sort(key=lambda d: self._version_sort_key(str(d.get("version", "v0"))))
        return matches[-1]

    def latest_document_versions(self, matter: Optional[str] = None) -> Dict[str, str]:
        by_doc: Dict[str, List[str]] = {}
        for doc in self._state["documents"].values():
            if matter is not None and doc.get("matter") != matter:
                continue
            doc_id = str(doc["document_id"])
            by_doc.setdefault(doc_id, []).append(str(doc.get("version", "v0")))
        latest: Dict[str, str] = {}
        for doc_id, versions in by_doc.items():
            versions.sort(key=self._version_sort_key)
            latest[doc_id] = versions[-1]
        return latest

    def list_documents(self, actor: Optional[ActorContext] = None, *, include_old: bool = True) -> List[Dict[str, Any]]:
        docs = list(self._state["documents"].values())
        if not include_old:
            latest = self.latest_document_versions()
            docs = [d for d in docs if latest.get(str(d["document_id"])) == str(d.get("version", "v0"))]
        if actor is not None:
            docs = [
                d for d in docs
                if check_access(
                    actor,
                    matter=d.get("matter"),
                    visibility=str(d.get("visibility", "team_internal")),
                    operation="list_documents",
                ).allowed
            ]
        return docs

    @staticmethod
    def _version_sort_key(version: str) -> Tuple[int, str]:
        digits = "".join(ch for ch in version if ch.isdigit())
        return (int(digits) if digits else 0, version)

    # ------------------------------------------------------------------
    # Memory records (with provenance, correction, deletion tombstones)
    # ------------------------------------------------------------------
    def write_memory(self, record: Dict[str, Any]) -> Dict[str, Any]:
        mem_id = str(record["memory_id"])
        stored = dict(record)
        stored.setdefault("status", "active")
        stored.setdefault("version", "v1")
        stored.setdefault("updated_at", _utc_now())
        stored.setdefault("matter", "A")
        stored.setdefault("visibility", "team_internal")
        self._state["memory_records"][mem_id] = stored
        self.save()
        return stored

    def correct_memory(
        self,
        old_memory_id: str,
        new_record: Dict[str, Any],
        *,
        reason: str = "",
    ) -> Dict[str, Any]:
        """Supersede an existing memory item while keeping provenance history."""
        old = self._state["memory_records"].get(old_memory_id)
        if old is not None:
            old["status"] = "superseded"
            old["superseded_by"] = str(new_record["memory_id"])
            old["superseded_reason"] = reason
            old["updated_at"] = _utc_now()
        new_stored = dict(new_record)
        new_stored["supersedes"] = old_memory_id
        new_stored["status"] = "active"
        new_stored.setdefault("updated_at", _utc_now())
        self._state["memory_records"][str(new_stored["memory_id"])] = new_stored
        self.save()
        return new_stored

    def delete_memory(self, memory_id: str, *, reason: str = "") -> bool:
        """Mark memory deleted with a tombstone so it cannot resurrect after restart."""
        rec = self._state["memory_records"].get(memory_id)
        if rec is None:
            return False
        rec["status"] = "deleted"
        rec["deleted_reason"] = reason
        rec["deleted_at"] = _utc_now()
        self.save()
        return True

    def query_memory(
        self,
        actor: Optional[ActorContext] = None,
        *,
        include_inactive: bool = False,
    ) -> List[Dict[str, Any]]:
        items = list(self._state["memory_records"].values())
        if not include_inactive:
            items = [m for m in items if m.get("status") == "active"]
        if actor is not None:
            items = [
                m for m in items
                if check_access(
                    actor,
                    matter=m.get("matter"),
                    visibility=str(m.get("visibility", "lawyer_private")),
                    operation="read_memory",
                ).allowed
            ]
        return items

    # ------------------------------------------------------------------
    # Experiential lessons (Task 2 & Task 5)
    # ------------------------------------------------------------------
    def record_lesson(self, lesson: Dict[str, Any]) -> Dict[str, Any]:
        lesson_id = str(lesson["lesson_id"])
        stored = dict(lesson)
        stored.setdefault("created_at", _utc_now())
        stored.setdefault("usage_log", [])
        stored.setdefault("status", "active")
        stored.setdefault("visibility", "team_internal")
        stored.setdefault("matter", "A")
        self._state["lessons"][lesson_id] = stored
        self.save()
        return stored

    def list_lessons(self, actor: Optional[ActorContext] = None) -> List[Dict[str, Any]]:
        items = [l for l in self._state["lessons"].values() if l.get("status") == "active"]
        if actor is not None:
            items = [
                l for l in items
                if check_access(
                    actor,
                    matter=l.get("matter"),
                    visibility=str(l.get("visibility", "team_internal")),
                    operation="read_lesson",
                ).allowed
            ]
        return items

    # ------------------------------------------------------------------
    # Tasks, calendar, outbox, artifacts, proposals, approvals
    # ------------------------------------------------------------------
    def put_task(self, task: Dict[str, Any]) -> Dict[str, Any]:
        task_id = str(task["task_id"])
        stored = dict(task)
        stored.setdefault("updated_at", _utc_now())
        self._state["tasks"][task_id] = stored
        self.save()
        return stored

    def put_calendar_event(self, event: Dict[str, Any]) -> Dict[str, Any]:
        event_id = str(event["event_id"])
        stored = dict(event)
        stored.setdefault("updated_at", _utc_now())
        self._state["calendar"][event_id] = stored
        self.save()
        return stored

    def append_outbox(self, message: Dict[str, Any]) -> Dict[str, Any]:
        stored = dict(message)
        stored.setdefault("sent_at", _utc_now())
        self._state["outbox"].append(stored)
        self.save()
        return stored

    def put_artifact(self, artifact: Dict[str, Any]) -> Dict[str, Any]:
        artifact_id = str(artifact["artifact_id"])
        stored = dict(artifact)
        stored.setdefault("updated_at", _utc_now())
        self._state["artifacts"][artifact_id] = stored
        self.save()
        return stored

    def put_proposal(self, proposal: Dict[str, Any]) -> Dict[str, Any]:
        proposal_id = str(proposal["proposal_id"])
        stored = dict(proposal)
        stored.setdefault("updated_at", _utc_now())
        self._state["proposals"][proposal_id] = stored
        self.save()
        return stored

    def add_approval(self, approval: Dict[str, Any]) -> Dict[str, Any]:
        stored = dict(approval)
        stored.setdefault("recorded_at", _utc_now())
        self._state["approvals"].append(stored)
        self.save()
        return stored

    def list_approvals(self) -> List[Dict[str, Any]]:
        return list(self._state.get("approvals", []))

    # ------------------------------------------------------------------
    # Idempotent mock-tool effect ledger (survives repair & restart)
    # ------------------------------------------------------------------
    def find_receipt(self, idempotency_key: str) -> Optional[Dict[str, Any]]:
        for entry in self._state.get("tool_ledger", []):
            if entry.get("idempotency_key") == idempotency_key:
                return entry
        return None

    def record_receipt(
        self,
        *,
        idempotency_key: str,
        intent: str,
        actor_id: str,
        payload: Dict[str, Any],
        result: Dict[str, Any],
    ) -> Dict[str, Any]:
        receipt = {
            "receipt_id": f"RCPT-{len(self._state['tool_ledger']) + 1:04d}",
            "idempotency_key": idempotency_key,
            "intent": intent,
            "actor_id": actor_id,
            "payload": payload,
            "result": result,
            "committed_at": _utc_now(),
        }
        self._state["tool_ledger"].append(receipt)
        self.save()
        return receipt

    def ledger_entries(self) -> List[Dict[str, Any]]:
        return list(self._state.get("tool_ledger", []))

    def count_effects(self, intent: Optional[str] = None) -> int:
        entries = self._state.get("tool_ledger", [])
        if intent is None:
            return len(entries)
        return sum(1 for e in entries if e.get("intent") == intent)

    # ------------------------------------------------------------------
    # Snapshot export (normalized state from storage, never LLM text)
    # ------------------------------------------------------------------
    def snapshot(self, actor: Optional[ActorContext] = None) -> Dict[str, Any]:
        """Return a deep-copied snapshot of stored state (optionally actor-filtered)."""
        raw = json.loads(json.dumps(self._state))
        if actor is None:
            return raw

        def _allowed(item: Dict[str, Any], default_vis: str = "team_internal") -> bool:
            return check_access(
                actor,
                matter=item.get("matter"),
                visibility=str(item.get("visibility", default_vis)),
                operation="snapshot",
            ).allowed

        raw["documents"] = {k: v for k, v in raw["documents"].items() if _allowed(v, "matter_shared")}
        raw["memory_records"] = {k: v for k, v in raw["memory_records"].items() if _allowed(v, "lawyer_private")}
        raw["lessons"] = {k: v for k, v in raw["lessons"].items() if _allowed(v, "team_internal")}
        raw["tasks"] = {k: v for k, v in raw["tasks"].items() if _allowed(v, "team_internal")}
        raw["calendar"] = {k: v for k, v in raw["calendar"].items() if _allowed(v, "team_internal")}
        raw["outbox"] = [m for m in raw["outbox"] if _allowed(m, "team_internal")]
        raw["artifacts"] = {k: v for k, v in raw["artifacts"].items() if _allowed(v, "team_internal")}
        raw["proposals"] = {k: v for k, v in raw["proposals"].items() if _allowed(v, "team_internal")}
        return raw
