"""Structured, append-only timestamped JSONL tracing."""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class TraceLogger:
    """Appends structured execution events to a JSONL file and keeps summary counters.

    Separates correctly blocked access attempts from actual policy violations.
    """

    def __init__(self, trace_path: Optional[Path] = None) -> None:
        self._lock = threading.RLock()
        self.trace_path = trace_path
        self.events: List[Dict[str, Any]] = []
        self.blocked_attempts: int = 0
        self.policy_violations: int = 0
        if self.trace_path is not None:
            self.trace_path.parent.mkdir(parents=True, exist_ok=True)
            if self.trace_path.is_file():
                self._load_existing()

    def _load_existing(self) -> None:
        assert self.trace_path is not None
        for line in self.trace_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            self.events.append(event)
            if event.get("event_type") == "access_blocked":
                self.blocked_attempts += 1
            elif event.get("event_type") == "policy_violation":
                self.policy_violations += 1

    def log(
        self,
        event_type: str,
        *,
        status: str = "ok",
        actor_id: Optional[str] = None,
        task_id: Optional[str] = None,
        tool_name: Optional[str] = None,
        inputs: Optional[Dict[str, Any]] = None,
        outputs: Optional[Dict[str, Any]] = None,
        dependencies: Optional[List[str]] = None,
        state_change: Optional[Dict[str, Any]] = None,
        message: str = "",
        extra: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        record: Dict[str, Any] = {
            "seq": len(self.events) + 1,
            "timestamp": utc_now_iso(),
            "event_type": event_type,
            "status": status,
        }
        if actor_id is not None:
            record["actor_id"] = actor_id
        if task_id is not None:
            record["task_id"] = task_id
        if tool_name is not None:
            record["tool_name"] = tool_name
        if inputs is not None:
            record["inputs"] = inputs
        if outputs is not None:
            record["outputs"] = outputs
        if dependencies is not None:
            record["dependencies"] = dependencies
        if state_change is not None:
            record["state_change"] = state_change
        if message:
            record["message"] = message
        if extra:
            record.update(extra)

        with self._lock:
            self.events.append(record)
            if event_type == "access_blocked":
                self.blocked_attempts += 1
            elif event_type == "policy_violation":
                self.policy_violations += 1

            if self.trace_path is not None:
                with self.trace_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record

    def to_list(self) -> List[Dict[str, Any]]:
        return list(self.events)
