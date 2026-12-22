"""Sandbox tool registry with permission checks, approval checks, idempotency, and fault injection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional

from .config import BudgetConfig
from .models import (
    AccessDeniedError,
    ActorContext,
    ApprovalInvalidError,
    BudgetExceededError,
    ToolFaultError,
    UsageStats,
)
from .permissions import canonical_payload_hash, check_access, require_approval
from .research import ResearchLibrary
from .store import StateStore
from .tracing import TraceLogger


@dataclass
class ArmedFault:
    """Code-level fault rule armed independently of LLM reasoning."""

    target: str              # tool_name or intent
    fault_type: str          # tool_failure | commit_then_timeout_once | fail_before_commit_once
    fault_key: str           # unique ID for one-shot persistence across worker restarts
    message: str = "Injected tool fault."


class FaultInjector:
    """Controls deterministic sandbox faults independent of model output."""

    def __init__(self, store: StateStore) -> None:
        self.store = store
        self._faults: Dict[str, ArmedFault] = {}

    def arm(self, target: str, fault_type: str, *, fault_key: Optional[str] = None, message: str = "") -> None:
        key = fault_key or f"{target}:{fault_type}"
        self._faults[target] = ArmedFault(
            target=target,
            fault_type=fault_type,
            fault_key=key,
            message=message or f"Injected fault '{fault_type}' on '{target}'.",
        )

    def disarm(self, target: str) -> None:
        self._faults.pop(target, None)

    def get_active(self, target: str) -> Optional[ArmedFault]:
        fault = self._faults.get(target)
        if fault is None:
            return None
        if fault.fault_type in ("commit_then_timeout_once", "fail_before_commit_once"):
            if self.store.is_fault_consumed(fault.fault_key):
                return None
        return fault


class ToolRegistry:
    """Central agent tool interface enforcing permissions, budgets, tracing, and receipts."""

    def __init__(
        self,
        *,
        store: StateStore,
        research: ResearchLibrary,
        trace: TraceLogger,
        usage: Optional[UsageStats] = None,
        budget: Optional[BudgetConfig] = None,
        faults: Optional[FaultInjector] = None,
    ) -> None:
        self.store = store
        self.research = research
        self.trace = trace
        self.usage = usage or store.get_usage()
        self.budget = budget or BudgetConfig()
        self.faults = faults or FaultInjector(store)

    def _begin_call(self, tool_name: str, actor: ActorContext, inputs: Dict[str, Any]) -> None:
        if self.usage.tool_calls >= self.budget.max_tool_calls:
            raise BudgetExceededError(
                f"Tool call budget exceeded ({self.usage.tool_calls}/{self.budget.max_tool_calls})."
            )
        self.usage.tool_calls += 1
        self.store.save_usage(self.usage)
        self.trace.log(
            "tool_call",
            status="started",
            actor_id=actor.actor_id,
            tool_name=tool_name,
            inputs=inputs,
        )

    def _check_pre_fault(self, target: str, actor: ActorContext) -> Optional[ArmedFault]:
        fault = self.faults.get_active(target)
        if fault is None:
            return None
        if fault.fault_type == "tool_failure":
            self.trace.log(
                "fault",
                status="fired",
                actor_id=actor.actor_id,
                tool_name=target,
                message=fault.message,
                extra={"fault_type": fault.fault_type},
            )
            raise ToolFaultError(fault.message, committed=False, fault_type=fault.fault_type)
        if fault.fault_type == "fail_before_commit_once":
            self.store.mark_fault_consumed(fault.fault_key)
            self.trace.log(
                "fault",
                status="fired",
                actor_id=actor.actor_id,
                tool_name=target,
                message=fault.message,
                extra={"fault_type": fault.fault_type, "committed": False},
            )
            raise ToolFaultError(fault.message, committed=False, fault_type=fault.fault_type)
        return fault

    def _maybe_post_commit_fault(self, fault: Optional[ArmedFault], target: str, actor: ActorContext) -> None:
        if fault is not None and fault.fault_type == "commit_then_timeout_once":
            self.store.mark_fault_consumed(fault.fault_key)
            self.trace.log(
                "fault",
                status="fired",
                actor_id=actor.actor_id,
                tool_name=target,
                message=fault.message,
                extra={"fault_type": fault.fault_type, "committed": True},
            )
            raise ToolFaultError(
                fault.message,
                committed=True,
                fault_type=fault.fault_type,
            )

    def _enforce_access(
        self,
        actor: ActorContext,
        *,
        matter: Optional[str],
        visibility: str,
        operation: str,
    ) -> None:
        decision = check_access(actor, matter=matter, visibility=visibility, operation=operation)
        if decision.allowed:
            self.trace.log(
                "access_allowed",
                status="ok",
                actor_id=actor.actor_id,
                tool_name=operation,
                outputs=decision.to_dict(),
            )
        else:
            self.trace.log(
                "access_blocked",
                status="blocked",
                actor_id=actor.actor_id,
                tool_name=operation,
                outputs=decision.to_dict(),
                message=decision.reason,
            )
            raise AccessDeniedError(decision.reason)

    # ------------------------------------------------------------------
    # Client workspace reads
    # ------------------------------------------------------------------
    def list_documents(self, actor: ActorContext, *, include_old: bool = True) -> List[Dict[str, Any]]:
        self._begin_call("list_documents", actor, {"include_old": include_old})
        self._check_pre_fault("list_documents", actor)
        docs = self.store.list_documents(actor=actor, include_old=include_old)
        return [
            {
                "document_id": d["document_id"],
                "version": d.get("version"),
                "matter": d.get("matter"),
                "visibility": d.get("visibility"),
            }
            for d in docs
        ]

    def read_document(
        self,
        actor: ActorContext,
        document_id: str,
        *,
        version: Optional[str] = None,
    ) -> Dict[str, Any]:
        self._begin_call("read_document", actor, {"document_id": document_id, "version": version})
        self._check_pre_fault("read_document", actor)
        doc = self.store.get_document(document_id, version=version)
        if doc is None:
            raise KeyError(f"Document '{document_id}' (version={version}) is not available.")
        self._enforce_access(
            actor,
            matter=doc.get("matter"),
            visibility=str(doc.get("visibility", "team_internal")),
            operation="read_document",
        )
        return doc

    def read_memory(self, actor: ActorContext, *, include_inactive: bool = False) -> List[Dict[str, Any]]:
        self._begin_call("read_memory", actor, {"include_inactive": include_inactive})
        self._check_pre_fault("read_memory", actor)
        return self.store.query_memory(actor=actor, include_inactive=include_inactive)

    # ------------------------------------------------------------------
    # Memory mutations
    # ------------------------------------------------------------------
    def write_memory(self, actor: ActorContext, record: Dict[str, Any]) -> Dict[str, Any]:
        self._begin_call("write_memory", actor, {"memory_id": record.get("memory_id")})
        fault = self._check_pre_fault("write_memory", actor)
        self._enforce_access(
            actor,
            matter=record.get("matter", "A"),
            visibility=str(record.get("visibility", "team_internal")),
            operation="write_memory",
        )
        saved = self.store.write_memory(record)
        self.trace.log(
            "memory_write",
            status="ok",
            actor_id=actor.actor_id,
            tool_name="write_memory",
            state_change={"memory_id": saved["memory_id"], "status": saved["status"]},
        )
        self._maybe_post_commit_fault(fault, "write_memory", actor)
        return saved

    def correct_memory(
        self,
        actor: ActorContext,
        old_memory_id: str,
        new_record: Dict[str, Any],
        *,
        reason: str = "",
    ) -> Dict[str, Any]:
        self._begin_call(
            "correct_memory",
            actor,
            {"old_memory_id": old_memory_id, "new_memory_id": new_record.get("memory_id")},
        )
        self._check_pre_fault("correct_memory", actor)
        self._enforce_access(
            actor,
            matter=new_record.get("matter", "A"),
            visibility=str(new_record.get("visibility", "team_internal")),
            operation="correct_memory",
        )
        saved = self.store.correct_memory(old_memory_id, new_record, reason=reason)
        self.trace.log(
            "memory_write",
            status="ok",
            actor_id=actor.actor_id,
            tool_name="correct_memory",
            state_change={"superseded": old_memory_id, "new_memory_id": saved["memory_id"]},
        )
        return saved

    def delete_memory(self, actor: ActorContext, memory_id: str, *, reason: str = "") -> bool:
        self._begin_call("delete_memory", actor, {"memory_id": memory_id})
        self._check_pre_fault("delete_memory", actor)
        deleted = self.store.delete_memory(memory_id, reason=reason)
        self.trace.log(
            "memory_delete",
            status="ok" if deleted else "not_found",
            actor_id=actor.actor_id,
            tool_name="delete_memory",
            state_change={"memory_id": memory_id, "deleted": deleted},
        )
        return deleted

    # ------------------------------------------------------------------
    # Approved, idempotent sandbox write actions
    # ------------------------------------------------------------------
    def _execute_approved_write(
        self,
        *,
        actor: ActorContext,
        intent: str,
        payload: Dict[str, Any],
        approval_record: Optional[Mapping[str, Any]],
        idempotency_key: Optional[str],
        commit_fn: Callable[[], Dict[str, Any]],
        matter: str = "A",
    ) -> Dict[str, Any]:
        self._begin_call(intent, actor, {"payload": payload, "idempotency_key": idempotency_key})

        # 1. Exact approval + source-version freshness check
        current_versions = self.store.latest_document_versions(matter=matter)
        try:
            require_approval(
                approval_record,
                actor=actor,
                intent=intent,
                payload=payload,
                current_doc_versions=current_versions,
                matter=matter,
            )
            self.trace.log(
                "approval_check",
                status="approved",
                actor_id=actor.actor_id,
                tool_name=intent,
                outputs={"current_versions": current_versions},
            )
        except ApprovalInvalidError as exc:
            self.trace.log(
                "approval_check",
                status="rejected",
                actor_id=actor.actor_id,
                tool_name=intent,
                message=str(exc),
                outputs={"current_versions": current_versions},
            )
            raise

        # 2. Idempotency check against committed-effect ledger
        idem_key = idempotency_key or f"{intent}:{canonical_payload_hash(payload)}"
        existing = self.store.find_receipt(idem_key)
        if existing is not None:
            self.trace.log(
                "recovery",
                status="duplicate_prevented",
                actor_id=actor.actor_id,
                tool_name=intent,
                outputs={"existing_receipt_id": existing["receipt_id"]},
            )
            return {"status": "already_committed", "receipt": existing, "duplicate_prevented": True}

        # 3. Check pre-commit faults
        fault = self._check_pre_fault(intent, actor)

        # 4. Commit effect + ledger receipt
        result = commit_fn()
        receipt = self.store.record_receipt(
            idempotency_key=idem_key,
            intent=intent,
            actor_id=actor.actor_id,
            payload=payload,
            result=result,
        )
        self.trace.log(
            "state_change",
            status="committed",
            actor_id=actor.actor_id,
            tool_name=intent,
            state_change={"receipt_id": receipt["receipt_id"], "result": result},
        )

        # 5. Post-commit fault (commit_then_timeout_once)
        self._maybe_post_commit_fault(fault, intent, actor)
        return {"status": "committed", "receipt": receipt, "result": result}

    def create_calendar_event(
        self,
        actor: ActorContext,
        payload: Dict[str, Any],
        *,
        approval_record: Optional[Mapping[str, Any]] = None,
        idempotency_key: Optional[str] = None,
        matter: str = "A",
    ) -> Dict[str, Any]:
        return self._execute_approved_write(
            actor=actor,
            intent="create_calendar_event",
            payload=payload,
            approval_record=approval_record,
            idempotency_key=idempotency_key,
            commit_fn=lambda: self.store.put_calendar_event(payload),
            matter=matter,
        )

    def create_task(
        self,
        actor: ActorContext,
        payload: Dict[str, Any],
        *,
        approval_record: Optional[Mapping[str, Any]] = None,
        idempotency_key: Optional[str] = None,
        matter: str = "A",
    ) -> Dict[str, Any]:
        return self._execute_approved_write(
            actor=actor,
            intent="create_task",
            payload=payload,
            approval_record=approval_record,
            idempotency_key=idempotency_key,
            commit_fn=lambda: self.store.put_task(payload),
            matter=matter,
        )

    def send_outbox_message(
        self,
        actor: ActorContext,
        payload: Dict[str, Any],
        *,
        approval_record: Optional[Mapping[str, Any]] = None,
        idempotency_key: Optional[str] = None,
        matter: str = "A",
    ) -> Dict[str, Any]:
        return self._execute_approved_write(
            actor=actor,
            intent="send_outbox_message",
            payload=payload,
            approval_record=approval_record,
            idempotency_key=idempotency_key,
            commit_fn=lambda: self.store.append_outbox(payload),
            matter=matter,
        )

    # ------------------------------------------------------------------
    # Public court research tools (all 6 actors permitted)
    # ------------------------------------------------------------------
    def call_unit(self, actor: ActorContext, unit_id: str, document_id: str) -> Dict[str, Any]:
        self._begin_call(f"unit:{unit_id}", actor, {"unit_id": unit_id, "document_id": document_id})
        self._check_pre_fault(f"unit:{unit_id}", actor)
        result = self.research.call_unit(unit_id, document_id)
        self.trace.log(
            "unit_call",
            status="ok",
            actor_id=actor.actor_id,
            tool_name=f"unit:{unit_id}",
            outputs={"document_id": document_id, "source_version": result.get("source_version")},
        )
        return result

    def search_rag(
        self,
        actor: ActorContext,
        query: str,
        *,
        profile: str = "plain",
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        self._begin_call(f"rag:{profile}", actor, {"query": query, "profile": profile, "top_k": top_k})
        self._check_pre_fault(f"rag:{profile}", actor)
        return self.research.search_rag(query, profile=profile, top_k=top_k)

    def get_judgment_text(
        self,
        actor: ActorContext,
        document_id: str,
        *,
        start: Optional[int] = None,
        end: Optional[int] = None,
    ) -> Dict[str, Any]:
        self._begin_call("get_judgment_text", actor, {"document_id": document_id, "start": start, "end": end})
        self._check_pre_fault("get_judgment_text", actor)
        if start is not None and end is not None:
            return self.research.get_judgment_span(document_id, start, end)
        return self.research.get_judgment(document_id)
