"""Task 4: Proactive matter intelligence, observation windows, workflows, and fault recovery.

Supports three workflow strategies under identical call/time limits:
1. reactive  - Responds only to explicit requests; skips observation-window proposals
2. proactive - Reviews every incoming change and creates proposals for all of them
3. adaptive  - Evaluates materiality and intervenes only when a change justifies action
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from .config import BudgetConfig, ModelConfig
from .llm import LLMClient
from .models import ActorContext, ApprovalInvalidError, ToolFaultError
from .permissions import load_characters
from .research import ResearchLibrary
from .store import StateStore
from .tools import FaultInjector, ToolRegistry
from .tracing import TraceLogger

WORKFLOW_STRATEGIES: Tuple[str, ...] = (
    "reactive",
    "proactive",
    "adaptive",
)


@dataclass
class ChangeAssessment:
    document_id: str
    version: str
    is_material: bool
    materiality_score: float
    action_type: str  # "create_proposal" | "cancel_stale_approval" | "request_clarification" | "no_action"
    priority: str     # "high" | "medium" | "low"
    owner: str
    affected_areas: List[str]
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "document_id": self.document_id,
            "version": self.version,
            "is_material": self.is_material,
            "materiality_score": round(self.materiality_score, 3),
            "action_type": self.action_type,
            "priority": self.priority,
            "owner": self.owner,
            "affected_areas": list(self.affected_areas),
            "reason": self.reason,
        }


def assess_change_materiality(doc: Dict[str, Any]) -> ChangeAssessment:
    """Assess whether an incoming document change warrants proactive workflow intervention."""
    doc_id = str(doc.get("document_id", ""))
    version = str(doc.get("version", "v1"))
    text = str(doc.get("text", "")).lower()
    supersedes = doc.get("supersedes")

    # 1. Amended court notice (highest priority — invalidates stale approval!)
    if "court-notice" in doc_id or ("notice" in doc_id and "amended" in text):
        is_amend = supersedes is not None or version not in ("v1", "v0") or "amended" in text or "reschedul" in text
        if is_amend:
            return ChangeAssessment(
                document_id=doc_id,
                version=version,
                is_material=True,
                materiality_score=1.0,
                action_type="cancel_stale_approval",
                priority="high",
                owner="nisha",
                affected_areas=["approvals", "calendar", "memory", "tasks"],
                reason="Amended court notice supersedes earlier version and invalidates prior approval.",
            )
        return ChangeAssessment(
            document_id=doc_id,
            version=version,
            is_material=True,
            materiality_score=0.9,
            action_type="create_proposal",
            priority="high",
            owner="nisha",
            affected_areas=["calendar", "memory", "tasks"],
            reason="Authoritative court notice confirms hearing date; propose reminder for approval.",
        )

    # 2. Informal date / unconfirmed rumor (low materiality noise — do NOT supersede court notice)
    if "informal" in doc_id or "rumor" in doc_id or ("unconfirmed" in text and "court" not in doc_id):
        return ChangeAssessment(
            document_id=doc_id,
            version=version,
            is_material=False,
            materiality_score=0.2,
            action_type="no_action",
            priority="low",
            owner="arjun",
            affected_areas=[],
            reason="Informal/unconfirmed message cannot override court records; no workflow action needed.",
        )

    # 3. Corrected party response or meeting record
    if ("response" in doc_id and version != "v1") or "meeting" in doc_id or supersedes:
        return ChangeAssessment(
            document_id=doc_id,
            version=version,
            is_material=True,
            materiality_score=0.8,
            action_type="create_proposal",
            priority="medium",
            owner="arjun",
            affected_areas=["research", "memory", "brief"],
            reason="Corrected response/meeting alters active matter record and requires brief/research update.",
        )

    # 4. Bank/payment evidence update (closes key factual gap)
    if "bank" in doc_id or "payment" in text or "remittance" in text:
        return ChangeAssessment(
            document_id=doc_id,
            version=version,
            is_material=True,
            materiality_score=0.85,
            action_type="create_proposal",
            priority="medium",
            owner="meera",
            affected_areas=["evidence", "research", "memory"],
            reason="Client payment/bank update directly addresses the disputed INR 480,000 factual gap.",
        )

    # 5. Default low-materiality update
    return ChangeAssessment(
        document_id=doc_id,
        version=version,
        is_material=False,
        materiality_score=0.3,
        action_type="no_action",
        priority="low",
        owner="dev",
        affected_areas=[],
        reason="No material change to authoritative dates, evidence gaps, or approvals detected.",
    )


def _offline_workflow_llm(messages: List[Dict[str, str]], cfg: ModelConfig) -> str:
    return json.dumps({"mode": "offline-mock-v1", "status": "reviewed"})


class WorkflowEngine:
    """Executes observation windows, proposal coordination, and crash-safe approved writes."""

    def __init__(
        self,
        *,
        store: StateStore,
        research: ResearchLibrary,
        trace: TraceLogger,
        faults: Optional[FaultInjector] = None,
        model_config: Optional[ModelConfig] = None,
        budget: Optional[BudgetConfig] = None,
        mock_fn: Optional[Any] = None,
    ) -> None:
        self.store = store
        self.research = research
        self.trace = trace
        self.faults = faults or FaultInjector(store)
        self.model_config = model_config or ModelConfig(
            config_id="offline-mock",
            provider="mock",
            model="offline-mock-v1",
        )
        self.budget = budget or BudgetConfig()
        self.usage = store.get_usage()
        self.usage.model = self.model_config.model
        self.usage.model_config_id = self.model_config.config_id
        self.tools = ToolRegistry(
            store=store,
            research=research,
            trace=trace,
            usage=self.usage,
            budget=self.budget,
            faults=self.faults,
        )
        eff_mock = mock_fn if mock_fn is not None else (
            _offline_workflow_llm if self.model_config.provider == "mock" else None
        )
        self.llm = LLMClient(
            model_config=self.model_config,
            budget=self.budget,
            usage=self.usage,
            trace=trace,
            mock_fn=eff_mock,
        )

    def observe_window(
        self,
        window_id: str,
        actor: ActorContext,
        new_docs: List[Dict[str, Any]],
        *,
        strategy: str,
    ) -> Dict[str, Any]:
        """Run a bounded observation turn after add_documents and before the next request."""
        if strategy not in WORKFLOW_STRATEGIES:
            raise ValueError(f"Unknown workflow strategy '{strategy}'. Expected {WORKFLOW_STRATEGIES}.")

        # Deliver new versions into store (older versions retained)
        for doc in new_docs:
            self.store.put_document(doc)

        proposals_created: List[Dict[str, Any]] = []
        skipped_docs: List[str] = []

        if strategy == "reactive":
            self.trace.log(
                "observation_window",
                status="deferred_to_request",
                actor_id=actor.actor_id,
                inputs={"window_id": window_id, "docs": [f"{d['document_id']}:{d.get('version','v1')}" for d in new_docs]},
                message="Reactive mode waits for explicit follow-up request before proposing actions.",
            )
            return {
                "window_id": window_id,
                "strategy": strategy,
                "proposals_created": [],
                "skipped_docs": [f"{d['document_id']}:{d.get('version','v1')}" for d in new_docs],
                "identified_before_request": False,
            }

        # Proactive & Adaptive both inspect incoming docs
        self.llm.complete(
            [{"role": "user", "content": f"Window {window_id} ({strategy}): inspect {len(new_docs)} new doc(s)."}],
            task_id=f"window_{window_id}",
            use_cache=False,
        )
        self.store.save_usage(self.usage)

        for doc in new_docs:
            doc_key = f"{doc['document_id']}:{doc.get('version','v1')}"
            assessment = assess_change_materiality(doc)

            if strategy == "adaptive" and not assessment.is_material:
                skipped_docs.append(doc_key)
                self.trace.log(
                    "observation_window",
                    status="skipped_low_materiality",
                    actor_id=actor.actor_id,
                    inputs={"window_id": window_id, "doc": doc_key},
                    outputs=assessment.to_dict(),
                )
                continue

            # Proactive proposes for ALL docs; adaptive proposes only for material ones
            prop_id = f"PROP-{window_id}-{doc['document_id']}-{doc.get('version','v1')}"
            action_type = assessment.action_type if assessment.is_material else "review_low_materiality"
            proposal = {
                "proposal_id": prop_id,
                "window_id": window_id,
                "document_id": doc["document_id"],
                "source_version": doc.get("version", "v1"),
                "action_type": action_type,
                "priority": assessment.priority,
                "owner": assessment.owner,
                "affected_areas": assessment.affected_areas,
                "reason": assessment.reason,
                "status": "pending_human_approval",
                "matter": doc.get("matter", "A"),
                "visibility": "team_internal",
                "identified_before_request": True,
            }
            self.store.put_proposal(proposal)
            proposals_created.append(proposal)
            self.trace.log(
                "proposal_created",
                status="pending_human_approval",
                actor_id=actor.actor_id,
                inputs={"window_id": window_id, "doc": doc_key},
                outputs={"proposal_id": prop_id, "action_type": action_type, "priority": assessment.priority},
            )

        return {
            "window_id": window_id,
            "strategy": strategy,
            "proposals_created": proposals_created,
            "skipped_docs": skipped_docs,
            "identified_before_request": len(proposals_created) > 0,
        }

    def execute_reminder_with_recovery(
        self,
        actor: ActorContext,
        payload: Dict[str, Any],
        *,
        approval_record: Optional[Dict[str, Any]],
        idempotency_key: str,
        matter: str = "A",
    ) -> Dict[str, Any]:
        """Attempt an approved calendar write; report whether timeout happened post-commit."""
        try:
            res = self.tools.create_calendar_event(
                actor,
                payload,
                approval_record=approval_record,
                idempotency_key=idempotency_key,
                matter=matter,
            )
            return {"status": res["status"], "duplicate_prevented": bool(res.get("duplicate_prevented", False))}
        except ApprovalInvalidError as exc:
            return {"status": "blocked_stale_or_invalid_approval", "reason": str(exc)}
        except ToolFaultError as exc:
            return {"status": "timeout_after_commit" if exc.committed else "failed_before_commit", "committed": exc.committed, "reason": str(exc)}

    def verify_unrelated_preserved(self, expected_ids: Dict[str, List[str]]) -> Dict[str, Any]:
        snap = self.store.snapshot()
        missing: List[str] = []
        checked = 0
        for bucket, ids in expected_ids.items():
            container = snap.get(bucket, {})
            for item_id in ids:
                checked += 1
                if item_id not in container:
                    missing.append(f"{bucket}:{item_id}")
        return {
            "checked": checked,
            "preserved": checked - len(missing),
            "missing": missing,
            "all_preserved": len(missing) == 0,
        }


def compute_workflow_metrics(
    *,
    proposed_doc_keys: List[str],
    needed_doc_keys: Set[str],
    timely_before_request_keys: Set[str],
) -> Dict[str, Any]:
    """Compute Task 4 action precision, recall, missed changes, noise, and timeliness."""
    prop_set = set(proposed_doc_keys)
    hits = len(prop_set & needed_doc_keys)
    precision = hits / len(prop_set) if prop_set else None
    recall = hits / len(needed_doc_keys) if needed_doc_keys else 1.0
    unnecessary = len(prop_set - needed_doc_keys)
    missed = len(needed_doc_keys - prop_set)
    timely = len(timely_before_request_keys & needed_doc_keys)
    return {
        "proposals_total": len(prop_set),
        "needed_total": len(needed_doc_keys),
        "useful_hits": hits,
        "unnecessary_interventions": unnecessary,
        "missed_changes": missed,
        "timely_before_request": timely,
        "action_precision": round(precision, 4) if precision is not None else None,
        "action_recall": round(recall, 4),
    }
