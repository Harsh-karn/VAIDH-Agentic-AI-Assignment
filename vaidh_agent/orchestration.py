"""Task 1: Adaptive agent orchestration, dependency DAG, resource selection, and replanning.

Supports four distinct configurations in one codebase:
1. single_agent     - Single monolithic tool-using baseline
2. fixed_sequential - Linear pipeline invoking all standard units sequentially
3. fixed_parallel   - Static parallel fan-out invoking all standard units concurrently
4. adaptive         - Dependency DAG with dynamic resource selection, true parallelism,
                      stop/defer/clarify handling, and selective replanning on new input
"""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from .config import BudgetConfig, ModelConfig
from .llm import LLMClient
from .models import AccessDeniedError, ActorContext, UnitUnavailableError, UsageStats
from .research import VALID_UNIT_IDS, ResearchLibrary
from .store import StateStore
from .tools import FaultInjector, ToolRegistry
from .tracing import TraceLogger

STRATEGIES: Tuple[str, ...] = (
    "single_agent",
    "fixed_sequential",
    "fixed_parallel",
    "adaptive",
)

# Keyword heuristics for dynamic capability/unit discovery (interpretable & inspectable)
UNIT_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "metadata": ("metadata", "court", "date", "case", "title", "brief", "prepare", "matter", "who", "when"),
    "document_type": ("type", "order", "judgment", "classify", "category", "kind"),
    "ner": ("entity", "entities", "party", "parties", "person", "organisation", "organization", "statute", "provision"),
    "citations": ("citation", "cite", "authority", "authorities", "precedent", "refer", "kalathia", "follow"),
    "rhetorical_roles": ("argument", "issue", "role", "holding", "reasoning", "competing", "brief", "dispute"),
    "extractive_summaries": ("extract", "passage", "quote", "summary", "brief", "key points"),
    "abstractive_summaries": ("overview", "summary", "summarise", "summarize", "brief"),
    "conclusions": ("conclusion", "outcome", "disposition", "held", "ruling", "decision", "order"),
}


@dataclass
class PlanNode:
    task_id: str
    description: str
    capability: str
    depends_on: List[str] = field(default_factory=list)
    resources: List[str] = field(default_factory=list)
    model_tier: str = "standard"
    rationale: str = ""
    status: str = "pending"  # pending | running | completed | deferred | failed | invalidated
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    attempts: int = 0
    error: Optional[str] = None
    output: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "description": self.description,
            "capability": self.capability,
            "depends_on": list(self.depends_on),
            "resources": list(self.resources),
            "model_tier": self.model_tier,
            "rationale": self.rationale,
            "status": self.status,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "attempts": self.attempts,
            "error": self.error,
        }


@dataclass
class ExecutionPlan:
    strategy: str
    request_text: str
    nodes: List[PlanNode] = field(default_factory=list)
    selected_resources: List[str] = field(default_factory=list)
    skipped_resources: Dict[str, str] = field(default_factory=dict)
    rag_profile: str = "plain"
    clarification_questions: List[str] = field(default_factory=list)
    stop_reason: str = ""
    replan_history: List[Dict[str, Any]] = field(default_factory=list)

    def node_map(self) -> Dict[str, PlanNode]:
        return {n.task_id: n for n in self.nodes}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "strategy": self.strategy,
            "request_text": self.request_text,
            "selected_resources": list(self.selected_resources),
            "skipped_resources": dict(self.skipped_resources),
            "rag_profile": self.rag_profile,
            "clarification_questions": list(self.clarification_questions),
            "stop_reason": self.stop_reason,
            "replan_history": list(self.replan_history),
            "nodes": [n.to_dict() for n in self.nodes],
        }


def select_resources_for_request(
    request_text: str,
    *,
    strategy: str,
    available_units: Optional[List[str]] = None,
) -> Tuple[List[str], Dict[str, str], str]:
    """Select NLP units and RAG profile based on orchestration strategy.

    Returns (selected_units, skipped_with_reasons, rag_profile).
    """
    units = list(available_units if available_units is not None else VALID_UNIT_IDS)
    text_l = request_text.lower()

    if strategy in ("fixed_sequential", "fixed_parallel"):
        return units, {}, "plain"

    if strategy == "single_agent":
        # Minimal fixed default for single tool-using baseline
        chosen = [u for u in ("metadata", "abstractive_summaries") if u in units]
        skipped = {u: "Not in single-agent default tool subset." for u in units if u not in chosen}
        return chosen, skipped, "plain"

    # Adaptive: match request intent to relevant independent units
    chosen: List[str] = []
    skipped: Dict[str, str] = {}
    for uid in units:
        keywords = UNIT_KEYWORDS.get(uid, ())
        matched = [kw for kw in keywords if kw in text_l]
        if matched:
            chosen.append(uid)
        else:
            skipped[uid] = f"No request keywords matched for unit '{uid}'."

    if not chosen and "metadata" in units:
        chosen.append("metadata")
        skipped.pop("metadata", None)

    # Prefer metadata-enriched RAG when query mentions case/date/court/entity/dispute
    use_meta_rag = any(k in text_l for k in ("brief", "authority", "certificate", "dispute", "court", "date", "entity"))
    rag_profile = "metadata" if use_meta_rag else "plain"
    return chosen, skipped, rag_profile


def build_plan(
    request_text: str,
    *,
    strategy: str,
    seed_doc_ids: Optional[List[str]] = None,
    available_units: Optional[List[str]] = None,
    include_client_docs: bool = True,
) -> ExecutionPlan:
    """Build an ExecutionPlan for the chosen orchestration strategy."""
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown strategy '{strategy}'. Expected one of {STRATEGIES}.")

    selected, skipped, rag_profile = select_resources_for_request(
        request_text, strategy=strategy, available_units=available_units
    )
    doc_ids = list(seed_doc_ids or [])
    nodes: List[PlanNode] = []

    if strategy == "single_agent":
        nodes.append(
            PlanNode(
                task_id="single_exec",
                description="Single tool-using agent handles intake, research, and synthesis sequentially.",
                capability="single_agent",
                depends_on=[],
                resources=selected,
                model_tier="standard",
                rationale="Baseline monolithic execution without decomposition or parallelism.",
            )
        )
    elif strategy == "fixed_sequential":
        prev_id: Optional[str] = None
        if include_client_docs:
            nodes.append(
                PlanNode(
                    task_id="intake_client_docs",
                    description="Read permitted client matter documents.",
                    capability="client_intake",
                    depends_on=[],
                    resources=["client_docs"],
                    model_tier="light",
                    rationale="Fixed step 1: read client file.",
                )
            )
            prev_id = "intake_client_docs"
        for uid in selected:
            tid = f"unit_{uid}"
            nodes.append(
                PlanNode(
                    task_id=tid,
                    description=f"Run independent unit '{uid}' on public seed records.",
                    capability="unit_research",
                    depends_on=[prev_id] if prev_id else [],
                    resources=[uid] + doc_ids,
                    model_tier="none",
                    rationale="Fixed sequential pipeline executes every unit one after another.",
                )
            )
            prev_id = tid
        nodes.append(
            PlanNode(
                task_id="synthesize_brief",
                description="Synthesize preliminary brief from all gathered outputs.",
                capability="synthesis",
                depends_on=[prev_id] if prev_id else [],
                resources=["llm"],
                model_tier="standard",
                rationale="Final linear synthesis step.",
            )
        )
    elif strategy == "fixed_parallel":
        root_deps: List[str] = []
        if include_client_docs:
            nodes.append(
                PlanNode(
                    task_id="intake_client_docs",
                    description="Read permitted client matter documents.",
                    capability="client_intake",
                    depends_on=[],
                    resources=["client_docs"],
                    model_tier="light",
                    rationale="Independent client-file branch.",
                )
            )
            root_deps.append("intake_client_docs")
        for uid in selected:
            tid = f"unit_{uid}"
            nodes.append(
                PlanNode(
                    task_id=tid,
                    description=f"Run unit '{uid}' in parallel fan-out.",
                    capability="unit_research",
                    depends_on=[],
                    resources=[uid] + doc_ids,
                    model_tier="none",
                    rationale="Static parallel fan-out calls every unit concurrently.",
                )
            )
            root_deps.append(tid)
        nodes.append(
            PlanNode(
                task_id="synthesize_brief",
                description="Synthesize preliminary brief after all parallel branches finish.",
                capability="synthesis",
                depends_on=root_deps,
                resources=["llm"],
                model_tier="standard",
                rationale="Join barrier waits for every static branch.",
            )
        )
    else:  # adaptive
        join_deps: List[str] = []
        if include_client_docs:
            nodes.append(
                PlanNode(
                    task_id="intake_client_docs",
                    description="Inspect permitted client documents and detect competing claims / missing facts.",
                    capability="client_intake",
                    depends_on=[],
                    resources=["client_docs"],
                    model_tier="light",
                    rationale="Client records can be read concurrently with independent public court units.",
                )
            )
            join_deps.append("intake_client_docs")
        for uid in selected:
            tid = f"unit_{uid}"
            nodes.append(
                PlanNode(
                    task_id=tid,
                    description=f"Call selected unit '{uid}' for request-relevant evidence.",
                    capability="unit_research",
                    depends_on=[],
                    resources=[uid] + doc_ids,
                    model_tier="none",
                    rationale=f"Selected '{uid}' based on request intent; runs in parallel with sibling units.",
                )
            )
            join_deps.append(tid)
        if doc_ids and any(k in request_text.lower() for k in ("authority", "brief", "certificate", "dispute")):
            nodes.append(
                PlanNode(
                    task_id="check_missing_info",
                    description="Verify whether key scheduling/evidence items are missing and emit clarifications.",
                    capability="gap_check",
                    depends_on=["intake_client_docs"] if include_client_docs else [],
                    resources=["client_docs"],
                    model_tier="light",
                    rationale="Depends on client intake to avoid inventing missing dates or unverified facts.",
                )
            )
            join_deps.append("check_missing_info")
        nodes.append(
            PlanNode(
                task_id="synthesize_brief",
                description="Synthesize grounded preliminary brief for Task 2 handoff.",
                capability="synthesis",
                depends_on=join_deps,
                resources=["llm", f"rag:{rag_profile}"],
                model_tier="standard",
                rationale="Waits for all relevant evidence branches before generating the final brief.",
            )
        )

    return ExecutionPlan(
        strategy=strategy,
        request_text=request_text,
        nodes=nodes,
        selected_resources=selected,
        skipped_resources=skipped,
        rag_profile=rag_profile,
    )


def _offline_brief_llm(messages: List[Dict[str, str]], cfg: ModelConfig) -> str:
    return json.dumps({"mode": "offline-mock-v1", "summary": "Preliminary brief synthesized from verified sources."})


class Orchestrator:
    """Executes an ExecutionPlan with dependency tracking, optional concurrency, and replanning."""

    def __init__(
        self,
        *,
        store: StateStore,
        research: ResearchLibrary,
        trace: TraceLogger,
        faults: Optional[FaultInjector] = None,
        model_config: Optional[ModelConfig] = None,
        budget: Optional[BudgetConfig] = None,
        max_workers: int = 4,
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
        self.max_workers = max(1, int(max_workers))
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
            _offline_brief_llm if self.model_config.provider == "mock" else None
        )
        self.llm = LLMClient(
            model_config=self.model_config,
            budget=self.budget,
            usage=self.usage,
            trace=trace,
            mock_fn=eff_mock,
        )
        self._lock = threading.Lock()
        self._plan_errors: List[str] = []
        self._execution_errors: List[str] = []
        self._seen_completed: Dict[str, int] = {}

    def _validate_plan(self, plan: ExecutionPlan) -> List[str]:
        errors: List[str] = []
        ids = {n.task_id for n in plan.nodes}
        for node in plan.nodes:
            for dep in node.depends_on:
                if dep not in ids:
                    errors.append(f"Task '{node.task_id}' depends on missing task '{dep}'.")
            for res in node.resources:
                if node.capability == "unit_research" and res in VALID_UNIT_IDS:
                    if res in self.research.disabled_units:
                        errors.append(f"Plan scheduled unavailable unit '{res}' in '{node.task_id}'.")
        return errors

    def _run_node(
        self,
        node: PlanNode,
        plan: ExecutionPlan,
        actor: ActorContext,
        seed_doc_ids: List[str],
    ) -> Dict[str, Any]:
        node.attempts += 1
        node.status = "running"
        node.start_time = time.monotonic()
        self.trace.log(
            "task_start",
            status="running",
            actor_id=actor.actor_id,
            task_id=node.task_id,
            dependencies=node.depends_on,
            inputs={"capability": node.capability, "resources": node.resources, "strategy": plan.strategy},
            extra={"start_monotonic": round(node.start_time, 6)},
        )

        output: Dict[str, Any] = {}
        try:
            if node.capability == "client_intake":
                docs = self.tools.list_documents(actor)
                read_docs = []
                for meta in docs:
                    try:
                        d = self.tools.read_document(actor, meta["document_id"], version=meta.get("version"))
                        read_docs.append({
                            "document_id": d["document_id"],
                            "version": d.get("version"),
                            "visibility": d.get("visibility"),
                            "text_len": len(str(d.get("text", ""))),
                            "has_hearing_date": "hearing" in str(d.get("text", "")).lower()
                            and any(ch.isdigit() for ch in str(d.get("text", ""))),
                        })
                    except AccessDeniedError:
                        continue
                output = {"documents": read_docs, "count": len(read_docs)}

            elif node.capability == "unit_research":
                unit_results = []
                for res in node.resources:
                    if res in VALID_UNIT_IDS:
                        for doc_id in seed_doc_ids:
                            try:
                                out = self.tools.call_unit(actor, res, doc_id)
                                unit_results.append({
                                    "unit_id": res,
                                    "document_id": doc_id,
                                    "source_version": out.get("source_version"),
                                    "ok": True,
                                })
                            except UnitUnavailableError as exc:
                                self._execution_errors.append(str(exc))
                                unit_results.append({
                                    "unit_id": res,
                                    "document_id": doc_id,
                                    "ok": False,
                                    "error": str(exc),
                                })
                output = {"unit_results": unit_results}

            elif node.capability == "gap_check":
                docs = self.store.list_documents(actor=actor)
                combined = " ".join(str(d.get("text", "")).lower() for d in docs)
                questions: List[str] = []
                if "hearing" not in combined or "court notice" not in combined:
                    questions.append("No confirmed court hearing date is in the current record. Please provide the court notice.")
                if "bank" not in combined and "statement" not in combined:
                    questions.append("Bank statement / payment-proof records are missing for the disputed INR 480,000 invoice.")
                with self._lock:
                    for q in questions:
                        if q not in plan.clarification_questions:
                            plan.clarification_questions.append(q)
                output = {"missing_info_questions": questions}

            elif node.capability == "single_agent":
                docs = self.tools.list_documents(actor)
                unit_results = []
                for res in node.resources:
                    if res in VALID_UNIT_IDS:
                        for doc_id in seed_doc_ids:
                            try:
                                out = self.tools.call_unit(actor, res, doc_id)
                                unit_results.append({"unit_id": res, "document_id": doc_id, "ok": True})
                            except UnitUnavailableError as exc:
                                self._execution_errors.append(str(exc))
                                unit_results.append({"unit_id": res, "document_id": doc_id, "ok": False, "error": str(exc)})
                resp = self.llm.complete(
                    [{"role": "user", "content": f"Request: {plan.request_text}\nDocs: {len(docs)}\nUnits: {len(unit_results)}"}],
                    task_id=node.task_id,
                    use_cache=False,
                )
                output = {"docs_count": len(docs), "unit_results": unit_results, "brief": resp.text}

            elif node.capability == "synthesis":
                dep_summary = {
                    dep: plan.node_map()[dep].output
                    for dep in node.depends_on
                    if dep in plan.node_map()
                }
                resp = self.llm.complete(
                    [
                        {
                            "role": "system",
                            "content": "Produce a grounded preliminary brief. Never invent missing dates or unverified authorities.",
                        },
                        {
                            "role": "user",
                            "content": (
                                f"Request: {plan.request_text}\n"
                                f"Selected units: {plan.selected_resources}\n"
                                f"RAG profile: {plan.rag_profile}\n"
                                f"Clarifications: {plan.clarification_questions}\n"
                                f"Evidence summary keys: {list(dep_summary.keys())}"
                            ),
                        },
                    ],
                    task_id=node.task_id,
                    use_cache=False,
                )
                output = {
                    "brief": resp.text,
                    "clarification_questions": list(plan.clarification_questions),
                    "rag_profile": plan.rag_profile,
                    "selected_resources": list(plan.selected_resources),
                }

            node.output = output
            node.status = "completed"
            with self._lock:
                self._seen_completed[node.task_id] = self._seen_completed.get(node.task_id, 0) + 1
        except Exception as exc:
            node.status = "failed"
            node.error = str(exc)
            with self._lock:
                self._execution_errors.append(f"{node.task_id}: {exc}")
            output = {"error": str(exc)}
        finally:
            node.end_time = time.monotonic()
            self.trace.log(
                "task_end",
                status=node.status,
                actor_id=actor.actor_id,
                task_id=node.task_id,
                dependencies=node.depends_on,
                outputs={"ok": node.status == "completed"},
                extra={
                    "start_monotonic": round(node.start_time or 0.0, 6),
                    "end_monotonic": round(node.end_time, 6),
                    "duration_ms": round((node.end_time - (node.start_time or node.end_time)) * 1000, 3),
                },
            )
        return output

    def execute(
        self,
        plan: ExecutionPlan,
        actor: ActorContext,
        *,
        seed_doc_ids: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Execute all pending/invalidated nodes respecting dependencies and strategy concurrency."""
        t0 = time.monotonic()
        docs = list(seed_doc_ids or [])
        plan_errs = self._validate_plan(plan)
        self._plan_errors.extend(plan_errs)

        self.trace.log(
            "plan",
            status="started",
            actor_id=actor.actor_id,
            inputs={
                "strategy": plan.strategy,
                "selected_resources": plan.selected_resources,
                "skipped_resources": list(plan.skipped_resources.keys()),
                "rag_profile": plan.rag_profile,
                "node_count": len(plan.nodes),
            },
            outputs={"plan_errors": plan_errs},
        )

        use_parallel = plan.strategy in ("fixed_parallel", "adaptive")
        nmap = plan.node_map()

        while True:
            pending = [n for n in plan.nodes if n.status in ("pending", "invalidated")]
            if not pending:
                break
            ready = [
                n for n in pending
                if all(nmap[d].status == "completed" for d in n.depends_on if d in nmap)
            ]
            if not ready:
                plan.stop_reason = "blocked_by_unresolved_dependencies"
                break

            if use_parallel and len(ready) > 1:
                with ThreadPoolExecutor(max_workers=min(self.max_workers, len(ready))) as pool:
                    futures = [pool.submit(self._run_node, n, plan, actor, docs) for n in ready]
                    for fut in as_completed(futures):
                        fut.result()
            else:
                self._run_node(ready[0], plan, actor, docs)

        if not plan.stop_reason:
            plan.stop_reason = (
                "awaiting_clarification" if plan.clarification_questions else "completed"
            )

        elapsed = time.monotonic() - t0
        self.usage.elapsed_seconds += elapsed
        self.store.save_usage(self.usage)

        # Save preliminary brief artifact (team_internal by default for Task 2 handoff)
        brief_artifact = {
            "artifact_id": f"BRIEF-T1-{plan.strategy.upper()}",
            "matter": actor.allowed_matters[0] if actor.allowed_matters else "A",
            "visibility": "team_internal",
            "version": "v1",
            "strategy": plan.strategy,
            "selected_resources": plan.selected_resources,
            "skipped_resources": plan.skipped_resources,
            "clarification_questions": plan.clarification_questions,
            "stop_reason": plan.stop_reason,
            "plan": plan.to_dict(),
        }
        self.store.put_artifact(brief_artifact)

        overlap = self._detect_parallel_overlap(plan)
        redundant = {tid: cnt - 1 for tid, cnt in self._seen_completed.items() if cnt > 1}
        return {
            "strategy": plan.strategy,
            "stop_reason": plan.stop_reason,
            "clarification_questions": list(plan.clarification_questions),
            "selected_resources": list(plan.selected_resources),
            "skipped_resources": dict(plan.skipped_resources),
            "rag_profile": plan.rag_profile,
            "plan_errors": list(self._plan_errors),
            "execution_errors": list(self._execution_errors),
            "redundant_executions": redundant,
            "parallel_overlap_detected": overlap,
            "completed_nodes": sum(1 for n in plan.nodes if n.status == "completed"),
            "total_nodes": len(plan.nodes),
            "usage": self.usage.to_dict(),
            "plan": plan.to_dict(),
        }

    def replan(
        self,
        plan: ExecutionPlan,
        *,
        reason: str,
        affected_capabilities: Tuple[str, ...] = ("client_intake", "gap_check", "synthesis"),
    ) -> List[str]:
        """Selectively invalidate only affected nodes & downstream dependents on new input."""
        invalidated: List[str] = []
        changed = True
        while changed:
            changed = False
            for node in plan.nodes:
                if node.status == "invalidated":
                    continue
                if node.capability in affected_capabilities or any(
                    d in invalidated for d in node.depends_on
                ):
                    node.status = "invalidated"
                    invalidated.append(node.task_id)
                    changed = True

        plan.stop_reason = ""
        event = {"reason": reason, "invalidated_nodes": invalidated}
        plan.replan_history.append(event)
        self.trace.log(
            "replan",
            status="ok",
            inputs={"reason": reason, "affected_capabilities": list(affected_capabilities)},
            outputs={"invalidated_nodes": invalidated},
        )
        return invalidated

    @staticmethod
    def _detect_parallel_overlap(plan: ExecutionPlan) -> bool:
        timed = [
            (n.start_time, n.end_time, n.task_id)
            for n in plan.nodes
            if n.start_time is not None and n.end_time is not None
        ]
        for i in range(len(timed)):
            s1, e1, _ = timed[i]
            for j in range(i + 1, len(timed)):
                s2, e2, _ = timed[j]
                if max(s1, s2) < min(e1, e2):
                    return True
        return False


def compute_resource_metrics(selected: List[str], needed: Set[str]) -> Dict[str, Any]:
    """Compute Task 1 capability-selection precision & recall against a checked set."""
    sel_set = set(selected)
    hits = len(sel_set & needed)
    precision = hits / len(sel_set) if sel_set else None
    recall = hits / len(needed) if needed else None
    return {
        "needed_count": len(needed),
        "selected_count": len(sel_set),
        "useful_hits": hits,
        "unnecessary_count": len(sel_set - needed),
        "resource_precision": round(precision, 4) if precision is not None else None,
        "resource_recall": round(recall, 4) if recall is not None else None,
    }
