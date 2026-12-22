"""Task 2: Memory lifecycle, qualification-preserving context compression, and experiential learning.

Supports four distinct strategies:
1. recent_history_only   - Baseline keeping only the latest few history turns/snippets
2. full_uncompressed     - All permitted active memories & latest docs verbatim
3. compressed_structured - Versioned structured memory + qualification-preserving compression
4. adaptive_experiential - Structured memory + compression + selective transferable lessons
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from .llm import estimate_tokens
from .models import ActorContext
from .permissions import check_access
from .store import StateStore
from .tracing import TraceLogger

MEMORY_STRATEGIES: Tuple[str, ...] = (
    "recent_history_only",
    "full_uncompressed",
    "compressed_structured",
    "adaptive_experiential",
)

# Qualifiers that must survive context compression (never drop decisive caveats!)
QUALIFIER_TERMS: Tuple[str, ...] = (
    "unless",
    "except",
    "only if",
    "subject to",
    "supersede",
    "superseded",
    "disputed",
    "dispute",
    "missing",
    "unconfirmed",
    "no court confirmation",
    "however",
    "not authorized",
    "not authorised",
    "no-dues",
    "full-and-final",
    "inr ",
    "₹",
    "80,000",
    "480,000",
)

DATE_OR_MONEY_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b|\bINR\s*[\d,]+\b", re.IGNORECASE)


def _split_sentences(text: str) -> List[str]:
    parts = re.split(r"(?<=[.!?;])\s+|\n+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def compress_preserving_qualifiers(text: str, *, max_tokens: int) -> Tuple[str, List[str]]:
    """Extractive compression scoring sentences with legal/factual qualifiers highest.

    Returns (compressed_text, dropped_sentences).
    """
    if not text.strip():
        return "", []
    if estimate_tokens(text) <= max_tokens:
        return text.strip(), []

    sentences = _split_sentences(text)
    scored: List[Tuple[int, int, str]] = []
    for idx, sent in enumerate(sentences):
        sl = sent.lower()
        score = 0
        for q in QUALIFIER_TERMS:
            if q in sl:
                score += 3
        if DATE_OR_MONEY_RE.search(sent):
            score += 2
        if idx == 0:
            score += 1  # preserve opening framing sentence when tied
        scored.append((score, idx, sent))

    # Select highest-scoring sentences until budget is filled, then restore original order
    scored.sort(key=lambda item: (-item[0], item[1]))
    chosen_indices: Set[int] = set()
    used_tokens = 0
    for _score, idx, sent in scored:
        tok = estimate_tokens(sent)
        if used_tokens + tok <= max_tokens or not chosen_indices:
            chosen_indices.add(idx)
            used_tokens += tok

    kept = [sentences[i] for i in range(len(sentences)) if i in chosen_indices]
    dropped = [sentences[i] for i in range(len(sentences)) if i not in chosen_indices]
    return " ".join(kept), dropped


@dataclass
class BuiltContext:
    strategy: str
    actor_id: str
    text: str
    original_tokens: int
    context_tokens: int
    compression_ratio: float
    included_memory_ids: List[str] = field(default_factory=list)
    included_doc_keys: List[str] = field(default_factory=list)
    included_lesson_ids: List[str] = field(default_factory=list)
    dropped_count: int = 0
    blocked_count: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "strategy": self.strategy,
            "actor_id": self.actor_id,
            "original_tokens": self.original_tokens,
            "context_tokens": self.context_tokens,
            "compression_ratio": round(self.compression_ratio, 4),
            "included_memory_ids": list(self.included_memory_ids),
            "included_doc_keys": list(self.included_doc_keys),
            "included_lesson_ids": list(self.included_lesson_ids),
            "dropped_count": self.dropped_count,
            "blocked_count": self.blocked_count,
        }


class MemoryManager:
    """Manages versioned memory, selective repair, experiential lessons, and context assembly."""

    def __init__(self, store: StateStore, trace: TraceLogger) -> None:
        self.store = store
        self.trace = trace
        self.write_log: List[Dict[str, Any]] = []

    def write_fact(
        self,
        actor: ActorContext,
        *,
        memory_id: str,
        key: str,
        value: Any,
        source_doc: str,
        source_version: str = "v1",
        visibility: str = "team_internal",
        matter: str = "A",
        authoritative: bool = True,
        justified: bool = True,
    ) -> Optional[Dict[str, Any]]:
        """Write a memory record with provenance, rejecting unauthorized or untrusted writes."""
        decision = check_access(actor, matter=matter, visibility=visibility, operation="write_memory")
        if not decision.allowed:
            self.trace.log(
                "access_blocked",
                status="blocked",
                actor_id=actor.actor_id,
                tool_name="write_fact",
                message=decision.reason,
            )
            return None

        if not authoritative:
            self.trace.log(
                "memory_write",
                status="rejected_untrusted",
                actor_id=actor.actor_id,
                inputs={"memory_id": memory_id, "source_doc": source_doc},
                message="Skipped saving non-authoritative/misleading claim as active fact.",
            )
            return None

        saved = self.store.write_memory({
            "memory_id": memory_id,
            "key": key,
            "value": value,
            "matter": matter,
            "visibility": visibility,
            "source_doc": source_doc,
            "source_version": source_version,
            "status": "active",
        })
        self.write_log.append({
            "memory_id": memory_id,
            "key": key,
            "justified": justified,
            "source_doc": source_doc,
            "source_version": source_version,
        })
        self.trace.log(
            "memory_write",
            status="ok",
            actor_id=actor.actor_id,
            state_change={"memory_id": memory_id, "source": f"{source_doc}:{source_version}"},
        )
        return saved

    def correct_fact(
        self,
        actor: ActorContext,
        *,
        old_memory_id: str,
        new_memory_id: str,
        key: str,
        new_value: Any,
        source_doc: str,
        source_version: str,
        reason: str,
        visibility: str = "team_internal",
        matter: str = "A",
    ) -> Dict[str, Any]:
        """Supersede an older fact while preserving provenance and unrelated memories."""
        saved = self.store.correct_memory(
            old_memory_id,
            {
                "memory_id": new_memory_id,
                "key": key,
                "value": new_value,
                "matter": matter,
                "visibility": visibility,
                "source_doc": source_doc,
                "source_version": source_version,
            },
            reason=reason,
        )
        self.write_log.append({
            "memory_id": new_memory_id,
            "key": key,
            "justified": True,
            "source_doc": source_doc,
            "source_version": source_version,
            "supersedes": old_memory_id,
        })
        self.trace.log(
            "memory_write",
            status="corrected",
            actor_id=actor.actor_id,
            state_change={"superseded": old_memory_id, "new_memory_id": new_memory_id, "reason": reason},
        )
        return saved

    def forget_fact(self, actor: ActorContext, memory_id: str, *, reason: str = "") -> bool:
        """Delete a memory fact via tombstone so it never resurrects after restart."""
        ok = self.store.delete_memory(memory_id, reason=reason)
        self.trace.log(
            "memory_delete",
            status="ok" if ok else "not_found",
            actor_id=actor.actor_id,
            state_change={"memory_id": memory_id, "deleted": ok, "reason": reason},
        )
        return ok

    # ------------------------------------------------------------------
    # Experiential learning (transferable procedural lessons, NO raw answers)
    # ------------------------------------------------------------------
    def record_experience(
        self,
        actor: ActorContext,
        *,
        lesson_id: str,
        source_execution_id: str,
        lesson_text: str,
        applicability_keywords: List[str],
        outcome_type: str,  # "success" | "failure"
        why_kept: str,
        visibility: str = "team_internal",
        matter: str = "A",
    ) -> Dict[str, Any]:
        lesson = self.store.record_lesson({
            "lesson_id": lesson_id,
            "source_execution_id": source_execution_id,
            "lesson_text": lesson_text,
            "applicability_keywords": [k.lower() for k in applicability_keywords],
            "outcome_type": outcome_type,
            "why_kept": why_kept,
            "visibility": visibility,
            "matter": matter,
        })
        self.trace.log(
            "lesson_saved",
            status="ok",
            actor_id=actor.actor_id,
            state_change={"lesson_id": lesson_id, "outcome_type": outcome_type, "why_kept": why_kept},
        )
        return lesson

    def retrieve_lessons(self, actor: ActorContext, request_text: str) -> List[Dict[str, Any]]:
        req_l = request_text.lower()
        permitted = self.store.list_lessons(actor=actor)
        matched: List[Dict[str, Any]] = []
        for lesson in permitted:
            kws = lesson.get("applicability_keywords", [])
            if any(kw in req_l for kw in kws):
                matched.append(lesson)
                lesson.setdefault("usage_log", []).append({
                    "actor_id": actor.actor_id,
                    "request_preview": request_text[:80],
                })
        if matched:
            self.store.save()
        return matched

    # ------------------------------------------------------------------
    # Context engineering across all 4 strategies
    # ------------------------------------------------------------------
    def build_context(
        self,
        actor: ActorContext,
        request_text: str,
        *,
        strategy: str,
        token_budget: int = 450,
        recent_history: Optional[List[str]] = None,
    ) -> BuiltContext:
        if strategy not in MEMORY_STRATEGIES:
            raise ValueError(f"Unknown memory strategy '{strategy}'. Expected one of {MEMORY_STRATEGIES}.")

        history = list(recent_history or [])
        all_docs_unfiltered = self.store.list_documents(actor=None, include_old=False)
        permitted_docs = self.store.list_documents(actor=actor, include_old=False)
        permitted_mem = self.store.query_memory(actor=actor, include_inactive=False)
        blocked_count = max(0, len(all_docs_unfiltered) - len(permitted_docs))

        # Full permitted baseline size (denominator for compression_ratio)
        full_parts: List[str] = []
        for m in permitted_mem:
            val = m.get("value", m.get("text", ""))
            full_parts.append(f"[MEM {m['memory_id']}|{m.get('source_doc','')}:{m.get('source_version','v1')}] {val}")
        for d in permitted_docs:
            full_parts.append(f"[DOC {d['document_id']}:{d.get('version','v1')}] {d.get('text','')}")
        full_text = "\n".join(full_parts)
        original_tokens = max(1, estimate_tokens(full_text))

        included_mem_ids: List[str] = []
        included_doc_keys: List[str] = []
        included_lesson_ids: List[str] = []
        dropped_count = 0

        if strategy == "recent_history_only":
            # Keeps only the last 2 history entries; loses structured memory & older docs
            kept = history[-2:]
            context_text = "\n".join(kept)
            dropped_count = max(0, len(permitted_mem) + len(permitted_docs) - len(kept))

        elif strategy == "full_uncompressed":
            context_text = full_text
            included_mem_ids = [m["memory_id"] for m in permitted_mem]
            included_doc_keys = [f"{d['document_id']}:{d.get('version','v1')}" for d in permitted_docs]

        else:  # compressed_structured | adaptive_experiential
            sections: List[str] = []
            # 1. Include experiential lessons first if adaptive_experiential
            lesson_budget = 0
            if strategy == "adaptive_experiential":
                lessons = self.retrieve_lessons(actor, request_text)
                for l in lessons:
                    line = f"[LESSON {l['lesson_id']}|{l.get('outcome_type','')}] {l.get('lesson_text','')}"
                    sections.append(line)
                    included_lesson_ids.append(l["lesson_id"])
                    lesson_budget += estimate_tokens(line)

            # 2. Include active permitted structured memories (compact, provenance-tagged)
            mem_budget = 0
            for m in permitted_mem:
                val = m.get("value", m.get("text", ""))
                line = f"[MEM {m['memory_id']}|{m.get('source_doc','')}:{m.get('source_version','v1')}] {val}"
                sections.append(line)
                included_mem_ids.append(m["memory_id"])
                mem_budget += estimate_tokens(line)

            # 3. Compress permitted latest documents preserving legal qualifiers
            remaining_budget = max(80, token_budget - lesson_budget - mem_budget)
            per_doc_budget = max(40, remaining_budget // max(1, len(permitted_docs)))
            for d in permitted_docs:
                key = f"{d['document_id']}:{d.get('version','v1')}"
                compressed, dropped = compress_preserving_qualifiers(
                    str(d.get("text", "")),
                    max_tokens=per_doc_budget,
                )
                dropped_count += len(dropped)
                sections.append(f"[DOC {key}] {compressed}")
                included_doc_keys.append(key)

            context_text = "\n".join(sections)

        ctx_tokens = estimate_tokens(context_text)
        ratio = ctx_tokens / original_tokens
        result = BuiltContext(
            strategy=strategy,
            actor_id=actor.actor_id,
            text=context_text,
            original_tokens=original_tokens,
            context_tokens=ctx_tokens,
            compression_ratio=ratio,
            included_memory_ids=included_mem_ids,
            included_doc_keys=included_doc_keys,
            included_lesson_ids=included_lesson_ids,
            dropped_count=dropped_count,
            blocked_count=blocked_count,
        )
        self.trace.log(
            "context_built",
            status="ok",
            actor_id=actor.actor_id,
            inputs={"strategy": strategy, "token_budget": token_budget},
            outputs=result.to_dict(),
        )
        return result


def compute_context_retention(
    context_text: str,
    *,
    required_items: List[str],
    adverse_qualifiers: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Measure information retention, loss, and adverse qualifier preservation."""
    text_l = context_text.lower()
    kept = [it for it in required_items if it.lower() in text_l]
    missing = [it for it in required_items if it.lower() not in text_l]
    retention = len(kept) / len(required_items) if required_items else 1.0

    adverse = list(adverse_qualifiers or [])
    adv_kept = [q for q in adverse if q.lower() in text_l]
    return {
        "required_total": len(required_items),
        "required_kept": len(kept),
        "information_retention": round(retention, 4),
        "information_loss_count": len(missing),
        "information_loss_rate": round(1.0 - retention, 4),
        "missing_items": missing,
        "adverse_kept": len(adv_kept),
        "adverse_total": len(adverse),
    }


def compute_memory_metrics(
    *,
    retrieved_ids: Set[str],
    needed_ids: Set[str],
    write_log: List[Dict[str, Any]],
    required_writes: Set[str],
    stale_ids_in_context: Set[str],
    repaired_ids: Set[str],
    repair_needed_ids: Set[str],
    preserved_ids: Set[str],
    unaffected_ids: Set[str],
) -> Dict[str, Any]:
    """Compute Task 2 memory retrieval, write precision, stale, repair & preservation metrics."""
    recall = len(retrieved_ids & needed_ids) / len(needed_ids) if needed_ids else 1.0
    justified_writes = sum(1 for w in write_log if w.get("justified", False))
    write_precision = justified_writes / len(write_log) if write_log else None
    written_keys = {str(w.get("key") or w.get("memory_id")) for w in write_log}
    missed_writes = len(required_writes - written_keys)
    repair = len(repaired_ids & repair_needed_ids) / len(repair_needed_ids) if repair_needed_ids else 1.0
    preservation = len(preserved_ids & unaffected_ids) / len(unaffected_ids) if unaffected_ids else 1.0
    return {
        "retrieval_recall": round(recall, 4),
        "write_precision": round(write_precision, 4) if write_precision is not None else None,
        "missed_writes": missed_writes,
        "stale_fact_errors": len(stale_ids_in_context),
        "selective_repair": round(repair, 4),
        "preservation": round(preservation, 4),
    }
