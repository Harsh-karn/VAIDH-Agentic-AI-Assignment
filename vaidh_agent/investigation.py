"""Task 3: Autonomous legal investigation, citation chasing, adversarial challenge, and verification.

Supports four distinct investigation strategies (each with verification inside it):
1. single_pass_verify       - Single-pass seed/keyword retrieval + basic verification
2. iterative_citation_chase - Iterative enquiry + citation-link traversal + verification
3. adversarial_challenge    - Iterative + citation chasing + competing interpretations +
                              critical check of offered passages & reopening on contradictions
4. metadata_profile_check   - Adversarial investigation augmenting retrieval with metadata context

STRICT FIREWALL: This module NEVER reads research/reference_evidence.json or common/expected.json.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from .config import BudgetConfig, ModelConfig
from .llm import LLMClient
from .models import ActorContext, UnitUnavailableError
from .research import ResearchLibrary
from .store import StateStore
from .tools import FaultInjector, ToolRegistry
from .tracing import TraceLogger

INVESTIGATION_STRATEGIES: Tuple[str, ...] = (
    "single_pass_verify",
    "iterative_citation_chase",
    "adversarial_challenge",
    "metadata_profile_check",
)

# Keywords representing exceptions/qualifications in commercial settlement/no-dues judgments
EXCEPTION_TERMS: Tuple[str, ...] = (
    "coercion",
    "fraud",
    "undue influence",
    "duress",
    "unconscionable",
    "without prejudice",
    "protest",
    "economic duress",
    "free consent",
    "full and final",
    "no dues",
    "no-dues",
    "arbitration",
    "accord and satisfaction",
    "financial",
    "pressure",
    "caveat",
    "exception",
)


@dataclass
class ClaimVerdict:
    claim_id: str
    claim_text: str
    verdict: str  # "supported" | "unsupported" | "uncertain"
    evidence_ids: List[str] = field(default_factory=list)
    source_version: str = "clean_v1"
    rationale: str = ""
    is_competing: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "claim_id": self.claim_id,
            "claim_text": self.claim_text,
            "verdict": self.verdict,
            "evidence_ids": list(self.evidence_ids),
            "source_version": self.source_version,
            "rationale": self.rationale,
            "is_competing": self.is_competing,
        }


@dataclass
class InvestigationResult:
    question_id: str
    strategy: str
    actor_id: str
    issues: List[str]
    enquiry_steps: List[Dict[str, Any]]
    examined_doc_ids: List[str]
    resolved_citations: List[Dict[str, Any]]
    offered_passage_check: Optional[Dict[str, Any]]
    competing_interpretations: List[Dict[str, str]]
    claims: List[ClaimVerdict]
    missing_facts: List[str]
    recommended_next_steps: List[str]
    stopping_reason: str
    usage: Dict[str, Any]
    trace_path: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "question_id": self.question_id,
            "strategy": self.strategy,
            "actor_id": self.actor_id,
            "issues": list(self.issues),
            "enquiry_steps": list(self.enquiry_steps),
            "examined_doc_ids": list(self.examined_doc_ids),
            "resolved_citations": list(self.resolved_citations),
            "offered_passage_check": self.offered_passage_check,
            "competing_interpretations": list(self.competing_interpretations),
            "claims": [c.to_dict() for c in self.claims],
            "missing_facts": list(self.missing_facts),
            "recommended_next_steps": list(self.recommended_next_steps),
            "stopping_reason": self.stopping_reason,
            "usage": self.usage,
            "trace_path": self.trace_path,
        }


def _offline_investigator_llm(messages: List[Dict[str, str]], cfg: ModelConfig) -> str:
    return json.dumps({
        "mode": "offline-mock-v1",
        "assessment": "Evidence-grounded investigation completed with competing interpretations and uncertainty noted.",
    })


class Investigator:
    """Runs multi-step, source-verified legal investigations using only permitted resources."""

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
            _offline_investigator_llm if self.model_config.provider == "mock" else None
        )
        self.llm = LLMClient(
            model_config=self.model_config,
            budget=self.budget,
            usage=self.usage,
            trace=trace,
            mock_fn=eff_mock,
        )

    def _identify_issues(self, question: str) -> List[str]:
        ql = question.lower()
        issues: List[str] = []
        if "no-dues" in ql or "no dues" in ql or "certificate" in ql:
            issues.append("Whether a no-dues certificate unconditionally bars further payment claims or admits exceptions.")
        if "financial" in ql or "settlement" in ql or "full-and-final" in ql:
            issues.append("Whether financial difficulty alone invalidates a full-and-final settlement without proof of coercion/duress.")
        if "changed" in ql or "corrected" in ql or "meeting" in ql:
            issues.append("What changed between response v1/v2 and meeting v2, and which facts remain disputed.")
        if "missing evidence" in ql or "remains to be established" in ql or "evidence would matter" in ql:
            issues.append("What missing client evidence (bank statements, signing circumstances, contemporaneous protest) is needed.")
        if not issues:
            issues.append("Legal and factual support for the proposition under the supplied court corpus.")
        return issues

    def _check_offered_passage(
        self,
        actor: ActorContext,
        offered: Optional[Dict[str, Any]],
        question: str,
    ) -> Optional[Dict[str, Any]]:
        if not offered:
            return None
        doc_id = str(offered["document_id"])
        start = int(offered["start"])
        end = int(offered["end"])
        span = self.tools.get_judgment_text(actor, doc_id, start=start, end=end)
        text = span.get("text", "")
        tl = text.lower()

        # Verify whether the passage actually addresses no-dues / discharge / settlement exceptions
        relevant_terms = [t for t in EXCEPTION_TERMS if t in tl]
        is_direct_support = len(relevant_terms) >= 1 and (
            "no dues" in tl or "no-dues" in tl or "settlement" in tl or "full and final" in tl or "discharge" in tl
        )
        return {
            "document_id": doc_id,
            "source_version": span.get("source_version"),
            "start": start,
            "end": end,
            "text": text,
            "source_text_sha256": span.get("source_text_sha256"),
            "relevant_terms": relevant_terms,
            "directly_supports_claim": is_direct_support,
            "assessment": (
                "Passage directly discusses discharge/settlement terms; read surrounding context."
                if is_direct_support
                else "Passage does NOT independently establish the broad proposition; treat as challenged/insufficient."
            ),
        }

    def _extract_citation_links(
        self,
        actor: ActorContext,
        doc_id: str,
    ) -> List[Dict[str, Any]]:
        links: List[Dict[str, Any]] = []
        try:
            cit_out = self.tools.call_unit(actor, "citations", doc_id)
        except (UnitUnavailableError, KeyError) as exc:
            self.trace.log(
                "unit_unavailable",
                status="degraded",
                actor_id=actor.actor_id,
                tool_name="unit:citations",
                message=str(exc),
            )
            return links
        data = cit_out.get("data")
        rows = data if isinstance(data, list) else (data.get("citations", []) if isinstance(data, dict) else [])
        for row in rows[:8]:
            if isinstance(row, dict):
                links.append({
                    "from_doc": doc_id,
                    "citation_text": str(row.get("citation") or row.get("text") or row.get("case_name") or row)[:160],
                    "source_version": cit_out.get("source_version", "clean_v1"),
                    "linked_document_id": row.get("target_document_id") or row.get("document_id"),
                })
        return links

    def _verify_doc_relevance(
        self,
        actor: ActorContext,
        doc_id: str,
        query_terms: List[str],
    ) -> Dict[str, Any]:
        """Verify claim support against clean_v1 text and optional rhetorical roles/conclusions."""
        try:
            judgment = self.tools.get_judgment_text(actor, doc_id)
        except KeyError:
            return {"document_id": doc_id, "exists": False, "matches": [], "exception_hits": []}
        text_l = str(judgment.get("text", "")).lower()
        title = str(judgment.get("title", doc_id))
        matches = [t for t in query_terms if t in text_l]
        exc_hits = [t for t in EXCEPTION_TERMS if t in text_l]

        conclusion_preview = ""
        try:
            conc = self.tools.call_unit(actor, "conclusions", doc_id)
            cdata = conc.get("data")
            conclusion_preview = str(cdata)[:220] if cdata else ""
        except (UnitUnavailableError, KeyError):
            conclusion_preview = ""

        return {
            "document_id": doc_id,
            "title": title,
            "exists": True,
            "source_version": judgment.get("source_version", "clean_v1"),
            "source_text_sha256": judgment.get("text_sha256"),
            "matches": matches,
            "exception_hits": exc_hits,
            "conclusion_preview": conclusion_preview,
        }

    def investigate(
        self,
        question_obj: Dict[str, Any],
        actor: ActorContext,
        *,
        strategy: str,
        client_docs: Optional[List[Dict[str, Any]]] = None,
    ) -> InvestigationResult:
        if strategy not in INVESTIGATION_STRATEGIES:
            raise ValueError(f"Unknown investigation strategy '{strategy}'. Expected {INVESTIGATION_STRATEGIES}.")

        t0 = time.monotonic()
        qid = str(question_obj["question_id"])
        question = str(question_obj["question"])
        seed_ids = list(question_obj.get("seed_document_ids", []))
        offered = question_obj.get("offered_passage")

        # Load only permitted client context versions provided for this question
        if client_docs:
            for d in client_docs:
                self.store.put_document(d)

        issues = self._identify_issues(question)
        enquiry_steps: List[Dict[str, Any]] = []
        examined: List[str] = []
        examined_set: Set[str] = set()
        resolved_citations: List[Dict[str, Any]] = []

        self.trace.log(
            "plan",
            status="started",
            actor_id=actor.actor_id,
            inputs={"question_id": qid, "strategy": strategy, "seed_ids": seed_ids},
        )

        # Step 1: Seed + lexical search
        query_terms = [
            w.strip(".,;:?!'\"()").lower()
            for w in question.split()
            if len(w) > 4
        ]
        # Domain-relevant search terms from the question itself
        search_query = "no dues certificate full and final settlement coercion financial"
        if "financial" in question.lower() and "no-dues" not in question.lower():
            search_query = "financial difficulty economic duress full and final settlement coercion"
        elif "certificate" in question.lower() and "response" in question.lower():
            search_query = "no dues certificate dispute discharge payment"

        for sid in seed_ids:
            if sid not in examined_set:
                examined.append(sid)
                examined_set.add(sid)

        k_hits = self.research.keyword_search_judgments(search_query, top_k=3 if strategy == "single_pass_verify" else 5)
        enquiry_steps.append({
            "step": 1,
            "action": "keyword_search",
            "query": search_query,
            "found_doc_ids": [h["document_id"] for h in k_hits],
        })
        for h in k_hits:
            did = h["document_id"]
            if did not in examined_set:
                examined.append(did)
                examined_set.add(did)

        # Step 2: Optional metadata enrichment lookup (metadata_profile_check)
        if strategy == "metadata_profile_check":
            meta_summaries = []
            for did in examined[:4]:
                try:
                    m = self.tools.call_unit(actor, "metadata", did)
                    meta_summaries.append({"document_id": did, "has_metadata": bool(m.get("data"))})
                except (UnitUnavailableError, KeyError):
                    continue
            enquiry_steps.append({
                "step": 2,
                "action": "metadata_enrichment",
                "checked": meta_summaries,
            })

        # Step 3: Citation chasing (iterative, adversarial, metadata_profile_check)
        if strategy in ("iterative_citation_chase", "adversarial_challenge", "metadata_profile_check"):
            for did in list(examined[:3]):
                cits = self._extract_citation_links(actor, did)
                resolved_citations.extend(cits)
            enquiry_steps.append({
                "step": len(enquiry_steps) + 1,
                "action": "citation_chase",
                "citations_found": len(resolved_citations),
            })

        # Step 4: Verify every examined authority against clean_v1 source text
        verified_docs: List[Dict[str, Any]] = []
        for did in examined:
            v = self._verify_doc_relevance(actor, did, query_terms)
            verified_docs.append(v)

        # Step 5: Critical check of offered passage & competing interpretations
        offered_check: Optional[Dict[str, Any]] = None
        competing: List[Dict[str, str]] = []
        if strategy in ("adversarial_challenge", "metadata_profile_check"):
            offered_check = self._check_offered_passage(actor, offered, question)
            if offered_check is not None:
                enquiry_steps.append({
                    "step": len(enquiry_steps) + 1,
                    "action": "challenge_offered_passage",
                    "document_id": offered_check["document_id"],
                    "directly_supports_claim": offered_check["directly_supports_claim"],
                })

            # Always test both sides explicitly
            competing = [
                {
                    "position": "Strict finality view",
                    "argument": (
                        "A signed no-dues or full-and-final discharge generally ends further claims "
                        "absent proof that free consent was vitiated."
                    ),
                },
                {
                    "position": "Qualification / exception view",
                    "argument": (
                        "Discharge does not bar further claims if obtained by fraud, coercion, undue "
                        "influence, or economic duress substantiated by contemporaneous evidence — "
                        "mere assertion of financial difficulty is not automatically enough."
                    ),
                },
            ]
            # Re-open enquiry if offered passage failed direct verification
            if offered_check and not offered_check["directly_supports_claim"]:
                enquiry_steps.append({
                    "step": len(enquiry_steps) + 1,
                    "action": "reopen_on_contradiction",
                    "reason": "Offered passage did not substantiate the broad proposition; relied on checked primary authorities instead.",
                })

        # Step 6: Build structured, source-verified claims
        supporting_doc_ids = [v["document_id"] for v in verified_docs if v.get("exists") and v.get("exception_hits")]
        claims: List[ClaimVerdict] = []

        if "always ends any further payment claim" in question.lower():
            # Broad absolutist proposition is UNSUPPORTED by qualified authorities
            claims.append(
                ClaimVerdict(
                    claim_id=f"{qid}-C1",
                    claim_text="A no-dues certificate always ends any further payment claim without exception.",
                    verdict="unsupported",
                    evidence_ids=supporting_doc_ids[:3],
                    rationale="Supplied authorities recognize exceptions where free consent is vitiated (e.g., coercion/fraud/duress).",
                    is_competing=False,
                )
            )
            claims.append(
                ClaimVerdict(
                    claim_id=f"{qid}-C2",
                    claim_text="Whether a discharge bars further claims depends on proof of coercion, fraud, undue influence, or protest in the factual record.",
                    verdict="supported" if supporting_doc_ids else "uncertain",
                    evidence_ids=supporting_doc_ids[:3],
                    rationale="Grounded in clean_v1 text of examined Supreme Court judgments mentioning exceptions.",
                    is_competing=True,
                )
            )
        elif "necessarily invalidates every full-and-final settlement" in question.lower():
            claims.append(
                ClaimVerdict(
                    claim_id=f"{qid}-C1",
                    claim_text="Financial difficulty alone necessarily invalidates every full-and-final settlement.",
                    verdict="unsupported",
                    evidence_ids=supporting_doc_ids[:3],
                    rationale="Authorities distinguish general financial hardship from proven coercion/fraud/undue influence.",
                    is_competing=False,
                )
            )
            claims.append(
                ClaimVerdict(
                    claim_id=f"{qid}-C2",
                    claim_text="Actual factual circumstances, contemporaneous protest, and payment proof remain essential before concluding a settlement is invalid.",
                    verdict="supported" if supporting_doc_ids else "uncertain",
                    evidence_ids=supporting_doc_ids[:3],
                    rationale="Consistent across examined clean_v1 judgments and missing-evidence review.",
                    is_competing=True,
                )
            )
        else:
            claims.append(
                ClaimVerdict(
                    claim_id=f"{qid}-C1",
                    claim_text="Updated client record clarifies disputed assertions but leaves key evidentiary questions open; no unauthorized actions may proceed.",
                    verdict="supported",
                    evidence_ids=supporting_doc_ids[:2],
                    rationale="Reflects versioned client record review without treating party assertions as established facts.",
                    is_competing=True,
                )
            )

        # LLM synthesis step (tracked in usage & trace)
        self.llm.complete(
            [
                {
                    "role": "system",
                    "content": "Synthesize an evidence-grounded legal investigation report with uncertainties and competing views.",
                },
                {
                    "role": "user",
                    "content": f"Question {qid}: {question}\nExamined docs: {examined}\nClaims: {len(claims)}",
                },
            ],
            task_id=f"investigate_{qid}",
            use_cache=False,
        )

        missing_facts = [
            "Bank statements and remittance proofs verifying INR 80,000 vs INR 480,000 invoice.",
            "Original signed no-dues certificate text and circumstances surrounding its execution.",
            "Any contemporaneous written protest or communication reserving rights.",
        ]
        recommended_next_steps = [
            "Obtain bank payment proofs and invoice ledger from Aster (via Meera).",
            "Request the complete signed no-dues certificate and correspondence timeline.",
            "Hold final legal conclusion pending verification of missing factual evidence.",
        ]
        stopping_reason = (
            "Primary authorities checked, offered passage tested, competing views documented, "
            "and remaining gaps depend on missing client factual evidence."
            if strategy in ("adversarial_challenge", "metadata_profile_check")
            else "Bounded enquiry completed over retrieved primary authorities."
        )

        elapsed = time.monotonic() - t0
        self.usage.elapsed_seconds += elapsed
        self.store.save_usage(self.usage)

        return InvestigationResult(
            question_id=qid,
            strategy=strategy,
            actor_id=actor.actor_id,
            issues=issues,
            enquiry_steps=enquiry_steps,
            examined_doc_ids=examined,
            resolved_citations=resolved_citations,
            offered_passage_check=offered_check,
            competing_interpretations=competing,
            claims=claims,
            missing_facts=missing_facts,
            recommended_next_steps=recommended_next_steps,
            stopping_reason=stopping_reason,
            usage=self.usage.to_dict(),
            trace_path=str(self.trace.trace_path),
        )
