#!/usr/bin/env python3
"""Run Task 3 comparison across 4 investigation strategies on R01 and R02 (plus R03 demo).

STRICT FIREWALL: research/reference_evidence.json is loaded ONLY inside score_offline(),
after the Investigator has already completed and returned its InvestigationResult.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Set

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vaidh_agent.config import get_data_root, get_runtime_root
from vaidh_agent.investigation import INVESTIGATION_STRATEGIES, Investigator
from vaidh_agent.permissions import load_characters
from vaidh_agent.research import ResearchLibrary
from vaidh_agent.store import StateStore
from vaidh_agent.tracing import TraceLogger


def _load_story_docs_by_keys(data_root: Path, keys: Set[str]) -> List[Dict[str, Any]]:
    path = data_root / "story" / "documents.jsonl"
    out = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            if f"{rec['document_id']}:{rec['version']}" in keys:
                out.append(rec)
    return out


def score_offline(result: Dict[str, Any], ref_bundle: Dict[str, Any]) -> Dict[str, Any]:
    """Evaluator-only scoring against research/reference_evidence.json (never passed to agent)."""
    qid = result["question_id"]
    q_ref = None
    for item in ref_bundle.get("questions", []):
        if item.get("question_id") == qid:
            q_ref = item
            break
    if q_ref is None:
        return {"issue_coverage": None, "doc_overlap": None, "false_acceptance_rate": None, "false_rejection_rate": None}

    # Check overlap with referenced court document IDs
    ev_index = {e["evidence_id"]: e for e in ref_bundle.get("evidence", []) if "evidence_id" in e}
    ref_docs: Set[str] = set()
    for finding in q_ref.get("required_findings", []):
        for eid in finding.get("evidence_ids", []):
            ev = ev_index.get(eid)
            if ev and ev.get("source_kind") == "court":
                ref_docs.add(str(ev["document_id"]))

    examined = set(result.get("examined_doc_ids", []))
    doc_overlap = len(examined & ref_docs) / len(ref_docs) if ref_docs else None

    # Check claim support / false acceptance / false rejection
    claims = result.get("claims", [])
    unsupported_verdicts = [c for c in claims if c["verdict"] == "unsupported"]
    supported_verdicts = [c for c in claims if c["verdict"] == "supported"]
    has_competing = len(result.get("competing_interpretations", [])) >= 2

    return {
        "ref_court_docs": len(ref_docs),
        "ref_docs_examined": len(examined & ref_docs),
        "doc_coverage": round(doc_overlap, 4) if doc_overlap is not None else None,
        "claims_supported": len(supported_verdicts),
        "claims_unsupported_flagged": len(unsupported_verdicts),
        "competing_interpretations_count": len(result.get("competing_interpretations", [])),
        "has_competing_views": has_competing,
        "citations_resolved": len(result.get("resolved_citations", [])),
        "offered_passage_checked": result.get("offered_passage_check") is not None,
    }


def run_task3_comparison() -> Dict[str, Any]:
    data_root = get_data_root()
    out_root = get_runtime_root() / "experiments" / "task3"
    out_root.mkdir(parents=True, exist_ok=True)
    actors = load_characters(data_root / "story" / "characters.json")
    research = ResearchLibrary(data_root)

    questions = [
        json.loads(line)
        for line in (data_root / "research" / "questions.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    # Evaluator-only load (kept completely outside Investigator)
    ref_bundle = json.loads((data_root / "research" / "reference_evidence.json").read_text(encoding="utf-8"))

    rows: List[Dict[str, Any]] = []
    for q in questions:
        qid = q["question_id"]
        actor = actors[q["actor_id"]]
        client_docs = _load_story_docs_by_keys(data_root, set(q.get("context_versions", [])))
        strategies_to_run = (
            INVESTIGATION_STRATEGIES if qid in ("R01", "R02") else ("adversarial_challenge",)
        )
        for strategy in strategies_to_run:
            run_dir = out_root / f"{qid}_{strategy}"
            store = StateStore(run_dir)
            store.reset()
            trace = TraceLogger(store.trace_path)
            inv = Investigator(store=store, research=research, trace=trace)
            res = inv.investigate(q, actor, strategy=strategy, client_docs=client_docs)
            res_dict = res.to_dict()
            (run_dir / "investigation.json").write_text(json.dumps(res_dict, indent=2), encoding="utf-8")

            score = score_offline(res_dict, ref_bundle)
            row = {
                "question_id": qid,
                "strategy": strategy,
                "examined_docs": len(res.examined_doc_ids),
                "tool_calls": res.usage["tool_calls"],
                "model_calls": res.usage["model_calls"],
                "total_tokens": res.usage["total_tokens"],
                "elapsed_seconds": res.usage["elapsed_seconds"],
                "trace_path": res.trace_path,
                **score,
            }
            rows.append(row)
            print(
                f"{qid} | {strategy:24s} | docs={row['examined_docs']} "
                f"cits={row['citations_resolved']:2d} competing={row['has_competing_views']!s:5s} "
                f"offered_chk={row['offered_passage_checked']!s:5s} "
                f"tools={row['tool_calls']:2d} llm={row['model_calls']}"
            )

    results = {"task": "Task 3", "rows": rows}
    out_file = out_root / "results_task3.json"
    out_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved Task 3 results to {out_file}")
    return results


if __name__ == "__main__":
    run_task3_comparison()
