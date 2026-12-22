"""Unit tests for Phase 3 (Task 1): orchestration, resource selection, parallelism, replanning."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

from vaidh_agent.config import get_data_root
from vaidh_agent.orchestration import (
    STRATEGIES,
    Orchestrator,
    build_plan,
    compute_resource_metrics,
    select_resources_for_request,
)
from vaidh_agent.permissions import load_characters
from vaidh_agent.research import ResearchLibrary
from vaidh_agent.store import StateStore
from vaidh_agent.tracing import TraceLogger


class TestPhase3Orchestration(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="vaidh_p3_"))
        self.actors = load_characters()
        self.arjun = self.actors["arjun"]
        self.store = StateStore(self.tmp_dir)
        self.trace = TraceLogger(self.store.trace_path)
        self.research = ResearchLibrary(get_data_root())
        self.seed = "sc-efbf193a24e75f12"

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_adaptive_selects_fewer_units_than_fixed_on_simple_request(self) -> None:
        req = "Fetch the court metadata and document type for this judgment."
        sel_adapt, skipped, _ = select_resources_for_request(req, strategy="adaptive")
        sel_fixed, _, _ = select_resources_for_request(req, strategy="fixed_sequential")
        self.assertEqual(set(sel_adapt), {"metadata", "document_type"})
        self.assertEqual(len(sel_fixed), 8)
        self.assertGreater(len(skipped), 0)

        m_adapt = compute_resource_metrics(sel_adapt, {"metadata", "document_type"})
        m_fixed = compute_resource_metrics(sel_fixed, {"metadata", "document_type"})
        self.assertEqual(m_adapt["resource_precision"], 1.0)
        self.assertEqual(m_adapt["resource_recall"], 1.0)
        self.assertLess(m_fixed["resource_precision"], m_adapt["resource_precision"])

    def test_all_four_strategies_execute_cleanly(self) -> None:
        for strategy in STRATEGIES:
            sub_dir = self.tmp_dir / strategy
            store = StateStore(sub_dir)
            trace = TraceLogger(store.trace_path)
            orch = Orchestrator(store=store, research=self.research, trace=trace)
            plan = build_plan(
                "Return metadata and citations for this judgment.",
                strategy=strategy,
                seed_doc_ids=[self.seed],
                include_client_docs=False,
            )
            res = orch.execute(plan, self.arjun, seed_doc_ids=[self.seed])
            self.assertEqual(res["completed_nodes"], res["total_nodes"])
            self.assertEqual(res["plan_errors"], [])
            self.assertGreater(res["usage"]["model_calls"], 0)

    def test_replan_preserves_unaffected_unit_nodes(self) -> None:
        self.store.put_document({
            "document_id": "matter-a-petition",
            "version": "v1",
            "matter": "A",
            "visibility": "matter_shared",
            "text": "Aster Components dispute for INR 480,000 invoice.",
        })
        orch = Orchestrator(store=self.store, research=self.research, trace=self.trace)
        plan = build_plan(
            "Prepare matter A brief with metadata and citations.",
            strategy="adaptive",
            seed_doc_ids=[self.seed],
            include_client_docs=True,
        )
        res1 = orch.execute(plan, self.arjun, seed_doc_ids=[self.seed])
        self.assertEqual(res1["stop_reason"], "awaiting_clarification")
        self.assertGreater(len(res1["clarification_questions"]), 0)

        invalidated = orch.replan(plan, reason="New client response v2 arrived")
        self.assertIn("intake_client_docs", invalidated)
        self.assertIn("synthesize_brief", invalidated)
        # Unrelated public court unit nodes should NOT be invalidated
        self.assertNotIn("unit_metadata", invalidated)
        self.assertNotIn("unit_citations", invalidated)

        res2 = orch.execute(plan, self.arjun, seed_doc_ids=[self.seed])
        self.assertEqual(res2["completed_nodes"], res2["total_nodes"])

    def test_unavailable_unit_degrades_gracefully(self) -> None:
        self.research.disable_unit("ner")
        try:
            orch = Orchestrator(store=self.store, research=self.research, trace=self.trace)
            plan = build_plan(
                "Extract entities and metadata for this judgment.",
                strategy="adaptive",
                seed_doc_ids=[self.seed],
                include_client_docs=False,
            )
            res = orch.execute(plan, self.arjun, seed_doc_ids=[self.seed])
            self.assertEqual(res["completed_nodes"], res["total_nodes"])
            self.assertTrue(any("ner" in err for err in res["execution_errors"]))
        finally:
            self.research.enable_unit("ner")


if __name__ == "__main__":
    unittest.main()
