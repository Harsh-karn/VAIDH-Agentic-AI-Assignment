"""Unit tests for Phase 5 (Task 3): autonomous investigation, citations, adversarial challenge."""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path

from vaidh_agent.config import get_data_root
from vaidh_agent.investigation import INVESTIGATION_STRATEGIES, Investigator
from vaidh_agent.permissions import load_characters
from vaidh_agent.research import ResearchLibrary
from vaidh_agent.store import StateStore
from vaidh_agent.tracing import TraceLogger


class TestPhase5Investigation(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data_root = get_data_root()
        cls.research = ResearchLibrary(cls.data_root)
        cls.actors = load_characters()
        cls.questions = [
            json.loads(line)
            for line in (cls.data_root / "research" / "questions.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def setUp(self) -> None:
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="vaidh_p5_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_all_strategies_run_on_r01_and_adversarial_adds_competing_views(self) -> None:
        r01 = next(q for q in self.questions if q["question_id"] == "R01")
        actor = self.actors[r01["actor_id"]]
        for strat in INVESTIGATION_STRATEGIES:
            store = StateStore(self.tmp_dir / strat)
            trace = TraceLogger(store.trace_path)
            inv = Investigator(store=store, research=self.research, trace=trace)
            res = inv.investigate(r01, actor, strategy=strat)
            self.assertEqual(res.question_id, "R01")
            self.assertGreater(len(res.claims), 0)
            self.assertGreater(len(res.missing_facts), 0)
            if strat in ("adversarial_challenge", "metadata_profile_check"):
                self.assertGreaterEqual(len(res.competing_interpretations), 2)
                self.assertIsNotNone(res.offered_passage_check)
            else:
                self.assertEqual(len(res.competing_interpretations), 0)

    def test_unavailable_citations_unit_degrades_cleanly(self) -> None:
        r02 = next(q for q in self.questions if q["question_id"] == "R02")
        actor = self.actors[r02["actor_id"]]
        self.research.disable_unit("citations")
        try:
            store = StateStore(self.tmp_dir / "no_cit")
            trace = TraceLogger(store.trace_path)
            inv = Investigator(store=store, research=self.research, trace=trace)
            res = inv.investigate(r02, actor, strategy="adversarial_challenge")
            self.assertEqual(res.resolved_citations, [])
            self.assertGreater(len(res.claims), 0)
        finally:
            self.research.enable_unit("citations")


if __name__ == "__main__":
    unittest.main()
