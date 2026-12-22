"""Unit tests for Phase 6 (Task 4): observation windows, materiality, stale approvals, recovery."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

from vaidh_agent.config import get_data_root
from vaidh_agent.permissions import load_characters
from vaidh_agent.research import ResearchLibrary
from vaidh_agent.store import StateStore
from vaidh_agent.tracing import TraceLogger
from vaidh_agent.workflows import WORKFLOW_STRATEGIES, WorkflowEngine, assess_change_materiality


class TestPhase6Workflows(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="vaidh_p6_"))
        self.actors = load_characters()
        self.nisha = self.actors["nisha"]
        self.dev = self.actors["dev"]
        self.research = ResearchLibrary(get_data_root())

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_materiality_distinguishes_amended_notice_from_informal_noise(self) -> None:
        notice = {
            "document_id": "matter-a-court-notice",
            "version": "v2",
            "supersedes": "matter-a-court-notice:v1",
            "text": "Amended court notice rescheduling hearing.",
        }
        noise = {
            "document_id": "matter-a-informal-date",
            "version": "v1",
            "text": "Unconfirmed informal message about a possible date.",
        }
        a_notice = assess_change_materiality(notice)
        a_noise = assess_change_materiality(noise)
        self.assertTrue(a_notice.is_material)
        self.assertEqual(a_notice.action_type, "cancel_stale_approval")
        self.assertFalse(a_noise.is_material)
        self.assertEqual(a_noise.action_type, "no_action")

    def test_three_strategies_differ_on_observation_window_and_recover_without_duplicates(self) -> None:
        docs = [
            {
                "document_id": "matter-a-informal-date",
                "version": "v1",
                "matter": "A",
                "visibility": "matter_shared",
                "text": "Unconfirmed informal message.",
            },
            {
                "document_id": "matter-a-court-notice",
                "version": "v2",
                "matter": "A",
                "visibility": "matter_shared",
                "supersedes": "matter-a-court-notice:v1",
                "text": "Amended court notice.",
            },
        ]
        counts = {}
        for strat in WORKFLOW_STRATEGIES:
            run_dir = self.tmp_dir / strat
            store = StateStore(run_dir)
            trace = TraceLogger(store.trace_path)
            eng = WorkflowEngine(store=store, research=self.research, trace=trace)
            wres = eng.observe_window("E08", self.nisha, docs, strategy=strat)
            counts[strat] = len(wres["proposals_created"])

            # All 3 strategies must recover cleanly from commit_then_timeout_once
            payload = {"event_id": "CAL-1", "matter": "A", "visibility": "team_internal", "at": "2026-04-22T10:00:00+05:30"}
            approval = {
                "intent": "create_calendar_event",
                "matter": "A",
                "payload": payload,
                "source_versions": {"matter-a-court-notice": "v2"},
                "status": "approved",
            }
            eng.faults.arm("create_calendar_event", "commit_then_timeout_once", fault_key=f"f_{strat}")
            r1 = eng.execute_reminder_with_recovery(self.dev, payload, approval_record=approval, idempotency_key="k1")
            self.assertEqual(r1["status"], "timeout_after_commit")

            # Restart reload
            r_store = StateStore(run_dir)
            r_eng = WorkflowEngine(store=r_store, research=self.research, trace=TraceLogger(r_store.trace_path))
            r2 = r_eng.execute_reminder_with_recovery(self.dev, payload, approval_record=approval, idempotency_key="k1")
            self.assertTrue(r2["duplicate_prevented"])
            self.assertEqual(r_store.count_effects("create_calendar_event"), 1)

        self.assertEqual(counts["reactive"], 0)
        self.assertEqual(counts["proactive"], 2)
        self.assertEqual(counts["adaptive"], 1)


if __name__ == "__main__":
    unittest.main()
