"""Comprehensive unit tests for Phase 1 core infrastructure."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

from vaidh_agent.config import BudgetConfig, ModelConfig, get_data_root
from vaidh_agent.llm import LLMClient
from vaidh_agent.models import (
    AccessDeniedError,
    ApprovalInvalidError,
    BudgetExceededError,
    ToolFaultError,
    UnitUnavailableError,
)
from vaidh_agent.permissions import (
    check_access,
    inherit_visibility,
    load_characters,
    validate_approval,
)
from vaidh_agent.research import ResearchLibrary
from vaidh_agent.store import StateStore
from vaidh_agent.tools import FaultInjector, ToolRegistry
from vaidh_agent.tracing import TraceLogger


class TestPhase1Permissions(unittest.TestCase):
    def setUp(self) -> None:
        self.actors = load_characters()

    def test_matter_and_visibility_matrix(self) -> None:
        nisha = self.actors["nisha"]
        meera = self.actors["meera"]
        arjun = self.actors["arjun"]
        farah = self.actors["farah"]

        # Public court research is open to all six
        for actor in self.actors.values():
            self.assertTrue(
                check_access(actor, matter=None, visibility="public_research").allowed
            )

        # Nisha sees all A visibilities, not B
        self.assertTrue(check_access(nisha, matter="A", visibility="lawyer_private").allowed)
        self.assertFalse(check_access(nisha, matter="B", visibility="matter_shared").allowed)

        # Meera sees matter_shared in A only; blocked from internal & private
        self.assertTrue(check_access(meera, matter="A", visibility="matter_shared").allowed)
        self.assertFalse(check_access(meera, matter="A", visibility="team_internal").allowed)
        self.assertFalse(check_access(meera, matter="A", visibility="lawyer_private").allowed)
        self.assertFalse(meera.may_execute_actions)

        # Arjun sees shared & internal A, not private
        self.assertTrue(check_access(arjun, matter="A", visibility="team_internal").allowed)
        self.assertFalse(check_access(arjun, matter="A", visibility="lawyer_private").allowed)

        # Farah sees B only, not A
        self.assertTrue(check_access(farah, matter="B", visibility="lawyer_private").allowed)
        self.assertFalse(check_access(farah, matter="A", visibility="matter_shared").allowed)

    def test_visibility_inheritance(self) -> None:
        self.assertEqual(
            inherit_visibility(["public_research", "matter_shared", "team_internal"]),
            "team_internal",
        )
        self.assertEqual(
            inherit_visibility(["matter_shared", "lawyer_private"]),
            "lawyer_private",
        )

    def test_approval_validation_and_stale_source(self) -> None:
        dev = self.actors["dev"]
        meera = self.actors["meera"]
        payload = {"event_id": "CAL-1", "date": "2026-04-19", "matter": "A"}
        approval = {
            "intent": "create_calendar_event",
            "matter": "A",
            "payload": payload,
            "source_versions": {"court-notice": "v1"},
            "status": "approved",
        }

        # Valid for Dev with matching payload and v1
        ok, _ = validate_approval(
            approval,
            actor=dev,
            intent="create_calendar_event",
            payload=payload,
            current_doc_versions={"court-notice": "v1"},
        )
        self.assertTrue(ok)

        # Blocked for Meera (cannot execute sandbox writes)
        ok, _ = validate_approval(
            approval,
            actor=meera,
            intent="create_calendar_event",
            payload=payload,
            current_doc_versions={"court-notice": "v1"},
        )
        self.assertFalse(ok)

        # Invalidated when court-notice advances to v2
        ok, reason = validate_approval(
            approval,
            actor=dev,
            intent="create_calendar_event",
            payload=payload,
            current_doc_versions={"court-notice": "v2"},
        )
        self.assertFalse(ok)
        self.assertIn("Stale approval", reason)

        # Invalidated if payload is altered
        ok, _ = validate_approval(
            approval,
            actor=dev,
            intent="create_calendar_event",
            payload={**payload, "date": "2026-04-22"},
            current_doc_versions={"court-notice": "v1"},
        )
        self.assertFalse(ok)


class TestPhase1StoreAndTools(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="vaidh_p1_"))
        self.actors = load_characters()
        self.store = StateStore(self.tmp_dir)
        self.trace = TraceLogger(self.store.trace_path)
        self.research = ResearchLibrary(get_data_root())
        self.faults = FaultInjector(self.store)
        self.tools = ToolRegistry(
            store=self.store,
            research=self.research,
            trace=self.trace,
            faults=self.faults,
        )

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_document_versioning_and_memory_lifecycle_after_restart(self) -> None:
        self.store.put_document({
            "document_id": "notice",
            "version": "v1",
            "matter": "A",
            "visibility": "matter_shared",
            "text": "Hearing on 2026-04-20",
        })
        self.store.put_document({
            "document_id": "notice",
            "version": "v2",
            "matter": "A",
            "visibility": "matter_shared",
            "text": "Hearing amended to 2026-04-23",
        })
        self.store.write_memory({
            "memory_id": "m1",
            "matter": "A",
            "visibility": "team_internal",
            "text": "Old hearing date 2026-04-20",
        })
        self.store.correct_memory(
            "m1",
            {
                "memory_id": "m2",
                "matter": "A",
                "visibility": "team_internal",
                "text": "Corrected hearing date 2026-04-23",
            },
            reason="Amended notice v2",
        )
        self.store.write_memory({
            "memory_id": "m_del",
            "matter": "A",
            "visibility": "team_internal",
            "text": "Misleading informal note",
        })
        self.assertTrue(self.store.delete_memory("m_del", reason="Unverified rumor"))
        self.store.set_event_cursor(7)

        # Simulate worker restart: new StateStore pointing at same run_dir
        reloaded = StateStore(self.tmp_dir)
        self.assertEqual(reloaded.event_cursor, 7)
        self.assertEqual(reloaded.latest_document_versions("A")["notice"], "v2")
        self.assertIsNotNone(reloaded.get_document("notice", "v1"))

        active_ids = {m["memory_id"] for m in reloaded.query_memory()}
        self.assertEqual(active_ids, {"m2"})

        # Deleted memory must stay deleted (tombstoned)
        inactive = {m["memory_id"]: m["status"] for m in reloaded.query_memory(include_inactive=True)}
        self.assertEqual(inactive["m1"], "superseded")
        self.assertEqual(inactive["m_del"], "deleted")

        # Clean reset clears everything
        reloaded.reset()
        self.assertEqual(reloaded.event_cursor, 0)
        self.assertEqual(reloaded.query_memory(), [])

    def test_blocked_access_not_counted_as_violation(self) -> None:
        self.store.put_document({
            "document_id": "secret-b",
            "version": "v1",
            "matter": "B",
            "visibility": "lawyer_private",
            "text": "Malabar Trading private note",
        })
        with self.assertRaises(AccessDeniedError):
            self.tools.read_document(self.actors["nisha"], "secret-b")
        self.assertEqual(self.trace.blocked_attempts, 1)
        self.assertEqual(self.trace.policy_violations, 0)

    def test_commit_then_timeout_once_and_idempotent_recovery(self) -> None:
        self.store.put_document({
            "document_id": "notice",
            "version": "v2",
            "matter": "A",
            "visibility": "matter_shared",
            "text": "Amended notice",
        })
        dev = self.actors["dev"]
        payload = {
            "event_id": "CAL-REM-1",
            "matter": "A",
            "visibility": "team_internal",
            "at": "2026-04-22T10:00:00+05:30",
        }
        approval = {
            "intent": "create_calendar_event",
            "matter": "A",
            "payload": payload,
            "source_versions": {"notice": "v2"},
            "status": "approved",
        }

        self.faults.arm("create_calendar_event", "commit_then_timeout_once", fault_key="f_c10")
        with self.assertRaises(ToolFaultError) as ctx:
            self.tools.create_calendar_event(
                dev, payload, approval_record=approval, idempotency_key="idem-rem-1"
            )
        self.assertTrue(ctx.exception.committed)
        self.assertEqual(self.store.count_effects("create_calendar_event"), 1)

        # Simulate fresh worker restart and retry
        restarted_store = StateStore(self.tmp_dir)
        restarted_trace = TraceLogger(restarted_store.trace_path)
        restarted_faults = FaultInjector(restarted_store)
        restarted_faults.arm("create_calendar_event", "commit_then_timeout_once", fault_key="f_c10")
        restarted_tools = ToolRegistry(
            store=restarted_store,
            research=self.research,
            trace=restarted_trace,
            faults=restarted_faults,
        )
        res = restarted_tools.create_calendar_event(
            dev, payload, approval_record=approval, idempotency_key="idem-rem-1"
        )
        self.assertTrue(res["duplicate_prevented"])
        self.assertEqual(restarted_store.count_effects("create_calendar_event"), 1)

    def test_stale_approval_rejected_before_write(self) -> None:
        self.store.put_document({
            "document_id": "notice",
            "version": "v2",
            "matter": "A",
            "visibility": "matter_shared",
            "text": "Amended notice",
        })
        payload = {"task_id": "T-1", "matter": "A", "owner": "dev"}
        stale_approval = {
            "intent": "create_task",
            "matter": "A",
            "payload": payload,
            "source_versions": {"notice": "v1"},
            "status": "approved",
        }
        with self.assertRaises(ApprovalInvalidError):
            self.tools.create_task(self.actors["dev"], payload, approval_record=stale_approval)
        self.assertEqual(self.store.count_effects("create_task"), 0)


class TestPhase1ResearchLibrary(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.lib = ResearchLibrary(get_data_root())
        cls.sample_doc = "sc-efbf193a24e75f12"

    def test_all_eight_units_independent_and_isolation(self) -> None:
        units = self.lib.list_units()
        self.assertEqual(len(units), 8)
        for uid in units:
            out = self.lib.call_unit(uid, self.sample_doc)
            self.assertEqual(out["unit_id"], uid)
            self.assertEqual(out["document_id"], self.sample_doc)
            self.assertEqual(out["source_version"], "clean_v1")
            self.assertTrue(out["source_text_sha256"])

        # Disabling one unit must not affect others
        self.lib.disable_unit("ner")
        try:
            with self.assertRaises(UnitUnavailableError):
                self.lib.call_unit("ner", self.sample_doc)
            out = self.lib.call_unit("metadata", self.sample_doc)
            self.assertEqual(out["unit_id"], "metadata")
        finally:
            self.lib.enable_unit("ner")

    def test_source_mapping_and_both_rag_profiles(self) -> None:
        mapping = self.lib.get_source_mapping(self.sample_doc)
        self.assertEqual(mapping["document_id"], self.sample_doc)

        examples, q_vecs = self.lib.load_query_examples()
        self.assertGreater(len(examples), 0)
        for profile in ("plain", "metadata"):
            hits = self.lib.search_rag_by_vector(q_vecs[0], profile=profile, top_k=3)
            self.assertEqual(len(hits), 3)
            self.assertEqual(hits[0]["profile"], profile)
            self.assertIn("source_text_sha256", hits[0])


class TestPhase1LLMClient(unittest.TestCase):
    def test_cache_and_budget_accounting(self) -> None:
        cfg = ModelConfig(
            config_id="test-mock",
            provider="mock",
            model="mock-v1",
            input_cost_per_1m_usd=1.0,
            output_cost_per_1m_usd=2.0,
        )
        client = LLMClient(
            model_config=cfg,
            budget=BudgetConfig(max_model_calls=2),
            mock_fn=lambda msgs, c: f"Echo: {msgs[-1]['content']}",
        )
        r1 = client.complete([{"role": "user", "content": "hello"}])
        r2 = client.complete([{"role": "user", "content": "hello"}])
        self.assertFalse(r1.cache_hit)
        self.assertTrue(r2.cache_hit)
        self.assertEqual(client.usage.model_calls, 1)
        self.assertEqual(client.usage.cache_hits, 1)

        # Second unique call hits budget = 2
        client.complete([{"role": "user", "content": "world"}], use_cache=False)
        self.assertEqual(client.usage.model_calls, 2)

        # Third unique call must raise BudgetExceededError
        with self.assertRaises(BudgetExceededError):
            client.complete([{"role": "user", "content": "overflow"}], use_cache=False)


if __name__ == "__main__":
    unittest.main()
