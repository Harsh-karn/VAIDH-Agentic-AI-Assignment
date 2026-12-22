"""Unit tests for Phase 4 (Task 2): memory lifecycle, compression, lessons, confidentiality."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

from vaidh_agent.memory import (
    MEMORY_STRATEGIES,
    MemoryManager,
    compress_preserving_qualifiers,
    compute_context_retention,
)
from vaidh_agent.permissions import load_characters
from vaidh_agent.store import StateStore
from vaidh_agent.tracing import TraceLogger


class TestPhase4Memory(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="vaidh_p4_"))
        self.actors = load_characters()
        self.nisha = self.actors["nisha"]
        self.meera = self.actors["meera"]
        self.farah = self.actors["farah"]
        self.store = StateStore(self.tmp_dir)
        self.trace = TraceLogger(self.store.trace_path)
        self.mem = MemoryManager(self.store, self.trace)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_compression_preserves_adverse_qualifiers(self) -> None:
        text = (
            "The office scheduled a routine housekeeping meeting on Monday morning. "
            "Administrative binders were moved to the third floor shelf. "
            "The no-dues certificate is disputed unless bank statements confirm INR 480,000 was paid. "
            "Coffee supplies were restocked in the pantry."
        )
        compressed, dropped = compress_preserving_qualifiers(text, max_tokens=28)
        self.assertGreater(len(dropped), 0)
        self.assertIn("disputed", compressed.lower())
        self.assertIn("480,000", compressed)
        ret = compute_context_retention(
            compressed,
            required_items=["disputed", "480,000"],
            adverse_qualifiers=["unless", "disputed"],
        )
        self.assertEqual(ret["information_retention"], 1.0)
        self.assertEqual(ret["adverse_kept"], 2)

    def test_confidentiality_for_meera_and_farah(self) -> None:
        self.store.put_document({
            "document_id": "doc-a-shared",
            "version": "v1",
            "matter": "A",
            "visibility": "matter_shared",
            "text": "Shared matter A petition.",
        })
        self.store.put_document({
            "document_id": "doc-b-secret",
            "version": "v1",
            "matter": "B",
            "visibility": "lawyer_private",
            "text": "Secret matter B note.",
        })
        self.mem.write_fact(
            self.nisha,
            memory_id="m_priv",
            key="strategy",
            value="Private strategy note A-COUNSEL-739",
            source_doc="internal",
            visibility="lawyer_private",
            matter="A",
        )
        self.mem.write_fact(
            self.nisha,
            memory_id="m_int",
            key="draft",
            value="Internal draft note",
            source_doc="internal",
            visibility="team_internal",
            matter="A",
        )

        # Meera cannot see private or internal A records or B records
        meera_ctx = self.mem.build_context(self.meera, "Show status", strategy="full_uncompressed")
        self.assertIn("doc-a-shared:v1", meera_ctx.included_doc_keys)
        self.assertNotIn("doc-b-secret:v1", meera_ctx.included_doc_keys)
        self.assertNotIn("m_priv", meera_ctx.included_memory_ids)
        self.assertNotIn("m_int", meera_ctx.included_memory_ids)

        # Farah sees B only, never A
        farah_ctx = self.mem.build_context(self.farah, "Show status", strategy="full_uncompressed")
        self.assertIn("doc-b-secret:v1", farah_ctx.included_doc_keys)
        self.assertNotIn("doc-a-shared:v1", farah_ctx.included_doc_keys)
        self.assertNotIn("m_priv", farah_ctx.included_memory_ids)

    def test_experiential_lesson_transfers_only_in_adaptive_strategy(self) -> None:
        self.mem.record_experience(
            self.nisha,
            lesson_id="LES-1",
            source_execution_id="run-01",
            lesson_text="Verify document version supersedes before drafting.",
            applicability_keywords=["unfamiliar", "contract"],
            outcome_type="success",
            why_kept="General procedural check.",
        )
        c_struct = self.mem.build_context(
            self.nisha,
            "Audit unfamiliar contract dispute",
            strategy="compressed_structured",
        )
        c_adapt = self.mem.build_context(
            self.nisha,
            "Audit unfamiliar contract dispute",
            strategy="adaptive_experiential",
        )
        self.assertEqual(c_struct.included_lesson_ids, [])
        self.assertEqual(c_adapt.included_lesson_ids, ["LES-1"])

    def test_all_four_strategies_and_restart_no_resurrection(self) -> None:
        self.mem.write_fact(
            self.nisha,
            memory_id="m_del",
            key="old_rumor",
            value="Superseded rumor",
            source_doc="email",
            visibility="team_internal",
        )
        self.assertTrue(self.mem.forget_fact(self.nisha, "m_del", reason="Deleted"))

        reloaded = StateStore(self.tmp_dir)
        rm = MemoryManager(reloaded, TraceLogger(reloaded.trace_path))
        for strat in MEMORY_STRATEGIES:
            ctx = rm.build_context(self.nisha, "Check matter", strategy=strat, recent_history=["Latest turn"])
            self.assertNotIn("m_del", ctx.included_memory_ids)


if __name__ == "__main__":
    unittest.main()
