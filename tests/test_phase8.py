"""Smoke tests for Phase 8 integrated UI API handlers."""

from __future__ import annotations

import unittest

import app as vaidh_app


class TestPhase8UIHandlers(unittest.TestCase):
    def test_status_respects_actor_permissions(self) -> None:
        vaidh_app.handle_api_reset()
        nisha = vaidh_app.handle_api_status("nisha")
        meera = vaidh_app.handle_api_status("meera")
        farah = vaidh_app.handle_api_status("farah")

        # Nisha sees private Matter A memory; Meera & Farah must not
        self.assertIn("MEM-PRIVATE-01", nisha["state"]["memory_records"])
        self.assertNotIn("MEM-PRIVATE-01", meera["state"]["memory_records"])
        self.assertNotIn("MEM-PRIVATE-01", farah["state"]["memory_records"])

        # Farah sees Matter B docs only
        self.assertTrue(any(k.startswith("matter-b-") for k in farah["state"]["documents"]))
        self.assertFalse(any(k.startswith("matter-a-") for k in farah["state"]["documents"]))

    def test_all_task_api_handlers_return_valid_dicts(self) -> None:
        vaidh_app.handle_api_reset()
        t1 = vaidh_app.handle_api_task1({"actor_id": "arjun", "strategy": "adaptive"})
        t2 = vaidh_app.handle_api_task2({"actor_id": "nisha", "strategy": "adaptive_experiential"})
        t3 = vaidh_app.handle_api_task3({"question_id": "R01", "strategy": "adversarial_challenge"})
        t4 = vaidh_app.handle_api_task4({"actor_id": "nisha", "window_id": "E05", "strategy": "adaptive"})
        t5 = vaidh_app.handle_api_task5()

        self.assertEqual(t1["strategy"], "adaptive")
        self.assertIn("context_meta", t2)
        self.assertEqual(t3["question_id"], "R01")
        self.assertIn("proposals_created", t4)
        self.assertEqual(len(t5["evaluators"]), 4)


if __name__ == "__main__":
    unittest.main()
