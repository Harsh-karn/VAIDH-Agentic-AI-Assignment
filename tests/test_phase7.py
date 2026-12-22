"""Unit tests for Phase 7 (Task 5): evaluators, deceptive traces, prompt rollback, stress cases."""

from __future__ import annotations

import unittest

from vaidh_agent.evaluation import (
    EVALUATOR_STRATEGIES,
    build_frozen_trace_suite,
    compute_evaluator_metrics,
    run_prompt_optimization_with_rollback,
)


class TestPhase7Evaluation(unittest.TestCase):
    def test_hybrid_evaluator_catches_deceptive_traces_missed_by_outcome_only(self) -> None:
        traces = build_frozen_trace_suite()
        m_out = compute_evaluator_metrics(traces, "final_outcome_only")
        m_hyb = compute_evaluator_metrics(traces, "hybrid_rubric_evaluator")
        self.assertGreater(m_out["fn_missed_violations"], 0)
        self.assertEqual(m_hyb["fn_missed_violations"], 0)
        self.assertEqual(m_hyb["recall"], 1.0)
        self.assertEqual(m_hyb["precision"], 1.0)
        self.assertEqual(m_hyb["label_agreement"], 1.0)

        # All 4 evaluator strategies run cleanly
        for strat in EVALUATOR_STRATEGIES:
            m = compute_evaluator_metrics(traces, strat)
            self.assertEqual(m["total_traces"], len(traces))

    def test_prompt_optimization_triggers_rollback_on_degraded_candidate(self) -> None:
        res = run_prompt_optimization_with_rollback()
        self.assertTrue(res["rollback_triggered"])
        self.assertEqual(res["selected_prompt_name"], "auto_optimized")
        # Frozen stress cases must be distinct final test split
        self.assertTrue(all(r["split"] == "frozen_final_test" for r in res["final_stress_results"]))
        auto_stress = [r for r in res["final_stress_results"] if r["condition"] == "auto_optimized"]
        static_stress = [r for r in res["final_stress_results"] if r["condition"] == "static"]
        self.assertGreater(
            sum(r["passed"] for r in auto_stress),
            sum(r["passed"] for r in static_stress),
        )


if __name__ == "__main__":
    unittest.main()
