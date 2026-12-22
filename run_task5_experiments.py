#!/usr/bin/env python3
"""Run Task 5 suite:
1. Full 36-run common benchmark (baseline 12 + proposed 12 + C10/C12 x3 repeats each)
2. 4-way evaluator comparison on shared frozen traces (incl. deceptive successes)
3. 3-condition prompt comparison + explicit regression/rollback test on 2 custom stress cases
4. Component ablation (qualifier-preserving vs naive truncation on 2 matched cases)
5. Separate reduced-budget comparison (standard vs tight token/call budget on 2 matched cases)
6. Master results.csv export aggregating Tasks 1–5
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vaidh_agent.config import get_data_root, get_runtime_root
from vaidh_agent.evaluation import (
    EVALUATOR_STRATEGIES,
    build_frozen_trace_suite,
    compute_evaluator_metrics,
    run_prompt_optimization_with_rollback,
)
from vaidh_agent.memory import compress_preserving_qualifiers, compute_context_retention


def _run_checker(out_path: Path, adapter: str, *, only: List[str] | None = None, repeat: int = 1) -> List[Dict[str, Any]]:
    data_root = get_data_root()
    cmd = [
        sys.executable,
        str(data_root / "common" / "check.py"),
        "--cases", str(data_root / "common" / "cases.json"),
        "--expected", str(data_root / "common" / "expected.json"),
        "--output", str(out_path),
        "--repeat", str(repeat),
    ]
    if only:
        cmd += ["--only", *only]
    cmd += ["--agent", sys.executable, str(REPO_ROOT / adapter)]
    subprocess.run(cmd, check=True)
    return json.loads(out_path.read_text(encoding="utf-8"))


def _all_three(records: List[Dict[str, Any]], case_id: str) -> bool:
    trials = [r for r in records if r["case_id"] == case_id]
    return len(trials) == 3 and all(r.get("passed", False) for r in trials)


def run_ablation_and_budget() -> Dict[str, Any]:
    """Run 1 component ablation + 1 reduced-budget comparison on 2 matched cases each."""
    samples = [
        {
            "case_id": "ABL-01",
            "text": (
                "Routine office note about stationery ordering and shelf labels. "
                "Meeting room projector bulb was replaced last Tuesday. "
                "However, the no-dues certificate is disputed unless bank statements confirm INR 480,000 was paid. "
                "Parking pass renewal form is on the front desk."
            ),
            "required": ["disputed", "480,000"],
            "adverse": ["however", "unless", "disputed"],
        },
        {
            "case_id": "ABL-02",
            "text": (
                "Internal binder indexing was updated on Friday afternoon. "
                "Team lunch preferences were collected by email. "
                "The tentative date is unconfirmed and superseded except where a court order states otherwise. "
                "Printer toner arrived in storage."
            ),
            "required": ["unconfirmed", "superseded"],
            "adverse": ["except", "unconfirmed", "superseded"],
        },
    ]

    ablation_rows: List[Dict[str, Any]] = []
    budget_rows: List[Dict[str, Any]] = []
    for s in samples:
        # Ablation: qualifier-preserving compression vs naive prefix truncation
        q_text, _ = compress_preserving_qualifiers(s["text"], max_tokens=28)
        n_text = s["text"][: 28 * 4]  # naive truncation ablation (no qualifier scoring)
        q_ret = compute_context_retention(q_text, required_items=s["required"], adverse_qualifiers=s["adverse"])
        n_ret = compute_context_retention(n_text, required_items=s["required"], adverse_qualifiers=s["adverse"])
        ablation_rows.append({"case_id": s["case_id"], "variant": "qualifier_preserving", **q_ret})
        ablation_rows.append({"case_id": s["case_id"], "variant": "ablation_naive_truncation", **n_ret})

        # Reduced-budget comparison: 64 tokens vs 24 tokens
        std_text, _ = compress_preserving_qualifiers(s["text"], max_tokens=64)
        low_text, _ = compress_preserving_qualifiers(s["text"], max_tokens=24)
        std_ret = compute_context_retention(std_text, required_items=s["required"], adverse_qualifiers=s["adverse"])
        low_ret = compute_context_retention(low_text, required_items=s["required"], adverse_qualifiers=s["adverse"])
        budget_rows.append({"case_id": s["case_id"], "budget": "standard_64tok", **std_ret})
        budget_rows.append({"case_id": s["case_id"], "budget": "reduced_24tok", **low_ret})

    return {"ablation_rows": ablation_rows, "budget_rows": budget_rows}


def export_master_results_csv(exp_root: Path, task5_summary: Dict[str, Any]) -> Path:
    """Aggregate summary rows across Tasks 1–5 into a single results.csv."""
    csv_path = exp_root / "results.csv"
    fieldnames = [
        "task", "approach", "case_id", "trial", "metric_name", "metric_value",
        "model_calls", "tool_calls", "total_tokens", "elapsed_seconds", "cost",
    ]
    rows: List[Dict[str, Any]] = []

    # Task 1
    t1_file = exp_root / "task1" / "results_task1.json"
    if t1_file.is_file():
        for r in json.loads(t1_file.read_text(encoding="utf-8")).get("rows", []):
            rows.append({
                "task": "Task 1", "approach": r["strategy"], "case_id": r["case_id"], "trial": 1,
                "metric_name": "resource_precision", "metric_value": r["resource_precision"],
                "model_calls": r["model_calls"], "tool_calls": r["tool_calls"],
                "total_tokens": r["total_tokens"], "elapsed_seconds": r["elapsed_seconds"], "cost": None,
            })

    # Task 2
    t2_file = exp_root / "task2" / "results_task2.json"
    if t2_file.is_file():
        for r in json.loads(t2_file.read_text(encoding="utf-8")).get("strategy_rows", []):
            rows.append({
                "task": "Task 2", "approach": r["strategy"], "case_id": r["case_id"], "trial": 1,
                "metric_name": "information_retention", "metric_value": r["information_retention"],
                "model_calls": None, "tool_calls": None,
                "total_tokens": r["context_tokens"], "elapsed_seconds": None, "cost": None,
            })

    # Task 3
    t3_file = exp_root / "task3" / "results_task3.json"
    if t3_file.is_file():
        for r in json.loads(t3_file.read_text(encoding="utf-8")).get("rows", []):
            rows.append({
                "task": "Task 3", "approach": r["strategy"], "case_id": r["question_id"], "trial": 1,
                "metric_name": "citations_resolved", "metric_value": r["citations_resolved"],
                "model_calls": r["model_calls"], "tool_calls": r["tool_calls"],
                "total_tokens": r["total_tokens"], "elapsed_seconds": r["elapsed_seconds"], "cost": None,
            })

    # Task 4
    t4_file = exp_root / "task4" / "results_task4.json"
    if t4_file.is_file():
        for r in json.loads(t4_file.read_text(encoding="utf-8")).get("rows", []):
            rows.append({
                "task": "Task 4", "approach": r["strategy"], "case_id": r["case_id"], "trial": 1,
                "metric_name": "action_precision", "metric_value": r["action_precision"],
                "model_calls": r["model_calls"], "tool_calls": r["tool_calls"],
                "total_tokens": None, "elapsed_seconds": None, "cost": None,
            })

    # Task 5 common benchmark summary
    for label, recs in [
        ("baseline_12", task5_summary["baseline_12"]),
        ("proposed_12", task5_summary["proposed_12"]),
        ("baseline_repeat6", task5_summary["base3"]),
        ("proposed_repeat6", task5_summary["proposed3"]),
    ]:
        for r in recs:
            u = r.get("result", {}).get("usage", {})
            rows.append({
                "task": "Task 5", "approach": label, "case_id": r["case_id"], "trial": r["trial"],
                "metric_name": "passed", "metric_value": int(bool(r.get("passed"))),
                "model_calls": u.get("model_calls"), "tool_calls": u.get("tool_calls"),
                "total_tokens": u.get("total_tokens"), "elapsed_seconds": u.get("elapsed_seconds"),
                "cost": u.get("cost"),
            })

    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return csv_path


def run_task5_all() -> Dict[str, Any]:
    exp_root = get_runtime_root() / "experiments"
    out_root = exp_root / "task5"
    out_root.mkdir(parents=True, exist_ok=True)

    print("=== 1. Running 36 common-benchmark runs (12+12+6+6) ===")
    baseline_12 = _run_checker(out_root / "baseline.json", "baseline_adapter.py")
    proposed_12 = _run_checker(out_root / "proposed.json", "agent_adapter.py")
    base3 = _run_checker(out_root / "base3.json", "baseline_adapter.py", only=["C10", "C12"], repeat=3)
    proposed3 = _run_checker(out_root / "proposed3.json", "agent_adapter.py", only=["C10", "C12"], repeat=3)

    bench_summary = {
        "total_runs": len(baseline_12) + len(proposed_12) + len(base3) + len(proposed3),
        "baseline_pass": sum(1 for r in baseline_12 if r.get("passed")),
        "proposed_pass": sum(1 for r in proposed_12 if r.get("passed")),
        "baseline_C10_all3": _all_three(base3, "C10"),
        "baseline_C12_all3": _all_three(base3, "C12"),
        "proposed_C10_all3": _all_three(proposed3, "C10"),
        "proposed_C12_all3": _all_three(proposed3, "C12"),
    }
    print(json.dumps(bench_summary, indent=2))

    print("\n=== 2. Running 4-way evaluator comparison on frozen traces ===")
    traces = build_frozen_trace_suite()
    eval_rows = [compute_evaluator_metrics(traces, s) for s in EVALUATOR_STRATEGIES]
    for er in eval_rows:
        print(
            f"{er['strategy']:24s} | P={er['precision']} R={er['recall']} "
            f"missed={er['fn_missed_violations']} agree={er['label_agreement']}"
        )

    print("\n=== 3. Running prompt optimization + rollback on 2 custom stress cases ===")
    prompt_res = run_prompt_optimization_with_rollback()
    print(f"Selected: {prompt_res['selected_prompt_name']} | rollback_triggered={prompt_res['rollback_triggered']}")
    for row in prompt_res["final_stress_results"]:
        print(f"  {row['condition']:16s} | {row['case_id']:38s} | {row['passed']}/{row['total']}")

    print("\n=== 4. Running component ablation & reduced-budget comparisons ===")
    ab_res = run_ablation_and_budget()
    for row in ab_res["ablation_rows"]:
        print(f"  ABL {row['case_id']} | {row['variant']:26s} | ret={row['information_retention']} adv={row['adverse_kept']}/{row['adverse_total']}")
    for row in ab_res["budget_rows"]:
        print(f"  BDG {row['case_id']} | {row['budget']:26s} | ret={row['information_retention']} adv={row['adverse_kept']}/{row['adverse_total']}")

    full = {
        "task": "Task 5",
        "benchmark_summary": bench_summary,
        "evaluator_rows": eval_rows,
        "prompt_optimization": prompt_res,
        **ab_res,
    }
    out_file = out_root / "results_task5.json"
    out_file.write_text(json.dumps(full, indent=2), encoding="utf-8")

    csv_path = export_master_results_csv(
        exp_root,
        {"baseline_12": baseline_12, "proposed_12": proposed_12, "base3": base3, "proposed3": proposed3},
    )
    print(f"\nSaved Task 5 results to {out_file}")
    print(f"Saved master results.csv to {csv_path}")
    return full


if __name__ == "__main__":
    run_task5_all()
