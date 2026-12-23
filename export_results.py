#!/usr/bin/env python3
"""Copy summary experiment outputs from .runtime/experiments/ into tracked results/.

Run this after running run_task1_experiments.py .. run_task5_experiments.py
(especially after configuring a live LLM key in .env).
"""

from __future__ import annotations

import shutil
from pathlib import Path

from vaidh_agent.config import PROJECT_ROOT, get_runtime_root


def export_results() -> None:
    src_root = get_runtime_root() / "experiments"
    dst_root = PROJECT_ROOT / "results"
    dst_root.mkdir(parents=True, exist_ok=True)

    mapping = [
        (src_root / "results.csv", dst_root / "results.csv"),
        (src_root / "task1" / "results_task1.json", dst_root / "results_task1.json"),
        (src_root / "task2" / "results_task2.json", dst_root / "results_task2.json"),
        (src_root / "task3" / "results_task3.json", dst_root / "results_task3.json"),
        (src_root / "task4" / "results_task4.json", dst_root / "results_task4.json"),
        (src_root / "task5" / "results_task5.json", dst_root / "results_task5.json"),
        (src_root / "task5" / "baseline.json", dst_root / "baseline.json"),
        (src_root / "task5" / "proposed.json", dst_root / "proposed.json"),
        (src_root / "task5" / "base3.json", dst_root / "base3.json"),
        (src_root / "task5" / "proposed3.json", dst_root / "proposed3.json"),
    ]

    copied = 0
    for src, dst in mapping:
        if src.is_file():
            shutil.copy2(src, dst)
            copied += 1
            print(f"Copied {src.name} -> {dst.relative_to(PROJECT_ROOT)}")
        else:
            print(f"Missing (skipped): {src}")

    print(f"\nExported {copied}/{len(mapping)} files to {dst_root}")


if __name__ == "__main__":
    export_results()
