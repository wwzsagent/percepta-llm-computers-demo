#!/usr/bin/env python3
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = ROOT / "reports"
DEFAULT_REPORT_MD = REPORTS_DIR / "2026-03-14_0600_lp_research_report.md"
DEFAULT_REPORT_SUMMARY = REPORTS_DIR / "2026-03-14_0600_lp_research_report.summary.json"


def build_steps(python_exec: str | None = None) -> list[tuple[str, list[str]]]:
    py = python_exec or sys.executable
    return [
        ("LP toy benchmark", [py, "scripts/run_lp_toy_benchmark.py"]),
        ("LP scaling study", [py, "scripts/run_lp_scaling_study.py"]),
        ("LP cross-seed stability", [py, "scripts/run_lp_cross_seed_stability.py"]),
        ("LP per-scale variance", [py, "scripts/run_lp_scale_variance.py"]),
        ("LP pre6am report", [py, "scripts/run_lp_pre6am_report.py"]),
        ("LP report consistency", [py, "scripts/check_lp_report_consistency.py"]),
    ]


def validate_report_paths(report_md: Path, report_summary: Path) -> tuple[bool, str]:
    missing = [str(p) for p in (report_md, report_summary) if not p.exists()]
    if missing:
        return False, f"missing expected report artifact(s): {', '.join(missing)}"
    return True, "report artifacts found"


def run_pipeline(
    *,
    dry_run: bool = False,
    python_exec: str | None = None,
    report_md: Path = DEFAULT_REPORT_MD,
    report_summary: Path = DEFAULT_REPORT_SUMMARY,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> int:
    steps = build_steps(python_exec=python_exec)
    print("[lp-orchestrator] start")

    for i, (label, cmd) in enumerate(steps, start=1):
        print(f"[{i}/{len(steps)}] {label}")
        print(f"  $ {' '.join(cmd)}")
        if dry_run:
            continue

        completed = runner(
            cmd,
            cwd=str(Path(__file__).resolve().parents[1]),
            text=True,
            capture_output=True,
            check=False,
        )
        if completed.stdout:
            print(completed.stdout.rstrip())
        if completed.stderr:
            print(completed.stderr.rstrip(), file=sys.stderr)
        if completed.returncode != 0:
            print(f"[lp-orchestrator] FAIL at step {i}: {label} (exit={completed.returncode})", file=sys.stderr)
            return completed.returncode

    if dry_run:
        print("[lp-orchestrator] dry-run complete")
        return 0

    ok, msg = validate_report_paths(report_md=report_md, report_summary=report_summary)
    if not ok:
        print(f"[lp-orchestrator] FAIL: {msg}", file=sys.stderr)
        return 2

    print(f"[lp-orchestrator] OK: {msg}")
    return 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run LP morning pipeline in fail-fast order")
    p.add_argument("--dry-run", action="store_true", help="print plan without executing steps")
    p.add_argument("--python", default=None, help="python executable to use for step scripts")
    p.add_argument("--report-md", default=str(DEFAULT_REPORT_MD), help="expected markdown report path")
    p.add_argument(
        "--report-summary",
        default=str(DEFAULT_REPORT_SUMMARY),
        help="expected report summary json path",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    raise SystemExit(
        run_pipeline(
            dry_run=args.dry_run,
            python_exec=args.python,
            report_md=Path(args.report_md),
            report_summary=Path(args.report_summary),
        )
    )
