from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = ROOT / "reports"

TOY_JSON = REPORTS_DIR / "2026-03-13_lp_toy_benchmark.json"
SCALING_JSON = REPORTS_DIR / "2026-03-13_lp_scaling_study.json"
SEED_JSON = REPORTS_DIR / "2026-03-13_lp_cross_seed_stability.json"
VAR_JSON = REPORTS_DIR / "2026-03-13_lp_scale_variance.json"

OUT_MD = REPORTS_DIR / "2026-03-14_0600_lp_research_report.md"
OUT_SUMMARY_JSON = REPORTS_DIR / "2026-03-14_0600_lp_research_report.summary.json"


def _load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _fmt(x: float, digits: int = 4) -> str:
    return f"{x:.{digits}f}"


def build_report_and_summary() -> tuple[Path, Path, dict]:
    toy = _load_json(TOY_JSON)
    scaling = _load_json(SCALING_JSON)
    seed = _load_json(SEED_JSON)
    var = _load_json(VAR_JSON)

    toy_s = toy["summary"]
    seed_s = seed["summary"]
    large_scale = next(s for s in scaling["scale_summaries"] if s["scale"]["label"] == "large_toy")
    large_var = next(s for s in var["per_scale_variance"] if s["scale"]["label"] == "large_toy")

    artifact_paths = [
        str(TOY_JSON),
        str(SCALING_JSON),
        str(SEED_JSON),
        str(VAR_JSON),
        str(REPORTS_DIR / "2026-03-13_lp_toy_benchmark.md"),
        str(REPORTS_DIR / "2026-03-13_lp_scaling_study.md"),
        str(REPORTS_DIR / "2026-03-13_lp_cross_seed_stability.md"),
        str(REPORTS_DIR / "2026-03-13_lp_scale_variance.md"),
    ]

    md = f"""# LP Research Pre-6am Report Draft (2026-03-14 06:00)

Generated at: {datetime.now().isoformat(timespec='seconds')}

## Objective
Assess whether a Percepta-style \"LLM-as-computer\" execution architecture can accelerate LP-style workflows (or complement classical pipelines) under controlled toy experiments, while explicitly tracking where evidence is still **待验证**.

## Methods
- Consolidated four generated artifacts:
  - `{TOY_JSON}`
  - `{SCALING_JSON}`
  - `{SEED_JSON}`
  - `{VAR_JSON}`
- Benchmark family:
  - Toy integer-LP instances with matched brute-force and vm_scaffold solvers.
  - Scale sweep: `small -> small_plus -> medium -> medium_plus -> large_toy`.
  - Cross-seed stability: 10 seeds for global stability and 5 seeds for per-scale variance diagnostics.
- Guardrails:
  - Large tier enforces `max_eval_count=1500` and `max_runtime_s=0.2` to avoid runaway search.

## Latest Quantitative Results
- Toy benchmark (`n=6`, seed `20260313`):
  - objective agreement: `{toy_s['all_objectives_agree']}`
  - runtime speedup mean/median: `{_fmt(toy_s['runtime_speedup_mean'])}` / `{_fmt(toy_s['runtime_speedup_median'])}`
  - vm-to-bruteforce step ratio mean: `{_fmt(toy_s['vm_to_bruteforce_step_ratio_mean'])}`
- Scaling sweep (`n=20` across 5 scales):
  - objective agreement across all instances: `{scaling['summary']['all_objectives_agree']}`
  - monotonic brute eval mean: `{scaling['sanity']['monotonic_brute_eval_count_mean']}`
  - monotonic brute step mean: `{scaling['sanity']['monotonic_brute_step_count_mean']}`
  - speedup by scale: `small 1.521`, `small_plus 1.283`, `medium 1.189`, `medium_plus 1.170`, `large_toy 1.177`
- Cross-seed stability (`n_seeds=10`):
  - agreement rate mean±std: `{_fmt(seed_s['agreement_rate']['mean'])} ± {_fmt(seed_s['agreement_rate']['std'])}`
  - runtime speedup mean±std: `{_fmt(seed_s['runtime_speedup_mean']['mean'])} ± {_fmt(seed_s['runtime_speedup_mean']['std'])}`
  - monotonicity frequency (eval/steps): `{_fmt(seed_s['monotonicity_frequency']['monotonic_brute_eval_count_mean'],3)}` / `{_fmt(seed_s['monotonicity_frequency']['monotonic_brute_step_count_mean'],3)}`
- Per-scale variance (5-seed diagnostic):
  - large_toy runtime speedup mean±std: `{_fmt(large_var['runtime_speedup_mean']['mean'])} ± {_fmt(large_var['runtime_speedup_mean']['std'])}`
  - large_toy brute cap-hit mean: `{_fmt(large_var['brute_cap_hit_rate']['mean'],3)}`
  - large_vs_prev_runtime_std_ratio: `{_fmt(var['large_tier_comparison']['large_vs_prev_runtime_std_ratio'],3)}`

## Cap-hit Analysis
- Cap hits are concentrated in `large_toy`:
  - scaling sweep (seed 20260313): brute/vm cap-hit rate = `{_fmt(large_scale['brute_cap_hit_rate'],2)}` / `{_fmt(large_scale['vm_cap_hit_rate'],2)}`
  - per-scale 5-seed mean cap-hit (brute/vm): `{_fmt(large_var['brute_cap_hit_rate']['mean'],2)}` / `{_fmt(large_var['vm_cap_hit_rate']['mean'],2)}`
  - terminated_early mean (5 seeds): `{_fmt(large_var['terminated_early_rate']['mean'],2)}`
- Interpretation:
  - Guardrails successfully prevent unbounded compute growth.
  - When guardrails trigger, objective values are from partial search and may be non-optimal (**待验证** for global optimality).

## What Is Stable vs Uncertain (待验证)
### Stable signals
- Perfect objective agreement in collected toy runs (toy, scale sweep, cross-seed tables).
- Modest but persistent vm runtime advantage in toy setting (~1.10x to ~1.52x by section/scale).
- Monotonic growth in brute eval/step means across scale tiers appears robust in sampled seeds.

### Uncertain / 待验证
- External validity: evidence is toy integer-LP only; no industrial LP/MIP baseline yet.
- Hardware calibration: step_count is an explicit accounting proxy, not hardware-calibrated cost.
- Cap-hit regimes: in `large_toy`, frequent early termination means optimality guarantees do not hold.
- Runtime jitter: local Python timing remains host-load sensitive.

## Next 24h Plan
1. Add one classical solver baseline (e.g., OR-Tools/Gurobi where available) on matched toy instances for calibration.
2. Run expanded large-tier seeds (>=20) with at least two guardrail settings to map cap-hit/quality frontier.
3. Separate \"optimality-guaranteed\" and \"terminated-early\" cohorts in summary tables to avoid mixed interpretation.
4. Add lightweight CI check that report artifact links exist before publishing morning updates.

## Referenced Artifacts
"""

    for p in artifact_paths:
        md += f"- `{p}`\n"

    summary = {
        "report": {
            "path": str(OUT_MD),
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "objective_scope": "Percepta-style LP toy acceleration evidence consolidation",
        },
        "headline_metrics": {
            "toy_runtime_speedup_mean": toy_s["runtime_speedup_mean"],
            "scaling_all_objectives_agree": scaling["summary"]["all_objectives_agree"],
            "cross_seed_runtime_speedup_mean": seed_s["runtime_speedup_mean"]["mean"],
            "cross_seed_runtime_speedup_std": seed_s["runtime_speedup_mean"]["std"],
            "large_toy_cap_hit_rate_mean": large_var["brute_cap_hit_rate"]["mean"],
            "large_toy_terminated_early_rate_mean": large_var["terminated_early_rate"]["mean"],
        },
        "stable_findings": [
            "Toy-level objective agreement is perfect in sampled runs.",
            "VM scaffold runtime is consistently faster in toy workloads.",
            "Monotonic scale trend for brute eval/steps holds across sampled seeds.",
        ],
        "uncertainties": [
            "Toy-only evidence; no industrial baseline yet (待验证).",
            "Cap-hit region can return non-optimal partial-search objective (待验证).",
            "Runtime measurements are host-jitter sensitive (待验证).",
        ],
        "artifact_paths": artifact_paths,
    }

    OUT_MD.write_text(md, encoding="utf-8")
    OUT_SUMMARY_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return OUT_MD, OUT_SUMMARY_JSON, summary


if __name__ == "__main__":
    md_path, summary_path, summary = build_report_and_summary()
    print("LP pre-6am report draft generated")
    print(f"md={md_path}")
    print(f"summary_json={summary_path}")
    print(f"large_toy_cap_hit_rate_mean={summary['headline_metrics']['large_toy_cap_hit_rate_mean']:.3f}")
