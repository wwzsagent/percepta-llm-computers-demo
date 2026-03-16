from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path
from typing import Any

from lp_toy_benchmark import default_scaling_configs, run_lp_scaling_study


def _mean(xs: list[float]) -> float:
    return statistics.mean(xs) if xs else 0.0


def _std(xs: list[float]) -> float:
    return statistics.pstdev(xs) if len(xs) > 1 else 0.0


def _median(xs: list[float]) -> float:
    return statistics.median(xs) if xs else 0.0


def _iqr(xs: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    ys = sorted(xs)
    mid = len(ys) // 2
    lower = ys[:mid]
    upper = ys[mid:] if len(ys) % 2 == 0 else ys[mid + 1 :]
    return _median(upper) - _median(lower)


def _mad(xs: list[float]) -> float:
    if not xs:
        return 0.0
    m = _median(xs)
    return _median([abs(x - m) for x in xs])


def _dispersion(xs: list[float]) -> dict[str, float]:
    return {
        "mean": _mean(xs),
        "std": _std(xs),
        "iqr": _iqr(xs),
        "mad": _mad(xs),
        "min": min(xs) if xs else 0.0,
        "max": max(xs) if xs else 0.0,
    }


def run_scale_variance_study(seeds: list[int], n_instances_per_scale: int = 4) -> dict[str, Any]:
    scales = default_scaling_configs()

    per_seed_runs = [
        run_lp_scaling_study(seed=seed, n_instances_per_scale=n_instances_per_scale, scales=scales) for seed in seeds
    ]

    per_scale_variance: list[dict[str, Any]] = []
    for i, sc in enumerate(scales):
        rows = [run["scale_summaries"][i] for run in per_seed_runs]
        per_scale_variance.append(
            {
                "scale": {
                    "label": sc.label,
                    "n_vars": sc.n_vars,
                    "n_cons": sc.n_cons,
                    "ub_low": sc.ub_low,
                    "ub_high": sc.ub_high,
                    "max_eval_count": sc.max_eval_count,
                    "max_runtime_s": sc.max_runtime_s,
                },
                "n_seeds": len(seeds),
                "agreement_rate": _dispersion([float(r["objective_agreement_rate"]) for r in rows]),
                "brute_eval_count_mean": _dispersion([float(r["brute_eval_count_mean"]) for r in rows]),
                "brute_step_count_mean": _dispersion([float(r["brute_step_count_mean"]) for r in rows]),
                "brute_runtime_s_mean": _dispersion([float(r["brute_runtime_s_mean"]) for r in rows]),
                "vm_runtime_s_mean": _dispersion([float(r["vm_runtime_s_mean"]) for r in rows]),
                "runtime_speedup_mean": _dispersion([float(r["runtime_speedup_mean"]) for r in rows]),
                "brute_cap_hit_rate": _dispersion([float(r.get("brute_cap_hit_rate", 0.0)) for r in rows]),
                "vm_cap_hit_rate": _dispersion([float(r.get("vm_cap_hit_rate", 0.0)) for r in rows]),
                "terminated_early_rate": _dispersion([float(r.get("terminated_early_rate", 0.0)) for r in rows]),
            }
        )

    prev_tiers = [x for x in per_scale_variance if x["scale"]["label"] != "large_toy"]
    large = next((x for x in per_scale_variance if x["scale"]["label"] == "large_toy"), None)

    comparison = {}
    if large and prev_tiers:
        comparison = {
            "large_vs_prev_runtime_std_ratio": large["brute_runtime_s_mean"]["std"]
            / max(_mean([x["brute_runtime_s_mean"]["std"] for x in prev_tiers]), 1e-12),
            "large_vs_prev_speedup_std_ratio": large["runtime_speedup_mean"]["std"]
            / max(_mean([x["runtime_speedup_mean"]["std"] for x in prev_tiers]), 1e-12),
            "large_cap_hit_rate_mean": large["brute_cap_hit_rate"]["mean"],
            "large_terminated_early_rate_mean": large["terminated_early_rate"]["mean"],
        }

    return {
        "benchmark": "lp_scale_variance",
        "date": "2026-03-13",
        "seeds": seeds,
        "n_seeds": len(seeds),
        "n_instances_per_scale": n_instances_per_scale,
        "per_scale_variance": per_scale_variance,
        "large_tier_comparison": comparison,
        "assumptions": [
            "待验证: robust dispersion (IQR/MAD) is computed on small sample size and is indicative only.",
            "待验证: runtime variance is host-dependent; interpret as local stability signal.",
        ],
    }


def deterministic_replay_signature(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "seeds": payload["seeds"],
        "n_instances_per_scale": payload["n_instances_per_scale"],
        "per_scale_core": [
            {
                "label": r["scale"]["label"],
                "agreement_rate_mean": r["agreement_rate"]["mean"],
                "brute_eval_count_mean": r["brute_eval_count_mean"]["mean"],
                "brute_step_count_mean": r["brute_step_count_mean"]["mean"],
                "brute_cap_hit_rate_mean": r["brute_cap_hit_rate"]["mean"],
                "terminated_early_rate_mean": r["terminated_early_rate"]["mean"],
            }
            for r in payload["per_scale_variance"]
        ],
    }


def validate_scale_variance_schema(payload: dict[str, Any]) -> bool:
    if not isinstance(payload, dict):
        return False
    for k in ["benchmark", "date", "seeds", "n_seeds", "n_instances_per_scale", "per_scale_variance"]:
        if k not in payload:
            return False
    if payload["benchmark"] != "lp_scale_variance":
        return False
    if not isinstance(payload["per_scale_variance"], list) or not payload["per_scale_variance"]:
        return False
    for s in payload["per_scale_variance"]:
        for k in ["scale", "agreement_rate", "brute_eval_count_mean", "runtime_speedup_mean", "brute_cap_hit_rate"]:
            if k not in s:
                return False
    return True


def write_scale_variance_csv(payload: dict[str, Any], csv_path: str | Path) -> None:
    cp = Path(csv_path)
    cp.parent.mkdir(parents=True, exist_ok=True)
    with cp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "scale_label",
                "n_vars",
                "n_cons",
                "n_seeds",
                "agreement_rate_mean",
                "agreement_rate_std",
                "brute_eval_count_mean",
                "brute_eval_count_std",
                "brute_step_count_mean",
                "brute_step_count_std",
                "brute_runtime_s_mean",
                "brute_runtime_s_std",
                "brute_runtime_s_iqr",
                "brute_runtime_s_mad",
                "runtime_speedup_mean",
                "runtime_speedup_std",
                "runtime_speedup_iqr",
                "runtime_speedup_mad",
                "brute_cap_hit_rate_mean",
                "vm_cap_hit_rate_mean",
                "terminated_early_rate_mean",
            ],
        )
        writer.writeheader()
        for r in payload["per_scale_variance"]:
            sc = r["scale"]
            writer.writerow(
                {
                    "scale_label": sc["label"],
                    "n_vars": sc["n_vars"],
                    "n_cons": sc["n_cons"],
                    "n_seeds": r["n_seeds"],
                    "agreement_rate_mean": r["agreement_rate"]["mean"],
                    "agreement_rate_std": r["agreement_rate"]["std"],
                    "brute_eval_count_mean": r["brute_eval_count_mean"]["mean"],
                    "brute_eval_count_std": r["brute_eval_count_mean"]["std"],
                    "brute_step_count_mean": r["brute_step_count_mean"]["mean"],
                    "brute_step_count_std": r["brute_step_count_mean"]["std"],
                    "brute_runtime_s_mean": r["brute_runtime_s_mean"]["mean"],
                    "brute_runtime_s_std": r["brute_runtime_s_mean"]["std"],
                    "brute_runtime_s_iqr": r["brute_runtime_s_mean"]["iqr"],
                    "brute_runtime_s_mad": r["brute_runtime_s_mean"]["mad"],
                    "runtime_speedup_mean": r["runtime_speedup_mean"]["mean"],
                    "runtime_speedup_std": r["runtime_speedup_mean"]["std"],
                    "runtime_speedup_iqr": r["runtime_speedup_mean"]["iqr"],
                    "runtime_speedup_mad": r["runtime_speedup_mean"]["mad"],
                    "brute_cap_hit_rate_mean": r["brute_cap_hit_rate"]["mean"],
                    "vm_cap_hit_rate_mean": r["vm_cap_hit_rate"]["mean"],
                    "terminated_early_rate_mean": r["terminated_early_rate"]["mean"],
                }
            )


def render_scale_variance_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# LP Per-Scale Cross-Seed Variance (2026-03-13)",
        "",
        "Per-scale dispersion across seeds with robust stats (IQR/MAD) and cap-hit visibility.",
        "",
        "## Run setup",
        f"- n_seeds: `{payload['n_seeds']}`",
        f"- seeds: `{payload['seeds']}`",
        f"- n_instances_per_scale: `{payload['n_instances_per_scale']}`",
        "",
        "## Per-scale summary",
        "",
        "| scale | n_vars | brute_eval mean±std | brute_runtime mean±std | runtime IQR/MAD | speedup mean±std | speedup IQR/MAD | brute cap-hit mean |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for r in payload["per_scale_variance"]:
        sc = r["scale"]
        lines.append(
            "| {label} | {n_vars} | {evm:.1f}±{evs:.1f} | {rtm:.6f}±{rts:.6f} | {rti:.6f}/{rtmad:.6f} | {spm:.3f}±{sps:.3f} | {spi:.3f}/{spmad:.3f} | {cap:.2f} |".format(
                label=sc["label"],
                n_vars=sc["n_vars"],
                evm=r["brute_eval_count_mean"]["mean"],
                evs=r["brute_eval_count_mean"]["std"],
                rtm=r["brute_runtime_s_mean"]["mean"],
                rts=r["brute_runtime_s_mean"]["std"],
                rti=r["brute_runtime_s_mean"]["iqr"],
                rtmad=r["brute_runtime_s_mean"]["mad"],
                spm=r["runtime_speedup_mean"]["mean"],
                sps=r["runtime_speedup_mean"]["std"],
                spi=r["runtime_speedup_mean"]["iqr"],
                spmad=r["runtime_speedup_mean"]["mad"],
                cap=r["brute_cap_hit_rate"]["mean"],
            )
        )

    c = payload.get("large_tier_comparison", {})
    lines.extend(["", "## Large tier comparison vs previous tiers"])
    if c:
        lines.extend(
            [
                f"- large_vs_prev_runtime_std_ratio: `{c['large_vs_prev_runtime_std_ratio']:.3f}`",
                f"- large_vs_prev_speedup_std_ratio: `{c['large_vs_prev_speedup_std_ratio']:.3f}`",
                f"- large_cap_hit_rate_mean: `{c['large_cap_hit_rate_mean']:.3f}`",
                f"- large_terminated_early_rate_mean: `{c['large_terminated_early_rate_mean']:.3f}`",
            ]
        )
    else:
        lines.append("- 待验证: large tier comparison unavailable.")

    lines.extend(["", "## Assumptions (待验证)"])
    for a in payload.get("assumptions", []):
        lines.append(f"- {a}")
    return "\n".join(lines) + "\n"


def run_scale_variance_and_write(
    seeds: list[int],
    n_instances_per_scale: int = 4,
    json_path: str | Path = "/Users/openclaw/.openclaw/workspace/reports/2026-03-13_lp_scale_variance.json",
    md_path: str | Path = "/Users/openclaw/.openclaw/workspace/reports/2026-03-13_lp_scale_variance.md",
    csv_path: str | Path = "/Users/openclaw/.openclaw/workspace/reports/2026-03-13_lp_scale_variance.csv",
) -> dict[str, Any]:
    payload = run_scale_variance_study(seeds=seeds, n_instances_per_scale=n_instances_per_scale)
    if not validate_scale_variance_schema(payload):
        raise ValueError("scale variance payload schema validation failed")

    Path(json_path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    Path(md_path).write_text(render_scale_variance_markdown(payload), encoding="utf-8")
    write_scale_variance_csv(payload, csv_path)
    return payload
