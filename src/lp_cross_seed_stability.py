from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path
from typing import Any

from lp_toy_benchmark import default_scaling_configs, run_lp_scaling_study


DEFAULT_SEEDS = [20260313 + i for i in range(10)]


def _mean(xs: list[float]) -> float:
    return statistics.mean(xs) if xs else 0.0


def _std(xs: list[float]) -> float:
    return statistics.pstdev(xs) if len(xs) > 1 else 0.0


def _seed_row(payload: dict[str, Any], seed: int) -> dict[str, Any]:
    results = payload["results"]
    n = max(len(results), 1)
    agree_rate = sum(1 for r in results if r["objective_agree"]) / n

    brute_eval_mean = _mean([r["brute_force"]["eval_count"] for r in results])
    brute_step_mean = _mean([r["brute_force"]["step_count"] for r in results])
    brute_runtime_mean = _mean([r["brute_force"]["runtime_s"] for r in results])

    vm_eval_mean = _mean([r["vm_scaffold"]["eval_count"] for r in results])
    vm_step_mean = _mean([r["vm_scaffold"]["step_count"] for r in results])
    vm_runtime_mean = _mean([r["vm_scaffold"]["runtime_s"] for r in results])

    return {
        "seed": seed,
        "n_total_instances": len(results),
        "agreement_rate": agree_rate,
        "brute_eval_count_mean": brute_eval_mean,
        "brute_step_count_mean": brute_step_mean,
        "brute_runtime_s_mean": brute_runtime_mean,
        "vm_eval_count_mean": vm_eval_mean,
        "vm_step_count_mean": vm_step_mean,
        "vm_runtime_s_mean": vm_runtime_mean,
        "runtime_speedup_mean": brute_runtime_mean / max(vm_runtime_mean, 1e-12),
        "monotonic_brute_eval_count_mean": payload["sanity"]["monotonic_brute_eval_count_mean"],
        "monotonic_brute_step_count_mean": payload["sanity"]["monotonic_brute_step_count_mean"],
    }


def _aggregate_numeric(rows: list[dict[str, Any]], key: str) -> dict[str, float]:
    vals = [float(r[key]) for r in rows]
    return {
        "mean": _mean(vals),
        "std": _std(vals),
        "min": min(vals) if vals else 0.0,
        "max": max(vals) if vals else 0.0,
    }


def run_cross_seed_stability(
    seeds: list[int] | None = None,
    n_instances_per_scale: int = 4,
) -> dict[str, Any]:
    seeds = seeds or DEFAULT_SEEDS
    scales = default_scaling_configs()

    per_seed: list[dict[str, Any]] = []
    for seed in seeds:
        payload = run_lp_scaling_study(seed=seed, n_instances_per_scale=n_instances_per_scale, scales=scales)
        per_seed.append(_seed_row(payload, seed))

    monotonic_eval_freq = _mean([1.0 if r["monotonic_brute_eval_count_mean"] else 0.0 for r in per_seed])
    monotonic_step_freq = _mean([1.0 if r["monotonic_brute_step_count_mean"] else 0.0 for r in per_seed])

    return {
        "benchmark": "lp_cross_seed_stability",
        "date": "2026-03-13",
        "seeds": seeds,
        "n_seeds": len(seeds),
        "n_instances_per_scale": n_instances_per_scale,
        "scales": [
            {
                "label": s.label,
                "n_vars": s.n_vars,
                "n_cons": s.n_cons,
                "ub_low": s.ub_low,
                "ub_high": s.ub_high,
            }
            for s in scales
        ],
        "per_seed": per_seed,
        "summary": {
            "agreement_rate": _aggregate_numeric(per_seed, "agreement_rate"),
            "brute_eval_count_mean": _aggregate_numeric(per_seed, "brute_eval_count_mean"),
            "brute_step_count_mean": _aggregate_numeric(per_seed, "brute_step_count_mean"),
            "brute_runtime_s_mean": _aggregate_numeric(per_seed, "brute_runtime_s_mean"),
            "vm_eval_count_mean": _aggregate_numeric(per_seed, "vm_eval_count_mean"),
            "vm_step_count_mean": _aggregate_numeric(per_seed, "vm_step_count_mean"),
            "vm_runtime_s_mean": _aggregate_numeric(per_seed, "vm_runtime_s_mean"),
            "runtime_speedup_mean": _aggregate_numeric(per_seed, "runtime_speedup_mean"),
            "monotonicity_frequency": {
                "monotonic_brute_eval_count_mean": monotonic_eval_freq,
                "monotonic_brute_step_count_mean": monotonic_step_freq,
            },
        },
        "assumptions": [
            "待验证: runtime stability across seeds is sensitive to local host jitter and process scheduling.",
            "待验证: this study evaluates toy integer-LP scaling only; no industrial solver baseline included.",
        ],
    }


def validate_cross_seed_schema(payload: dict[str, Any]) -> bool:
    req = [
        "benchmark",
        "date",
        "seeds",
        "n_seeds",
        "n_instances_per_scale",
        "scales",
        "per_seed",
        "summary",
    ]
    if not isinstance(payload, dict) or any(k not in payload for k in req):
        return False
    if payload["benchmark"] != "lp_cross_seed_stability":
        return False
    if not isinstance(payload["per_seed"], list) or len(payload["per_seed"]) != payload["n_seeds"]:
        return False
    for row in payload["per_seed"]:
        for k in [
            "seed",
            "agreement_rate",
            "brute_eval_count_mean",
            "brute_step_count_mean",
            "brute_runtime_s_mean",
            "vm_eval_count_mean",
            "vm_step_count_mean",
            "vm_runtime_s_mean",
            "runtime_speedup_mean",
            "monotonic_brute_eval_count_mean",
            "monotonic_brute_step_count_mean",
        ]:
            if k not in row:
                return False
    return True


def deterministic_replay_signature(payload: dict[str, Any]) -> dict[str, Any]:
    """Runtime-independent signature for deterministic replay checks."""
    return {
        "seeds": payload["seeds"],
        "n_seeds": payload["n_seeds"],
        "n_instances_per_scale": payload["n_instances_per_scale"],
        "per_seed_core": [
            {
                "seed": r["seed"],
                "agreement_rate": r["agreement_rate"],
                "brute_eval_count_mean": r["brute_eval_count_mean"],
                "brute_step_count_mean": r["brute_step_count_mean"],
                "vm_eval_count_mean": r["vm_eval_count_mean"],
                "vm_step_count_mean": r["vm_step_count_mean"],
                "monotonic_brute_eval_count_mean": r["monotonic_brute_eval_count_mean"],
                "monotonic_brute_step_count_mean": r["monotonic_brute_step_count_mean"],
            }
            for r in payload["per_seed"]
        ],
    }


def write_cross_seed_csv(payload: dict[str, Any], csv_path: str | Path) -> None:
    cp = Path(csv_path)
    cp.parent.mkdir(parents=True, exist_ok=True)
    with cp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "seed",
                "n_total_instances",
                "agreement_rate",
                "brute_eval_count_mean",
                "brute_step_count_mean",
                "brute_runtime_s_mean",
                "vm_eval_count_mean",
                "vm_step_count_mean",
                "vm_runtime_s_mean",
                "runtime_speedup_mean",
                "monotonic_brute_eval_count_mean",
                "monotonic_brute_step_count_mean",
            ],
        )
        writer.writeheader()
        writer.writerows(payload["per_seed"])


def maybe_generate_plots_from_csv(csv_path: str | Path, out_prefix: str | Path) -> list[str]:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return []

    rows: list[dict[str, Any]] = []
    with Path(csv_path).open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(row)

    seeds = [int(r["seed"]) for r in rows]
    speedup = [float(r["runtime_speedup_mean"]) for r in rows]
    brute_eval = [float(r["brute_eval_count_mean"]) for r in rows]
    brute_step = [float(r["brute_step_count_mean"]) for r in rows]

    out_paths: list[str] = []

    def save_plot(y: list[float], ylabel: str, suffix: str) -> None:
        plt.figure(figsize=(8, 4))
        plt.plot(seeds, y, marker="o")
        plt.xlabel("seed")
        plt.ylabel(ylabel)
        plt.title(f"LP cross-seed stability: {ylabel}")
        plt.grid(True, alpha=0.25)
        out_path = f"{out_prefix}_{suffix}.png"
        plt.tight_layout()
        plt.savefig(out_path, dpi=140)
        plt.close()
        out_paths.append(out_path)

    save_plot(speedup, "runtime_speedup_mean", "speedup")
    save_plot(brute_eval, "brute_eval_count_mean", "eval")
    save_plot(brute_step, "brute_step_count_mean", "steps")
    return out_paths


def render_cross_seed_markdown(payload: dict[str, Any], plot_paths: list[str] | None = None) -> str:
    s = payload["summary"]
    lines = [
        "# LP Cross-Seed Stability Study (2026-03-13)",
        "",
        "Cross-seed stability for LP scaling configs using >=10 seeds.",
        "",
        "## Summary",
        f"- n_seeds: `{payload['n_seeds']}`",
        f"- seeds: `{payload['seeds']}`",
        f"- agreement_rate mean±std: `{s['agreement_rate']['mean']:.4f} ± {s['agreement_rate']['std']:.4f}`",
        f"- brute_eval_count_mean mean±std: `{s['brute_eval_count_mean']['mean']:.2f} ± {s['brute_eval_count_mean']['std']:.2f}`",
        f"- brute_step_count_mean mean±std: `{s['brute_step_count_mean']['mean']:.2f} ± {s['brute_step_count_mean']['std']:.2f}`",
        f"- brute_runtime_s_mean mean±std: `{s['brute_runtime_s_mean']['mean']:.6f} ± {s['brute_runtime_s_mean']['std']:.6f}`",
        f"- vm_runtime_s_mean mean±std: `{s['vm_runtime_s_mean']['mean']:.6f} ± {s['vm_runtime_s_mean']['std']:.6f}`",
        f"- runtime_speedup_mean mean±std: `{s['runtime_speedup_mean']['mean']:.4f} ± {s['runtime_speedup_mean']['std']:.4f}`",
        f"- monotonicity_frequency.eval: `{s['monotonicity_frequency']['monotonic_brute_eval_count_mean']:.3f}`",
        f"- monotonicity_frequency.steps: `{s['monotonicity_frequency']['monotonic_brute_step_count_mean']:.3f}`",
        "",
        "## Per-seed details",
        "",
        "| seed | agree_rate | brute_eval_mean | brute_step_mean | brute_runtime_mean | vm_runtime_mean | speedup_mean | monotonic_eval | monotonic_steps |",
        "|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|",
    ]

    for r in payload["per_seed"]:
        lines.append(
            "| {seed} | {agreement_rate:.3f} | {brute_eval_count_mean:.1f} | {brute_step_count_mean:.1f} | {brute_runtime_s_mean:.6f} | {vm_runtime_s_mean:.6f} | {runtime_speedup_mean:.3f} | {me} | {ms} |".format(
                **r,
                me="✅" if r["monotonic_brute_eval_count_mean"] else "❌",
                ms="✅" if r["monotonic_brute_step_count_mean"] else "❌",
            )
        )

    lines.extend(["", "## Quick plots"])
    if plot_paths:
        for p in plot_paths:
            lines.append(f"- `{p}`")
    else:
        lines.extend(
            [
                "- 待验证: matplotlib unavailable in runtime; generate plots manually via CSV.",
                "- Plot-ready instructions:",
                "  1. Load `2026-03-13_lp_cross_seed_stability.csv` in Python/pandas.",
                "  2. Plot `runtime_speedup_mean`, `brute_eval_count_mean`, `brute_step_count_mean` against `seed`.",
                "  3. Save as PNG and append links in this report.",
            ]
        )

    lines.extend(["", "## Assumptions (待验证)"])
    for a in payload.get("assumptions", []):
        lines.append(f"- {a}")
    return "\n".join(lines) + "\n"


def run_cross_seed_and_write(
    seeds: list[int] | None = None,
    n_instances_per_scale: int = 4,
    json_path: str | Path = "/Users/openclaw/.openclaw/workspace/reports/2026-03-13_lp_cross_seed_stability.json",
    md_path: str | Path = "/Users/openclaw/.openclaw/workspace/reports/2026-03-13_lp_cross_seed_stability.md",
    csv_path: str | Path = "/Users/openclaw/.openclaw/workspace/reports/2026-03-13_lp_cross_seed_stability.csv",
) -> dict[str, Any]:
    payload = run_cross_seed_stability(seeds=seeds, n_instances_per_scale=n_instances_per_scale)
    if not validate_cross_seed_schema(payload):
        raise ValueError("cross-seed payload schema validation failed")

    jp = Path(json_path)
    mp = Path(md_path)
    jp.parent.mkdir(parents=True, exist_ok=True)
    mp.parent.mkdir(parents=True, exist_ok=True)

    write_cross_seed_csv(payload, csv_path)
    plot_paths = maybe_generate_plots_from_csv(csv_path, str(Path(csv_path).with_suffix("")))

    jp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    mp.write_text(render_cross_seed_markdown(payload, plot_paths=plot_paths), encoding="utf-8")
    return payload
