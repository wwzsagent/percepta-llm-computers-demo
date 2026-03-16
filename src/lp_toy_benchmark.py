from __future__ import annotations

import csv
import json
import random
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class ToyLPInstance:
    name: str
    c: list[int]
    A: list[list[int]]
    b: list[int]
    ub: list[int]


@dataclass
class SolveResult:
    objective: int
    solution: list[int]
    feasible_count: int
    eval_count: int
    step_count: int
    cap_hit: bool
    timeout_hit: bool
    terminated_early: bool
    optimality_guaranteed: bool


@dataclass
class ScaleConfig:
    label: str
    n_vars: int
    n_cons: int
    ub_low: int = 2
    ub_high: int = 4
    max_eval_count: int | None = None
    max_runtime_s: float | None = None


def _is_feasible(x: list[int], A: list[list[int]], b: list[int]) -> bool:
    for row, rhs in zip(A, b):
        if sum(aij * xj for aij, xj in zip(row, x)) > rhs:
            return False
    return True


def _obj(c: list[int], x: list[int]) -> int:
    return sum(ci * xi for ci, xi in zip(c, x))


def _enumerate_points(ub: list[int]) -> list[list[int]]:
    pts: list[list[int]] = [[]]
    for bound in ub:
        nxt: list[list[int]] = []
        for p in pts:
            for v in range(bound + 1):
                nxt.append([*p, v])
        pts = nxt
    return pts


def brute_force_solve(
    inst: ToyLPInstance,
    max_eval_count: int | None = None,
    max_runtime_s: float | None = None,
) -> SolveResult:
    best_obj = -10**18
    best_x = [0] * len(inst.c)
    feasible = 0
    eval_count = 0
    cap_hit = False
    timeout_hit = False
    t0 = time.perf_counter()

    for x in _enumerate_points(inst.ub):
        if max_eval_count is not None and eval_count >= max_eval_count:
            cap_hit = True
            break
        if max_runtime_s is not None and (time.perf_counter() - t0) >= max_runtime_s:
            timeout_hit = True
            break

        eval_count += 1
        if not _is_feasible(x, inst.A, inst.b):
            continue
        feasible += 1
        z = _obj(inst.c, x)
        if z > best_obj:
            best_obj = z
            best_x = x

    m = len(inst.A)
    n = len(inst.c)
    step_count = eval_count * (m * (2 * n + 1)) + feasible * (2 * n)
    terminated_early = cap_hit or timeout_hit
    return SolveResult(best_obj, best_x, feasible, eval_count, step_count, cap_hit, timeout_hit, terminated_early, not terminated_early)


def vm_scaffold_solve(
    inst: ToyLPInstance,
    max_eval_count: int | None = None,
    max_runtime_s: float | None = None,
) -> SolveResult:
    """Toy VM-scaffold path with explicit accounting.

    待验证: this is a behavioral scaffold, not a faithful Percepta runtime.
    """
    best_obj = -10**18
    best_x = [0] * len(inst.c)
    feasible = 0
    eval_count = 0
    steps = 0
    cap_hit = False
    timeout_hit = False
    t0 = time.perf_counter()

    for x in _enumerate_points(inst.ub):
        if max_eval_count is not None and eval_count >= max_eval_count:
            cap_hit = True
            break
        if max_runtime_s is not None and (time.perf_counter() - t0) >= max_runtime_s:
            timeout_hit = True
            break

        eval_count += 1
        steps += 1

        is_feasible = True
        for row, rhs in zip(inst.A, inst.b):
            acc = 0
            for aij, xj in zip(row, x):
                acc += aij * xj
                steps += 2
            steps += 1
            if acc > rhs:
                is_feasible = False
                break

        if not is_feasible:
            continue

        feasible += 1
        z = 0
        for ci, xi in zip(inst.c, x):
            z += ci * xi
            steps += 2

        steps += 1
        if z > best_obj:
            best_obj = z
            best_x = x
            steps += len(x)

    terminated_early = cap_hit or timeout_hit
    return SolveResult(best_obj, best_x, feasible, eval_count, steps, cap_hit, timeout_hit, terminated_early, not terminated_early)


def generate_instances(
    seed: int,
    n_instances: int = 6,
    n_vars: int = 3,
    n_cons: int = 3,
    ub_low: int = 3,
    ub_high: int = 7,
) -> list[ToyLPInstance]:
    rng = random.Random(seed)
    out: list[ToyLPInstance] = []
    for i in range(n_instances):
        c = [rng.randint(1, 8) for _ in range(n_vars)]
        ub = [rng.randint(ub_low, ub_high) for _ in range(n_vars)]
        A = [[rng.randint(0, 5) for _ in range(n_vars)] for _ in range(n_cons)]
        b = [rng.randint(n_vars, sum(ub) * 3) for _ in range(n_cons)]
        out.append(ToyLPInstance(name=f"lp_{i:02d}", c=c, A=A, b=b, ub=ub))
    return out


def _solve_instance(inst: ToyLPInstance, max_eval_count: int | None = None, max_runtime_s: float | None = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    brute = brute_force_solve(inst, max_eval_count=max_eval_count, max_runtime_s=max_runtime_s)
    t1 = time.perf_counter()

    t2 = time.perf_counter()
    vm = vm_scaffold_solve(inst, max_eval_count=max_eval_count, max_runtime_s=max_runtime_s)
    t3 = time.perf_counter()

    agree = brute.objective == vm.objective
    if not agree:
        raise AssertionError(f"Objective mismatch for {inst.name}: {brute.objective} vs {vm.objective}")

    return {
        "instance": asdict(inst),
        "brute_force": {**asdict(brute), "runtime_s": t1 - t0},
        "vm_scaffold": {**asdict(vm), "runtime_s": t3 - t2},
        "objective_agree": agree,
    }


def run_lp_toy_benchmark(seed: int = 20260313, n_instances: int = 6) -> dict[str, Any]:
    instances = generate_instances(seed=seed, n_instances=n_instances)
    rows: list[dict[str, Any]] = [_solve_instance(inst) for inst in instances]

    speedups = [r["brute_force"]["runtime_s"] / max(r["vm_scaffold"]["runtime_s"], 1e-12) for r in rows]
    vm_step_share = [r["vm_scaffold"]["step_count"] / max(r["brute_force"]["step_count"], 1) for r in rows]

    return {
        "benchmark": "lp_toy_benchmark",
        "date": "2026-03-13",
        "seed": seed,
        "n_instances": n_instances,
        "results": rows,
        "summary": {
            "all_objectives_agree": all(r["objective_agree"] for r in rows),
            "runtime_speedup_mean": statistics.mean(speedups) if speedups else 0.0,
            "runtime_speedup_median": statistics.median(speedups) if speedups else 0.0,
            "vm_to_bruteforce_step_ratio_mean": statistics.mean(vm_step_share) if vm_step_share else 0.0,
        },
        "assumptions": [
            "待验证: vm_scaffold step_count is an explicit toy accounting model, not hardware-calibrated.",
            "待验证: comparison to industrial LP solvers (e.g., Gurobi) is not apples-to-apples in this toy benchmark.",
        ],
    }


def default_scaling_configs() -> list[ScaleConfig]:
    return [
        ScaleConfig(label="small", n_vars=2, n_cons=2, ub_low=2, ub_high=3),
        ScaleConfig(label="small_plus", n_vars=3, n_cons=3, ub_low=2, ub_high=3),
        ScaleConfig(label="medium", n_vars=4, n_cons=4, ub_low=2, ub_high=3),
        ScaleConfig(label="medium_plus", n_vars=5, n_cons=5, ub_low=2, ub_high=3),
        ScaleConfig(label="large_toy", n_vars=6, n_cons=6, ub_low=2, ub_high=3, max_eval_count=1500, max_runtime_s=0.2),
    ]


def run_lp_scaling_study(
    seed: int = 20260313,
    n_instances_per_scale: int = 4,
    scales: list[ScaleConfig] | None = None,
) -> dict[str, Any]:
    scales = scales or default_scaling_configs()
    rng = random.Random(seed)

    per_scale: list[dict[str, Any]] = []
    flat_results: list[dict[str, Any]] = []

    for idx, scale in enumerate(scales):
        scale_seed = rng.randint(1, 10**9)
        instances = generate_instances(
            seed=scale_seed,
            n_instances=n_instances_per_scale,
            n_vars=scale.n_vars,
            n_cons=scale.n_cons,
            ub_low=scale.ub_low,
            ub_high=scale.ub_high,
        )

        rows = []
        for j, inst in enumerate(instances):
            inst.name = f"{scale.label}_lp_{j:02d}"
            solved = _solve_instance(inst, max_eval_count=scale.max_eval_count, max_runtime_s=scale.max_runtime_s)
            solved["scale"] = {
                "index": idx,
                "label": scale.label,
                "n_vars": scale.n_vars,
                "n_cons": scale.n_cons,
                "max_eval_count": scale.max_eval_count,
                "max_runtime_s": scale.max_runtime_s,
            }
            solved["expected_search_points"] = int(__import__("math").prod(u + 1 for u in inst.ub))
            rows.append(solved)
            flat_results.append(solved)

        brute_eval_mean = statistics.mean(r["brute_force"]["eval_count"] for r in rows)
        vm_eval_mean = statistics.mean(r["vm_scaffold"]["eval_count"] for r in rows)
        brute_step_mean = statistics.mean(r["brute_force"]["step_count"] for r in rows)
        vm_step_mean = statistics.mean(r["vm_scaffold"]["step_count"] for r in rows)
        brute_runtime_mean = statistics.mean(r["brute_force"]["runtime_s"] for r in rows)
        vm_runtime_mean = statistics.mean(r["vm_scaffold"]["runtime_s"] for r in rows)

        brute_cap_hits = sum(1 for r in rows if r["brute_force"].get("cap_hit"))
        vm_cap_hits = sum(1 for r in rows if r["vm_scaffold"].get("cap_hit"))
        any_terminated = sum(
            1
            for r in rows
            if r["brute_force"].get("terminated_early") or r["vm_scaffold"].get("terminated_early")
        )

        per_scale.append(
            {
                "scale": asdict(scale),
                "n_instances": len(rows),
                "objective_agreement_rate": sum(1 for r in rows if r["objective_agree"]) / max(len(rows), 1),
                "brute_eval_count_mean": brute_eval_mean,
                "vm_eval_count_mean": vm_eval_mean,
                "brute_step_count_mean": brute_step_mean,
                "vm_step_count_mean": vm_step_mean,
                "brute_runtime_s_mean": brute_runtime_mean,
                "vm_runtime_s_mean": vm_runtime_mean,
                "runtime_speedup_mean": brute_runtime_mean / max(vm_runtime_mean, 1e-12),
                "brute_cap_hit_rate": brute_cap_hits / max(len(rows), 1),
                "vm_cap_hit_rate": vm_cap_hits / max(len(rows), 1),
                "terminated_early_rate": any_terminated / max(len(rows), 1),
                "results": rows,
            }
        )

    payload = {
        "benchmark": "lp_scaling_study",
        "date": "2026-03-13",
        "seed": seed,
        "n_instances_per_scale": n_instances_per_scale,
        "scale_summaries": per_scale,
        "results": flat_results,
        "summary": {
            "all_objectives_agree": all(r["objective_agree"] for r in flat_results),
            "n_total_instances": len(flat_results),
        },
        "assumptions": [
            "待验证: scaling remains in toy integer-LP bounds; does not represent industrial-size LP complexity.",
            "待验证: runtime measurements are local Python timings and can vary with host load.",
            "待验证: cap/timeout guards provide safe fallback but may return suboptimal objectives when terminated early.",
        ],
    }
    payload["sanity"] = compute_scaling_sanity(payload)
    return payload


def compute_scaling_sanity(payload: dict[str, Any]) -> dict[str, Any]:
    scales = payload.get("scale_summaries", [])
    brute_eval = [s["brute_eval_count_mean"] for s in scales]
    brute_steps = [s["brute_step_count_mean"] for s in scales]
    monotonic_eval = all(x2 >= x1 for x1, x2 in zip(brute_eval, brute_eval[1:]))
    monotonic_steps = all(x2 >= x1 for x1, x2 in zip(brute_steps, brute_steps[1:]))
    return {
        "monotonic_brute_eval_count_mean": monotonic_eval,
        "monotonic_brute_step_count_mean": monotonic_steps,
        "shape_nonempty": len(scales) > 0 and all(s.get("n_instances", 0) > 0 for s in scales),
        "any_cap_hit": any(s.get("brute_cap_hit_rate", 0) > 0 or s.get("vm_cap_hit_rate", 0) > 0 for s in scales),
    }


def validate_benchmark_schema(payload: dict[str, Any]) -> bool:
    if not isinstance(payload, dict):
        return False
    for k in ["benchmark", "date", "seed", "n_instances", "results", "summary", "assumptions"]:
        if k not in payload:
            return False
    if payload["benchmark"] != "lp_toy_benchmark":
        return False
    if not isinstance(payload["results"], list):
        return False
    for row in payload["results"]:
        if not all(k in row for k in ["instance", "brute_force", "vm_scaffold", "objective_agree"]):
            return False
    return True


def validate_scaling_study_schema(payload: dict[str, Any]) -> bool:
    req = ["benchmark", "date", "seed", "n_instances_per_scale", "scale_summaries", "results", "summary", "sanity"]
    if not isinstance(payload, dict) or any(k not in payload for k in req):
        return False
    if payload["benchmark"] != "lp_scaling_study":
        return False
    if not isinstance(payload["scale_summaries"], list) or not payload["scale_summaries"]:
        return False
    for s in payload["scale_summaries"]:
        for k in [
            "scale",
            "n_instances",
            "objective_agreement_rate",
            "brute_eval_count_mean",
            "brute_step_count_mean",
            "runtime_speedup_mean",
            "brute_cap_hit_rate",
            "vm_cap_hit_rate",
            "terminated_early_rate",
            "results",
        ]:
            if k not in s:
                return False
    return True


def render_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# LP Toy Benchmark (2026-03-13)",
        "",
        "Toy integer-LP benchmark comparing brute-force vs vm_scaffold path with explicit step accounting.",
        "",
        "## Summary",
        f"- seed: `{payload['seed']}`",
        f"- instances: `{payload['n_instances']}`",
        f"- all_objectives_agree: `{payload['summary']['all_objectives_agree']}`",
        f"- runtime_speedup_mean: `{payload['summary']['runtime_speedup_mean']:.4f}`",
        f"- runtime_speedup_median: `{payload['summary']['runtime_speedup_median']:.4f}`",
        f"- vm_to_bruteforce_step_ratio_mean: `{payload['summary']['vm_to_bruteforce_step_ratio_mean']:.4f}`",
        "",
        "## Per-instance",
        "",
        "| instance | brute_obj | vm_obj | agree | brute_s | vm_s | brute_steps | vm_steps |",
        "|---|---:|---:|:---:|---:|---:|---:|---:|",
    ]

    for row in payload["results"]:
        lines.append(
            "| {name} | {bo} | {vo} | {ag} | {bs:.6f} | {vs:.6f} | {bst} | {vst} |".format(
                name=row["instance"]["name"],
                bo=row["brute_force"]["objective"],
                vo=row["vm_scaffold"]["objective"],
                ag="✅" if row["objective_agree"] else "❌",
                bs=row["brute_force"]["runtime_s"],
                vs=row["vm_scaffold"]["runtime_s"],
                bst=row["brute_force"]["step_count"],
                vst=row["vm_scaffold"]["step_count"],
            )
        )

    lines.extend(["", "## Assumptions (待验证)"])
    for a in payload.get("assumptions", []):
        lines.append(f"- {a}")

    return "\n".join(lines) + "\n"


def render_scaling_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# LP Scaling Study (2026-03-13)",
        "",
        "Scale sweep for toy integer LP instances from small to medium bounds.",
        "",
        "## Summary",
        f"- seed: `{payload['seed']}`",
        f"- n_instances_per_scale: `{payload['n_instances_per_scale']}`",
        f"- n_total_instances: `{payload['summary']['n_total_instances']}`",
        f"- all_objectives_agree: `{payload['summary']['all_objectives_agree']}`",
        f"- sanity.monotonic_brute_eval_count_mean: `{payload['sanity']['monotonic_brute_eval_count_mean']}`",
        f"- sanity.monotonic_brute_step_count_mean: `{payload['sanity']['monotonic_brute_step_count_mean']}`",
        f"- sanity.any_cap_hit: `{payload['sanity']['any_cap_hit']}`",
        "",
        "## Scale summaries",
        "",
        "| scale | n_vars | n_cons | n_inst | agree_rate | brute_eval_mean | brute_steps_mean | speedup_mean | cap_hit_rate(brute/vm) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for s in payload["scale_summaries"]:
        sc = s["scale"]
        lines.append(
            "| {label} | {n_vars} | {n_cons} | {n_inst} | {agree:.3f} | {eval_mean:.1f} | {steps_mean:.1f} | {speed:.3f} | {br:.2f}/{vr:.2f} |".format(
                label=sc["label"],
                n_vars=sc["n_vars"],
                n_cons=sc["n_cons"],
                n_inst=s["n_instances"],
                agree=s["objective_agreement_rate"],
                eval_mean=s["brute_eval_count_mean"],
                steps_mean=s["brute_step_count_mean"],
                speed=s["runtime_speedup_mean"],
                br=s["brute_cap_hit_rate"],
                vr=s["vm_cap_hit_rate"],
            )
        )

    lines.extend(["", "## Assumptions (待验证)"])
    for a in payload.get("assumptions", []):
        lines.append(f"- {a}")

    return "\n".join(lines) + "\n"


def write_artifacts(payload: dict[str, Any], json_path: str | Path, md_path: str | Path) -> None:
    jp = Path(json_path)
    mp = Path(md_path)
    jp.parent.mkdir(parents=True, exist_ok=True)
    mp.parent.mkdir(parents=True, exist_ok=True)

    jp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    mp.write_text(render_markdown(payload), encoding="utf-8")


def write_scaling_artifacts(
    payload: dict[str, Any],
    json_path: str | Path,
    md_path: str | Path,
    csv_path: str | Path | None = None,
) -> None:
    jp = Path(json_path)
    mp = Path(md_path)
    jp.parent.mkdir(parents=True, exist_ok=True)
    mp.parent.mkdir(parents=True, exist_ok=True)

    jp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    mp.write_text(render_scaling_markdown(payload), encoding="utf-8")

    if csv_path:
        cp = Path(csv_path)
        cp.parent.mkdir(parents=True, exist_ok=True)
        with cp.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "scale_index",
                    "scale_label",
                    "n_vars",
                    "n_cons",
                    "instance_name",
                    "objective_agree",
                    "brute_objective",
                    "vm_objective",
                    "brute_eval_count",
                    "vm_eval_count",
                    "brute_step_count",
                    "vm_step_count",
                    "brute_runtime_s",
                    "vm_runtime_s",
                    "expected_search_points",
                    "scale_max_eval_count",
                    "scale_max_runtime_s",
                    "brute_cap_hit",
                    "vm_cap_hit",
                    "brute_timeout_hit",
                    "vm_timeout_hit",
                    "brute_terminated_early",
                    "vm_terminated_early",
                ],
            )
            writer.writeheader()
            for row in payload["results"]:
                scale = row["scale"]
                writer.writerow(
                    {
                        "scale_index": scale["index"],
                        "scale_label": scale["label"],
                        "n_vars": scale["n_vars"],
                        "n_cons": scale["n_cons"],
                        "instance_name": row["instance"]["name"],
                        "objective_agree": row["objective_agree"],
                        "brute_objective": row["brute_force"]["objective"],
                        "vm_objective": row["vm_scaffold"]["objective"],
                        "brute_eval_count": row["brute_force"]["eval_count"],
                        "vm_eval_count": row["vm_scaffold"]["eval_count"],
                        "brute_step_count": row["brute_force"]["step_count"],
                        "vm_step_count": row["vm_scaffold"]["step_count"],
                        "brute_runtime_s": row["brute_force"]["runtime_s"],
                        "vm_runtime_s": row["vm_scaffold"]["runtime_s"],
                        "expected_search_points": row["expected_search_points"],
                        "scale_max_eval_count": scale.get("max_eval_count"),
                        "scale_max_runtime_s": scale.get("max_runtime_s"),
                        "brute_cap_hit": row["brute_force"].get("cap_hit", False),
                        "vm_cap_hit": row["vm_scaffold"].get("cap_hit", False),
                        "brute_timeout_hit": row["brute_force"].get("timeout_hit", False),
                        "vm_timeout_hit": row["vm_scaffold"].get("timeout_hit", False),
                        "brute_terminated_early": row["brute_force"].get("terminated_early", False),
                        "vm_terminated_early": row["vm_scaffold"].get("terminated_early", False),
                    }
                )


def run_and_write(
    seed: int = 20260313,
    n_instances: int = 6,
    json_path: str | Path = "/Users/openclaw/.openclaw/workspace/reports/2026-03-13_lp_toy_benchmark.json",
    md_path: str | Path = "/Users/openclaw/.openclaw/workspace/reports/2026-03-13_lp_toy_benchmark.md",
) -> dict[str, Any]:
    payload = run_lp_toy_benchmark(seed=seed, n_instances=n_instances)
    if not validate_benchmark_schema(payload):
        raise ValueError("benchmark payload schema validation failed")
    write_artifacts(payload, json_path=json_path, md_path=md_path)
    return payload


def run_scaling_and_write(
    seed: int = 20260313,
    n_instances_per_scale: int = 4,
    json_path: str | Path = "/Users/openclaw/.openclaw/workspace/reports/2026-03-13_lp_scaling_study.json",
    md_path: str | Path = "/Users/openclaw/.openclaw/workspace/reports/2026-03-13_lp_scaling_study.md",
    csv_path: str | Path = "/Users/openclaw/.openclaw/workspace/reports/2026-03-13_lp_scaling_study.csv",
) -> dict[str, Any]:
    payload = run_lp_scaling_study(seed=seed, n_instances_per_scale=n_instances_per_scale)
    if not validate_scaling_study_schema(payload):
        raise ValueError("scaling study payload schema validation failed")
    write_scaling_artifacts(payload, json_path=json_path, md_path=md_path, csv_path=csv_path)
    return payload


if __name__ == "__main__":
    run_and_write()
