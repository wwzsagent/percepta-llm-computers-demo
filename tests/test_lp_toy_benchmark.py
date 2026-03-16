from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))

from lp_toy_benchmark import run_lp_toy_benchmark, validate_benchmark_schema


def test_lp_benchmark_schema_valid():
    payload = run_lp_toy_benchmark(seed=123, n_instances=3)
    assert validate_benchmark_schema(payload)
    assert payload["summary"]["all_objectives_agree"] is True


def test_lp_benchmark_deterministic_seed_behavior():
    p1 = run_lp_toy_benchmark(seed=777, n_instances=4)
    p2 = run_lp_toy_benchmark(seed=777, n_instances=4)

    insts1 = [r["instance"] for r in p1["results"]]
    insts2 = [r["instance"] for r in p2["results"]]
    assert insts1 == insts2

    objs1 = [r["brute_force"]["objective"] for r in p1["results"]]
    objs2 = [r["brute_force"]["objective"] for r in p2["results"]]
    assert objs1 == objs2


def test_lp_benchmark_objective_agreement_between_paths():
    payload = run_lp_toy_benchmark(seed=20260313, n_instances=5)
    for row in payload["results"]:
        assert row["objective_agree"] is True
        assert row["brute_force"]["objective"] == row["vm_scaffold"]["objective"]
