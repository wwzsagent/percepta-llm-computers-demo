from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))

from lp_toy_benchmark import run_lp_scaling_study, run_scaling_and_write, validate_scaling_study_schema


def test_lp_scaling_study_schema_and_agreement():
    payload = run_lp_scaling_study(seed=42, n_instances_per_scale=3)
    assert validate_scaling_study_schema(payload)
    assert payload["summary"]["all_objectives_agree"] is True


def test_lp_scaling_study_monotonic_sanity_flags_true():
    payload = run_lp_scaling_study(seed=20260313, n_instances_per_scale=3)
    sanity = payload["sanity"]
    assert sanity["shape_nonempty"] is True
    assert sanity["monotonic_brute_eval_count_mean"] is True
    assert sanity["monotonic_brute_step_count_mean"] is True
    assert "any_cap_hit" in sanity


def test_lp_scaling_study_records_cap_and_termination_fields():
    payload = run_lp_scaling_study(seed=20260313, n_instances_per_scale=3)
    labels = [s["scale"]["label"] for s in payload["scale_summaries"]]
    assert "large_toy" in labels

    for s in payload["scale_summaries"]:
        assert "brute_cap_hit_rate" in s
        assert "vm_cap_hit_rate" in s
        assert "terminated_early_rate" in s

    for row in payload["results"]:
        assert "cap_hit" in row["brute_force"]
        assert "timeout_hit" in row["brute_force"]
        assert "terminated_early" in row["brute_force"]
        assert "optimality_guaranteed" in row["brute_force"]


def test_lp_scaling_study_csv_export_rows_match_results():
    with tempfile.TemporaryDirectory() as td:
        json_path = Path(td) / "study.json"
        md_path = Path(td) / "study.md"
        csv_path = Path(td) / "study.csv"
        payload = run_scaling_and_write(
            seed=7,
            n_instances_per_scale=2,
            json_path=json_path,
            md_path=md_path,
            csv_path=csv_path,
        )
        assert json_path.exists()
        assert md_path.exists()
        assert csv_path.exists()

        rows = csv_path.read_text(encoding="utf-8").strip().splitlines()
        assert len(rows) == 1 + len(payload["results"])
