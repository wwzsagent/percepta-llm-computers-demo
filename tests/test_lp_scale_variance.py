from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))

from lp_scale_variance import (
    deterministic_replay_signature,
    run_scale_variance_and_write,
    run_scale_variance_study,
    validate_scale_variance_schema,
)


def test_scale_variance_schema_and_large_tier_present():
    payload = run_scale_variance_study(seeds=[101, 102], n_instances_per_scale=2)
    assert validate_scale_variance_schema(payload)
    labels = [r["scale"]["label"] for r in payload["per_scale_variance"]]
    assert "large_toy" in labels


def test_scale_variance_deterministic_signature_fixed_inputs():
    p1 = run_scale_variance_study(seeds=[333, 444], n_instances_per_scale=2)
    p2 = run_scale_variance_study(seeds=[333, 444], n_instances_per_scale=2)
    assert deterministic_replay_signature(p1) == deterministic_replay_signature(p2)


def test_scale_variance_writes_json_md_csv():
    with tempfile.TemporaryDirectory() as td:
        j = Path(td) / "out.json"
        m = Path(td) / "out.md"
        c = Path(td) / "out.csv"
        payload = run_scale_variance_and_write(
            seeds=[1, 2],
            n_instances_per_scale=2,
            json_path=j,
            md_path=m,
            csv_path=c,
        )
        assert validate_scale_variance_schema(payload)
        assert j.exists() and m.exists() and c.exists()
