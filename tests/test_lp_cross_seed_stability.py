from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))

from lp_cross_seed_stability import (
    deterministic_replay_signature,
    run_cross_seed_and_write,
    run_cross_seed_stability,
    validate_cross_seed_schema,
)


def test_cross_seed_schema_and_seed_count():
    payload = run_cross_seed_stability(seeds=[11, 12, 13], n_instances_per_scale=2)
    assert validate_cross_seed_schema(payload)
    assert payload["n_seeds"] == 3
    assert len(payload["per_seed"]) == 3


def test_cross_seed_deterministic_replay_signature_fixed_small_seed_set():
    seeds = [101, 202, 303]
    p1 = run_cross_seed_stability(seeds=seeds, n_instances_per_scale=2)
    p2 = run_cross_seed_stability(seeds=seeds, n_instances_per_scale=2)
    assert deterministic_replay_signature(p1) == deterministic_replay_signature(p2)


def test_cross_seed_artifact_writes_json_md_csv():
    with tempfile.TemporaryDirectory() as td:
        json_path = Path(td) / "cross_seed.json"
        md_path = Path(td) / "cross_seed.md"
        csv_path = Path(td) / "cross_seed.csv"

        payload = run_cross_seed_and_write(
            seeds=[1, 2, 3],
            n_instances_per_scale=2,
            json_path=json_path,
            md_path=md_path,
            csv_path=csv_path,
        )
        assert validate_cross_seed_schema(payload)
        assert json_path.exists()
        assert md_path.exists()
        assert csv_path.exists()

        rows = csv_path.read_text(encoding="utf-8").strip().splitlines()
        assert len(rows) == 1 + payload["n_seeds"]
