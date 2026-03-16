from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))

from lp_scale_variance import run_scale_variance_and_write


if __name__ == "__main__":
    # limited stability pass for the new large tier remains within this seed set.
    seeds = [20260313 + i for i in range(5)]
    payload = run_scale_variance_and_write(seeds=seeds, n_instances_per_scale=4)
    print("LP per-scale variance study completed")
    print(f"n_seeds={payload['n_seeds']} n_instances_per_scale={payload['n_instances_per_scale']}")
    large = next((r for r in payload["per_scale_variance"] if r["scale"]["label"] == "large_toy"), None)
    if large:
        print(f"large_toy_brute_cap_hit_rate_mean={large['brute_cap_hit_rate']['mean']:.3f}")
