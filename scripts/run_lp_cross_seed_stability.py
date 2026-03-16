from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))

from lp_cross_seed_stability import run_cross_seed_and_write


if __name__ == "__main__":
    payload = run_cross_seed_and_write()
    s = payload["summary"]
    print("LP cross-seed stability study completed")
    print(f"n_seeds={payload['n_seeds']} n_instances_per_scale={payload['n_instances_per_scale']}")
    print(f"agreement_rate_mean={s['agreement_rate']['mean']:.4f}")
    print(
        "monotonicity_freq(eval,steps)="
        f"{s['monotonicity_frequency']['monotonic_brute_eval_count_mean']:.3f},"
        f"{s['monotonicity_frequency']['monotonic_brute_step_count_mean']:.3f}"
    )
