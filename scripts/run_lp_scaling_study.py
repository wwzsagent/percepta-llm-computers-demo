from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))

from lp_toy_benchmark import run_scaling_and_write


if __name__ == "__main__":
    payload = run_scaling_and_write()
    print("LP scaling study completed")
    print(f"seed={payload['seed']} total_instances={payload['summary']['n_total_instances']}")
    print(f"all_objectives_agree={payload['summary']['all_objectives_agree']}")
    print(f"monotonic_eval={payload['sanity']['monotonic_brute_eval_count_mean']}")
