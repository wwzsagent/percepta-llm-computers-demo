#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))

from lp_toy_benchmark import run_and_write


if __name__ == "__main__":
    payload = run_and_write()
    print("LP toy benchmark completed")
    print(f"seed={payload['seed']} instances={payload['n_instances']}")
    print(f"all_objectives_agree={payload['summary']['all_objectives_agree']}")
