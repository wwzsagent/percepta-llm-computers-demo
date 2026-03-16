#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))

from benchmark import run_benchmark_suite
from torch_adapter import TraceRetrievalAdapter
from trace_vm import TraceVM, demo_addition_program, demo_call_program, demo_sum_to_n_program


def run_vm_demos() -> dict[str, list[str]]:
    vm = TraceVM()
    return {
        "addition": vm.run(demo_addition_program(3, 5)),
        "sum_to_5": vm.run(demo_sum_to_n_program(5)),
        "call_demo": vm.run(demo_call_program(5)),
    }


if __name__ == "__main__":
    print("=== Toy in-model execution trace ===")
    demos = run_vm_demos()

    print("\n-- addition (3 + 5) --")
    for t in demos["addition"]:
        print(t)

    print("\n-- loop demo (sum 1..5) --")
    for t in demos["sum_to_5"]:
        print(t)

    print("\n-- function demo (call/ret: add_two(5)) --")
    for t in demos["call_demo"]:
        print(t)

    print("\n=== PyTorch adapter prototype (toy) ===")
    vm = TraceVM()
    trace = vm.run(demo_call_program(7))
    adapter = TraceRetrievalAdapter(d_model=8)
    values = list(range(100))
    adapter_out = adapter.forward(trace_tokens=trace, vm_outputs=vm.outputs, values=values)
    print(f"trace_embedding_shape={adapter_out.trace_embedding_shape}")
    print(f"query_indices={adapter_out.query_indices}")
    print(f"retrieved_values={adapter_out.retrieved_values}")

    print("\n=== 2D attention lookup benchmark suite (toy) ===")
    suite = run_benchmark_suite(scales=[2000, 5000, 10000], trials=5, query_ratio=1.0)
    for row in suite:
        print(f"\nscale n={row['n_keys']} q={row['n_queries']} trials={row['trials']}")
        print(
            "linear_s "
            f"mean={row['linear'].mean:.4f} std={row['linear'].std:.4f} "
            f"p50={row['linear'].p50:.4f} p95={row['linear'].p95:.4f} "
            f"ci95=[{row['linear'].ci95_low:.4f},{row['linear'].ci95_high:.4f}]"
        )
        print(
            "hull_s   "
            f"mean={row['hull'].mean:.4f} std={row['hull'].std:.4f} "
            f"p50={row['hull'].p50:.4f} p95={row['hull'].p95:.4f} "
            f"ci95=[{row['hull'].ci95_low:.4f},{row['hull'].ci95_high:.4f}]"
        )
        print(
            "speedup  "
            f"mean={row['speedup'].mean:.2f} std={row['speedup'].std:.2f} "
            f"p50={row['speedup'].p50:.2f} p95={row['speedup'].p95:.2f} "
            f"ci95=[{row['speedup'].ci95_low:.2f},{row['speedup'].ci95_high:.2f}]"
        )
