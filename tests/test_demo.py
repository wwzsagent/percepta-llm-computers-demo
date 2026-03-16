from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))

from benchmark import run_benchmark_suite
from hull_kv import HullKVCache, LinearKVCache, lookup_values
from torch_adapter import TraceRetrievalAdapter
from trace_vm import TraceVM, demo_addition_program, demo_call_program, demo_sum_to_n_program


def test_trace_vm_addition():
    vm = TraceVM()
    trace = vm.run(demo_addition_program(3, 5))
    assert trace[-1] == "halt"
    assert any("out(00000008)" == t for t in trace)


def test_trace_vm_loop_sum_and_control_flow():
    vm = TraceVM()
    trace = vm.run(demo_sum_to_n_program(5))
    assert trace[-1] == "halt"
    assert any(t.startswith("jz(end)=") for t in trace)
    assert any(t == "jmp(loop)" for t in trace)
    assert vm.outputs[-1] == 15


def test_trace_vm_call_ret_stack_frames():
    vm = TraceVM()
    trace = vm.run(demo_call_program(5))
    assert trace[-1] == "halt"
    assert any(t == "call(add_two)" for t in trace)
    assert sum(1 for t in trace if t == "call(add_one)") == 2
    assert sum(1 for t in trace if t == "ret") >= 3
    assert vm.outputs[-1] == 7


def test_hull_matches_linear_small():
    values = list(range(100))
    queries = list(range(100))
    out_lin = lookup_values(LinearKVCache(), values, queries)
    out_hull = lookup_values(HullKVCache(), values, queries)
    assert out_lin == out_hull


def test_benchmark_suite_sanity():
    rows = run_benchmark_suite(scales=[30, 60, 120], trials=3, query_ratio=1.0, base_seed=123)
    assert len(rows) == 3
    for row in rows:
        assert row["linear"].mean > 0
        assert row["hull"].mean > 0
        assert row["linear"].std >= 0
        assert row["hull"].std >= 0
        assert row["linear"].p95 >= row["linear"].p50
        assert row["hull"].p95 >= row["hull"].p50
        assert row["linear"].ci95_low <= row["linear"].mean <= row["linear"].ci95_high
        assert row["hull"].ci95_low <= row["hull"].mean <= row["hull"].ci95_high
        assert row["speedup"].ci95_low <= row["speedup"].mean <= row["speedup"].ci95_high
        assert row["speedup"].mean > 0
        assert row["linear"].ci95_low <= row["linear"].mean <= row["linear"].ci95_high
        assert row["hull"].ci95_low <= row["hull"].mean <= row["hull"].ci95_high
        assert row["speedup"].ci95_low <= row["speedup"].mean <= row["speedup"].ci95_high


def test_torch_adapter_sanity():
    vm = TraceVM()
    trace = vm.run(demo_call_program(7))

    adapter = TraceRetrievalAdapter(d_model=8)
    values = list(range(100))
    out = adapter.forward(trace_tokens=trace, vm_outputs=vm.outputs, values=values)

    assert out.trace_embedding_shape[0] == len(trace)
    assert out.trace_embedding_shape[1] == 8
    assert out.query_indices == [9]  # add_two(7) -> 9
    assert out.retrieved_values == [9]
