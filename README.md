# percepta-llm-computers-demo

A reproducible toy reproduction of core ideas from Percepta's blog post:
**"Can LLMs Be Computers?"**

Blog: https://www.percepta.ai/blog/can-llms-be-computers

## What this reproduces

This project reproduces the **core behavior shape**, not the full internal research system:

1. **In-model execution trace style** (toy)
   - Tiny stack VM emits trace tokens such as `commit(...)`, `out(...)`, `halt`.
   - Includes control flow + locals:
     - `label`, `jump`, `jump_if_zero`
     - `local.set`, `local.get`
   - Includes call-stack semantics:
     - `call`, `ret` with per-frame local slots.
   - Includes demo programs:
     - addition demo (`3+5`)
     - loop demo (`sum 1..n`)
     - function demo (`add_two(n)` via nested calls)

2. **Fast lookup path concept (2D heads + geometric retrieval)** (toy)
   - Baseline: linear max-dot scan over all keys.
   - Fast path: convex-hull-based max-dot query in logarithmic time.
   - Uses the same key/query mapping discussed in the blog's technical note:
     - `k_j = (2j, -j^2)`
     - `q_i = (i, 1)`

3. **Lightweight PyTorch adapter prototype**
   - Demonstrates integration points between VM trace tokens and retrieval backend.
   - Converts trace tokens to bucket IDs, creates embedding tensor (`[T, d_model]`),
     maps VM outputs to query indices, and runs retrieval.
   - If `torch` is unavailable, a Python-list fallback keeps the demo runnable.

4. **Multi-scale benchmark harness**
   - Runs repeated trials for linear vs hull retrieval at multiple scales.
   - Reports `mean/std/p50/p95` plus approximate `95% CI` for each method and speedup.

## What this does NOT claim

- It is **not** a full transformer implementation of Percepta's system.
- It does **not** train/ship their exact model weights.
- It does **not** reproduce their exact token/sec numbers.

## Conservative assumptions (待验证)

- 待验证: Percepta's production HullKVCache likely uses additional engineering and broader query support than this toy append-only hull.
- 待验证: Their internal VM/bytecode execution is richer than this minimal opcode subset.
- 待验证: Their call/return behavior may include stack/memory constraints beyond this simple frame-local model.
- 待验证: Their trace embedding + retrieval bridge is likely learned and tightly coupled to model internals.
- 待验证: Their measured speedups include system-level optimizations not included here.

## Exact project layout

```text
src/
  hull_kv.py        # Linear vs hull cache + 2D key/query mapping
  trace_vm.py       # Tiny stack VM + control flow + locals + call/ret
  torch_adapter.py  # VM trace -> (torch) embedding -> retrieval adapter
  benchmark.py      # Multi-trial benchmark harness + summary stats
scripts/
  run_demo.py       # VM demos + adapter demo + benchmark suite
tests/
  test_demo.py      # VM ops, retrieval equivalence, adapter sanity, benchmark sanity
requirements.txt
```

## Setup

```bash
cd /Users/openclaw/.openclaw/workspace/percepta-llm-computers-demo
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run demo (VM + adapter + benchmark suite)

```bash
python scripts/run_demo.py
```

Output sections:
- `Toy in-model execution trace`
- `PyTorch adapter prototype (toy)`
- `2D attention lookup benchmark suite (toy)`

## Run tests

```bash
pytest -q
```

## LP toy benchmark (new)

Run:

```bash
python scripts/run_lp_toy_benchmark.py
```

Artifacts emitted:
- `/Users/openclaw/.openclaw/workspace/reports/2026-03-13_lp_toy_benchmark.json`
- `/Users/openclaw/.openclaw/workspace/reports/2026-03-13_lp_toy_benchmark.md`

This benchmark compares two paths on small integer LP instances:
- `brute_force`: exhaustive baseline
- `vm_scaffold`: toy VM-style path with explicit step accounting

Assumptions (待验证):
- 待验证: step counts are toy accounting signals, not calibrated hardware/runtime cost.
- 待验证: any comparison framing against industrial solvers (e.g., Gurobi) is non-equivalent here; this benchmark is only for local behavioral agreement checks.

## Current limitations

- Hull cache is append-only and built for the parabola-style key family in this demo; it is not a full dynamic high-dimensional ANN/KV system.
- VM is intentionally tiny and only approximates stack semantics; no typed memory model, no structured exception handling, no host runtime integration.
- `call`/`ret` uses minimal frame-local slots and shared operand stack; this is a pedagogical toy model.
- Adapter uses rule-based token buckets and direct output-to-query mapping; no learned alignment or gradient training path.
- Benchmark is CPU-local Python, single process, no GPU kernels or fused transformer operators.
- Reported speedups are toy-path timing deltas and should not be interpreted as direct production parity.

## Reproduction status

- ✅ Core behavior shape reproduced in runnable form.
- ✅ Includes control-flow + call/ret VM demos, retrieval benchmark harness, adapter prototype, tests, and docs.
- ⚠️ Exact equivalence to Percepta's full system remains 待验证.
