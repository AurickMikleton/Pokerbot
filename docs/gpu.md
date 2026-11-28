# GPU CFR toolkit

## Hardware (this machine)

| Resource | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 5090, 33.7 GB VRAM, 170 SMs, compute 12.0 |
| CUDA | 13.5 (driver 620.73.04) |
| PyTorch | 2.15.0+cu132, CUDA available |
| CPU | AMD Ryzen 9 9900X, 12 cores / 24 threads |
| RAM | 60 GB (56 GB available) |
| Disk | ~1.1 TB free |

## What was built

- `solver/public_tree.py` — public betting tree (decision / fold / showdown /
  chance), shared payoff matrices, device transfer with matrix deduplication.
- `solver/gpu_cfr.py` — **vectorized CFR+ over a public tree**, with per-class
  regret/average-strategy tensors, alternating updates, chance-aware traversals,
  average value, exact best response/exploitability (per hand class), and
  memory statistics. Runs on CUDA or CPU.
- `solver/public_games.py` — `ToyRiver` (validates against the explicit-tree
  solver), `SyntheticTree` (throughput/memory), and `RiverBoard` (a real fixed
  5-card river with 1,081 combos and an `eval7` showdown matrix).
- `solver/benchmark_gpu.py` — CPU/CUDA benchmark and memory projections.
- `tests/test_gpu_cfr.py` — 5 tests, including explicit-tree agreement and
  CPU/CUDA parity.

## Correctness

- Toy river, 2,000 iterations: explicit-tree CFR+ value **−0.05793**,
  exploitability 0.00956; vectorized public-tree value **−0.05564**,
  exploitability **0.00031**.
- CPU/CUDA parity: average values −0.056366712 vs −0.056366622; average
  strategies agree within 1e-3.

## Benchmarks

Iterations per second (higher is better):

| Workload | Public nodes | Hand classes | CPU | RTX 5090 |
|---|---|---|---|---|
| Toy river | 9 | 3 | **8,333** | 1,973 |
| Synthetic tree depth 10 | 2,047 | 169 | **27.2** | 9.5 |
| Synthetic tree depth 12 | 8,191 | 50 | **7.9** | 2.6 |
| Synthetic tree depth 8 | 511 | 1,326 | 19.6 | **37.5** |
| Real river board | 9 | 1,081 | 1,965 | **2,182** |

Interpretation:

- **Tiny per-node tensors do not benefit from the GPU.** The Python tree
  recursion and per-node kernel launches dominate; the CPU is faster for the
  preflop/small-tree cases.
- **GPU wins when the class dimension is large** (1,326 classes: ~1.9x) and is
  competitive for the real river subgame.
- The real river demo reaches value −0.0475, exploitability 0.0013 after 300
  iterations (0.14 s on CUDA).

## Full-blueprint memory projections

Regrets + average strategy, fp32, two tensors, 6 actions:

| Infosets | 20 buckets | 50 buckets | 169 buckets |
|---|---|---|---|
| 1e5 | 96 MB | 240 MB | 811 MB |
| 1e6 | 0.96 GB | 2.4 GB | 8.1 GB |
| 1e7 | 9.6 GB | 24 GB | 81 GB |

The 5090's 32.6 GB fits a **1e6-infoset blueprint at 20–50 buckets** comfortably;
`1e7 × 50` is near the limit and `1e7 × 169` does not fit.

## What this means for the tickets

- **P1 (preflop chart, #8):** the preflop public tree is tiny; the CPU solver is
  faster. Use the P0 solver; the GPU adds nothing for this phase.
- **P2 (turn/river subgames, #9):** the GPU engine is ready. A real river subgame
  with 1,081 combos runs at ~2.2k iterations/s; turn/river subgames with large
  class counts are the right target.
- **P3 (full blueprint, #10):** the tensor store fits at 1e6 infosets with 20–50
  buckets, but the **Python public-tree traversal is the bottleneck**: at
  ~8–27 iterations/s for 1–8k public nodes, a 1e6-node tree at 10k iterations
  would take days. A **compiled/batched traversal** (C++/Rust/CUDA) or **Deep
  CFR** is required before the full run. The GPU engine remains the reference
  implementation and tensor backend.
- **P4 (integration, #11):** unchanged; the exported table is a NumPy lookup.
- **Self-play pilot (#12):** CUDA is available; a 64→64 policy is trivial for
  the 5090. The engine stays CPU-only; GPU is for the neural updates.

## How to run

```sh
# correctness (CPU)
pytest tests/test_gpu_cfr.py -q

# benchmark both backends; prints throughput, memory and projections
python -m solver.benchmark_gpu --device cuda

# a real river demo (1,081 combos) is part of the benchmark
```

The solver is offline tooling; no shipped bot imports it.

## Street-wise blueprint (P3)

The P3 implementation does **not** attempt a simultaneous four-street tree.
It solves each street separately with a continuation value, which keeps the
public tree at a few dozen nodes per street:

| Workload | Public nodes | Buckets | Iterations | CPU time |
|---|---|---|---|---|
| River, 1,081 combos | 99 | 8 | 2,000 | 2.4 s |
| River, 1,081 combos | 99 | 8 | 5,000 | ~6 s |
| Flop/turn continuation | ~99 | 8 | 3,000 | ~4 s |

The full blueprint (3 streets × 6 textures × 5 pots) is 90 solves and takes
about 6 minutes on this machine.  It exports **900 rows / 123 KB** with a mean
reduced-game exploitability of 0.042 chips; see
`python -m solver.report_blueprint`.  The full-street bot lost −92.5 ± 12.0
bb/100 to `frontier`, so the table is archived rather than shipped; the
river-only bot was neutral (−3.0 ± 21.8).

The GPU is not used for the blueprint because each per-node tensor is only
8 buckets wide; the CPU traversal is faster.  The GPU remains the right backend
for a future simultaneous full-tree solve with thousands of classes per node.
