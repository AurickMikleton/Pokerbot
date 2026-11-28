# CFR / self-play track

## Status

- **P0 complete** (solver + small-game validation); gate passed.
- **P1 / P2 open** (issues #8 / #9), unblocked by P0.
- **P3** (#10) and **P4** (#11) remain gated by P1/P2.
- **Self-play pilot** (#12) is a parallel, compute-heavy experiment.
- The shipped bots are unchanged; the solver is offline tooling and is not
  imported by any bot.

## Constraints

Runtime: 1 core, 2 GB, 180 s game clock, 10 s decision/startup, no runtime
writes/network. The CFR table ships as a NumPy lookup with a fallback to the
current `frontier` policy. Offline precompute may use any language/tools; the
bot folder may ship ≤ 100 MB of data.

## Abstraction spec (for the full blueprint)

**Betting**
- Preflop: open 2.5 BB / 3.5 BB, 3-bet ~9 BB, 4-bet all-in, call, fold.
- Postflop: bet 33% / 75% / 125% pot, raise ~2.5×, all-in; check/call/fold.
- At most 3 raises per street; no min-bet spam.
- Stack/pot buckets: SPR into ~5 buckets, pot into ~5 buckets.

**Cards**
- Preflop: 169 hand classes × position (button/BB).
- Postflop: 10–20 strength buckets per street, optionally crossed with board
  texture (paired, suited, connected, high-card); combo→bucket tables are
  precomputed with `eval7` and k-means, and cached per `(street, board)`.
- Start coarse; widen only after a gate win.

**Infoset key**
```
(street, position, hole bucket, board bucket,
 pot bucket, SPR bucket, action-history id)
```
Hash to an integer index. Target ≤ 1e6 infosets for the first full blueprint.

**Size estimate**
- 1e6 infosets × ~6 actions × fp16 average strategy ≈ 12 MB (plus bucket tables
  and keys). Export only the average strategy, not regrets; quantize.
- If the infoset count exceeds ~1e7, reduce buckets/actions or compress rather
  than shipping an oversized table.

## Solver

- `solver/tree.py`: explicit tree with chance, private infosets and a shared
  infoset registry.
- `solver/cfr.py`: alternating CFR+ (regret matching+, average strategy),
  chance-aware counterfactual reaches, exact best response / exploitability
  by pure-strategy enumeration for small games.
- `solver/kuhn.py`, `solver/river.py`: validation games.
- `tests/test_cfr.py`: value, exploitability, best-response dominance and
  distribution checks.
- `solver/gpu_cfr.py`: vectorized public-tree CFR+ on CPU/CUDA, with per-class
  regrets/average strategies and exact per-class best response. See
  [docs/gpu.md](gpu.md) for hardware, correctness and benchmarks.
- The full blueprint will need a compiled/batched traversal (C++/Rust/CUDA) or
  Deep CFR; the Python solvers are the correctness reference and the
  preflop/river engine.

## GPU toolkit

The RTX 5090 (32.6 GB) is available. The vectorized public-tree engine is
**P2-ready** (river: ~2.2k iterations/s at 1,081 combos). P1 uses the CPU
solver (the preflop tree is tiny and CPU is faster). P3 needs a
compiled/batched traversal or Deep CFR: the tensor store fits 1e6 infosets at
20–50 buckets (0.96–2.4 GB), but the Python traversal is the bottleneck.
Details and projections: [docs/gpu.md](gpu.md).

## Validation (P0)

| Game | Iterations | Infosets | Average value | Exploitability | Runtime |
|---|---|---|---|---|---|
| Kuhn poker | 20,000 | 12 | −0.05569 (target −1/18 = −0.05556) | **0.00162** | 3.0 s |
| Toy river (3 classes) | 5,000 | 12 | −0.05696 | **0.00606** | 1.1 s |

`pytest tests/test_cfr.py`: 4 passed. The toy river is a three-class,
one-bet-size Bayesian river with a fixed board abstraction; it exercises
private information, chance and betting.

## Gates and next steps

- **P1 (preflop chart):** ≥ +10 bb/100 vs the current preflop behaviour and no
  regression beyond noise; otherwise archive the preflop branch.
- **P2 (turn/river subgames):** exploitability below the agreed threshold and
  gains in covered spots; otherwise archive.
- **P3 (full blueprint):** reduced-tree convergence first, table < 50 MB,
  lookup < 1 ms, and a held-out win before integration.
- **P4 (integration):** beats `frontier` head-to-head, no losing matchup to a
  previously beaten opponent, clock/startup pass.

If P1 or P2 fails, stop the CFR track; do not proceed to the full blueprint.
