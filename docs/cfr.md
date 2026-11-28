# CFR / self-play track

## Status

- **P0 complete:** explicit-tree solver, Kuhn and toy-river validation.
- **P1 implemented:** 169-class preflop chart with a flop continuation value
  (`solver/preflop.py`).
- **P2 implemented:** bucketed river subgames with exact best-response checks
  (`solver/buckets.py`, `solver/river_subgame.py`).
- **P3 implemented as a street-wise blueprint:** a per-street continuation
  solve for six board textures and five pot sizes (`solver/street_game.py`,
  `solver/blueprint.py`).  This is not a simultaneous four-street tree.
- **P4 implemented:** `bots/frontier_cfr` with an in-memory table, legal-action
  mapping and the shipped `frontier` fallback.
- **Self-play pilot (#12):** larger-policy support and a league PPO path are in
  `pretraining.py` (`--hidden 64 --depth 2`); see `docs/selfplay.md`.
- The shipped `frontier`, `frontier_numpy` and `frontier_frozen` behaviour is
  unchanged.  Solver code is offline only.

## Constraints

Runtime: 1 core, 2 GB, 180 s game clock, 10 s decision/startup, no runtime
writes/network.  The CFR table ships as a NumPy lookup with a fallback to the
current `frontier` policy.  Offline precompute may use any language/tools; the
bot folder may ship ≤ 100 MB of data.

## Solver modules

- `solver/tree.py`: explicit tree with chance, private infosets and a shared
  infoset registry.
- `solver/cfr.py`: alternating CFR+ (regret matching+, average strategy),
  chance-aware counterfactual reaches, exact best response / exploitability.
- `solver/kuhn.py`, `solver/river.py`: P0 validation games.
- `solver/gpu_cfr.py`: vectorized public-tree CFR+ on CPU/CUDA, per-class
  regrets/average strategies and exact per-class best response.
- `solver/public_tree.py`: public decision/fold/showdown/chance tree and
  shared-matrix device transfer.
- `solver/preflop.py`: 169-class preflop game, Monte Carlo all-in equity,
  continuation terminals and chart export.
- `solver/buckets.py`: deterministic `eval7`/k-means card buckets and the
  runtime feature vector.
- `solver/street_game.py`: a single betting street with bucket-aggregated
  showdowns or next-street continuation values.
- `solver/river_subgame.py`: river CLI (`StreetGame` with showdown terminals).
- `solver/blueprint.py`: street-wise blueprint builder and table exporter.
- `solver/subgame_eval.py`: covered-spot comparison with a frontier-like
  bucket policy.
- `solver/benchmark_gpu.py`: CPU/CUDA throughput, memory and table projections.

## P1: preflop chart

**Game.** 169 hand classes, heads-up 200 BB.  Action abstraction: fold, call,
2.5 BB open, 3.5 BB open, 6 BB limp-raise, 9 BB 3-bet, 4-bet jam.  Decision keys
are `(player, pips)`, so histories that reach the same contribution state share
an infoset.  The runtime classifier maps any near-abstraction preflop state to
the same key (open jams and unusual raises fall back).

**Equity.** The 169×169 all-in matrix is a Monte Carlo estimate over physical
combos and boards: 800 samples per class pair, ties count 0.5, overlap is
resampled, and the matrix is symmetrised (`solver/data/preflop_equity.npz`).
Card-removal/blocker correlation between the two classes is ignored.

**Continuation.** A flop terminal is valued as
`pot * (equity - 1/2)` plus a ±2 % pot initiative term and a 2 % pot BB
position term.  This is a hand-class matrix, not a postflop rollout, so it
understates draw realisation and overstates static equity; the noise is a
first-order limitation of the P1 result.

**Solve.** CPU public-tree CFR+, 20,000 iterations: average value −0.239 chips
(SB), exploitability **0.0033 chips**.  The chart is 34 KB
(`solver/data/preflop_chart.npz`).  `bots/frontier_preflop` samples the chart
and falls back to `frontier` for uncovered keys, low clock or illegal actions.

**Evaluation.** 1,500-hand duplicate matches × 4 seeds, sample deployment
(`frontier_preflop` vs the opponent; positive = the chart wins):

| Opponent | bb/100 | SE |
|---|---:|---:|
| `frontier` | **−5.4** | 11.7 |
| `frontier_numpy` | −0.0 | 2.6 |
| `frontier_frozen` | +33.1 | 13.2 |
| `monte_carlo` | +34.8 | 17.7 |
| `rule_book` | +176.0 | 9.2 |
| `calling_station` | +1854.2 | 89.9 |
| `mc_tight3` | +13.0 | 2.9 |
| `exp_rng_gated2` | +3.4 | 4.8 |

The chart is **neutral against `frontier`** (the current preflop behaviour) and
positive against the house bots.  A greedy deployment was −1.1 ± 3.9 and a
premium-hand raise calibration +5.0 ± 11.3 (1,000 × 4); neither reaches the
+10 bb/100 gate.  Clock/startup pass: max 2.28 s of 180 s, 7.9 ms response,
1.0 s startup.  **P1 gate is not met; the chart is archived as an experiment
and is not shipped.**

## P2: bucketed river subgames

**Buckets.** Every unseen two-card combo is bucketed by `eval7` strength
(river) or `[strength, flush draw, straight draw, overcards]` (turn/flop) with
deterministic k-means and strength-ordered labels.  Tables are cached per
`(street, board, k)` under `solver/data/buckets`.

**Subgame.** The river tree has check, 33/75/125 % pot bets, fold/call,
pot-sized raises (two raises maximum) and all-in.  Combo-level showdown signs
are aggregated to bucket level with the two ranges; the solver is vectorized
CFR+ over eight buckets.  `tests/test_river_subgame.py` checks distributions,
matrix bounds, a low exploitability and export round-trips.

**Covered-spot result.** 3,000 iterations on
`Kh Qh 7c 2s 3d`, pot 100, uniform ranges, 8 buckets:

| Metric | Value |
|---|---|
| Exploitability | **0.044 chips** (0.09 % of the 50-chip half-pot) |
| Solver vs frontier-like bucket policy | +4.04 chips |
| Frontier-like policy vs solver | +0.61 chips |
| Net advantage | **+3.43 chips ≈ +171 bb/100** |

On the paired board `Ah Ad 7c 2s 3d` the same comparison is **+282 bb/100**.
The baseline is a bucket-level reconstruction of the shipped 12-feature
policy, not the full engine bot; the result is a covered-spot check, not a
full-game claim.

## P3: street-wise blueprint

A simultaneous four-street tree is too large for the Python traversal.  The
blueprint therefore solves each street with a continuation terminal:

- **River:** exact bucketed showdown.
- **Turn / flop:** bucket-aggregated showdown plus a zero-sum, hand-quality
  weighted next-street value, with a small initiative/position edge.  Draws
  enter through the bucket features, not through a rollout.

For every street (3/4/5), six board textures (paired, monotone, two-tone,
connected, high, low), five pot buckets (20/50/100/200/350 chips), seven action
contexts (root, after check, open, facing small/medium/large, facing raise) and
both positions, the builder solves a street game and averages the bucket
strategies into the context table.  The table stores only average strategies.

The exported table has **900 rows**, is **123 KB**, and all rows are
distributions (max error 1.2e-7).  Mean reduced-game exploitability is
**0.042 chips**, maximum 0.081.  The table is far below the 50 MB cap and the
lookup is microseconds.

The important limitation is the **continuation approximation** and the
**uniform-range assumption**: the flop and turn values are not solved
four-street subgames, and the postflop ranges are not conditioned on the
preflop line.  This is why P3 is a street-wise blueprint rather than the
original full-tree target.

**Full-game check.** `frontier_cfr` (P1 chart + all-street blueprint) lost to
`frontier` by **−92.5 ± 12.0 bb/100** in a 300 × 2 probe.  The full blueprint
is **archived**; it is not shipped.

## P4: `bots/frontier_cfr`

- Loads `preflop_chart.npz` and `blueprint.npz` in memory at startup.
- Preflop: P1 chart, sampled; fallback for uncovered keys.
- Postflop: `street_info` reconstructs raises/check from `previous_state`,
  `classify_context` + `classify_texture` + `nearest_pot` select a row, and the
  live hand is mapped to a strength bucket with the representative board's
  centroids.  No full bucket table is built at runtime; the lookup is
  microseconds.
- Actions are masked to `legal_actions()`; raises clamp to `raise_bounds()`.
  Any missing row, illegal action or low-clock condition falls back to
  `frontier`.
- No runtime writes, threads or network; the same single-thread settings as
  `frontier`.

**Full-game check.**  `frontier_cfr` lost **−92.5 ± 12.0 bb/100** to
`frontier` (300 × 2).  The river-only `frontier_solver` was neutral in the
300 × 2 probe but lost **−13.8 ± 5.2** in the 1,500 × 4 confirmation.  Both pass
the official `check_bot` clock/legality check (max 0.4–2.5 s of 180 s, <5 ms
response, <0.73 s startup).  **P4 head-to-head gate is not met; keep the
shipped `frontier` and archive the integration.**

## Validation (P0)

| Game | Iterations | Infosets | Average value | Exploitability | Runtime |
|---|---|---|---|---|---|
| Kuhn poker | 20,000 | 12 | −0.05569 (target −1/18 = −0.05556) | **0.00162** | 3.0 s |
| Toy river (3 classes) | 5,000 | 12 | −0.05696 | **0.00606** | 1.1 s |

## Gates

- **P1: failed the strength gate.**  Neutral vs `frontier` (−5.4 ± 11.7);
  positive vs the house bots; clock/startup pass.  Archived, not shipped.
- **P2: covered-spot gate passed.**  River subgames reach 0.04–0.05 chips
  exploitability and beat the frontier-like bucket policy by +171 to
  +282 bb/100.  The river-only full-game integration is neutral vs `frontier`
  (−13.8 ± 5.2 in the 1,500 × 4 confirmation), so it is an experiment, not a
  shipped upgrade.
- **P3: size/lookup/convergence pass; held-out win fails.**  123 KB table,
  microsecond lookup, 0.042-chip mean reduced-game exploitability, but the
  full-street blueprint lost −92.5 ± 12.0 to `frontier`.  Archived.
- **P4: rules/clock pass; head-to-head fails.**  `frontier_cfr` and
  `frontier_solver` pass `check_bot` and are clock-safe, but neither beats
  `frontier`.  Keep the shipped bots unchanged.

The track therefore ends with useful offline tooling and validated subgame
solvers, but no shipped CFR bot.  A future attempt should condition postflop
ranges on the preflop line and solve the full tree with a compiled/batched
traversal before retrying P3/P4.

## Reproduction

```sh
# preflop equity + chart (about 15 s on this machine)
python -m solver.preflop --iterations 20000 --equity-samples 800

# river subgame + covered-spot check
python -m solver.river_subgame --board Kh Qh 7c 2s 3d --iterations 20000
python -m solver.subgame_eval --iterations 3000

# street-wise blueprint (about 6 min) and summary
python -m solver.blueprint
python -m solver.report_blueprint

# tests and lint
pytest tests -q
ruff check . && ruff format --check .
```
