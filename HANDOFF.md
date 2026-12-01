# Pokerbot handoff — CFR / self-play track

**Date:** 2026-11-30  
**Repo:** `/home/aurick/Documents/GitHub/Pokerbot`  
**Branch:** `main`, in sync with `origin/main` at **`d309525`**  
**Tests:** 58 passed (`pytest -q`), `ruff check .` and `ruff format --check .` clean  
**Shipped bots:** unchanged — `frontier`, `frontier_numpy`, `frontier_frozen`

This document is a handoff for another model/engineer. It records what was
built, every measured result, why the CFR bots were **not** shipped, and the
most promising next directions. Read `docs/cfr.md`, `docs/gpu.md`,
`docs/selfplay.md` and `docs/results.md` for the long-form versions.

> Note: the working tree may show local changes in `results/games.json` and
> `results/matchups.json`; they are not part of the CFR commit and may be
> user/arena output. Leave them alone unless asked.

---

## 1. Mission and hard constraints

Heads-up poker bot for the DevNet.CSU / MIT Pokerbots November 2026 guide.

- 400-chip stacks, blinds 1/2 (200 BB), 3,000 hands, 180-second game clock.
- Runtime: **1 core, 2 GB RAM**, 10 s startup, 10 s per decision.
- **No runtime writes, no network, no engine access, no background workers.**
- Bot folder ships ≤ 100 MB; unchanged `skeleton/`; `player.py` entrypoint.
- `torch` is approved but must be single-threaded inference only
  (`OMP_NUM_THREADS=1`, `torch.set_num_threads(1)`, `torch.no_grad()`).
- Offline solver tooling may use any hardware; the solver is not imported by
  any shipped bot.

Current shipped policy: a 12-input → 4-action linear network trained by
imitation, greedy action selection, plus hand-tuned opponent regimes. It is
the bar to beat. All CFR/self-play experiments failed that bar head-to-head.

Hardware available for offline work:

| Resource | Value |
|---|---|
| GPU | NVIDIA RTX 5090, 33.7 GB VRAM, 170 SMs, compute 12.0 |
| CUDA | 13.5 / driver 620.73.04 |
| PyTorch | 2.15.0+cu132 |
| CPU | AMD Ryzen 9 9900X, 12 cores / 24 threads |
| RAM | 60 GB |
| Disk | ~1.1 TB free |

The user authorized maxing out RAM/CPU/GPU for offline exploration.

---

## 2. Current results at a glance

Positive numbers mean the experiment beats the named opponent.

### P1 — preflop chart (`bots/frontier_preflop`)

1,500-hand duplicate matches × 4 seeds, sample deployment:

| Opponent | bb/100 | SE |
|---|---:|---:|
| **`frontier`** | **−5.4** | 11.7 |
| `frontier_numpy` | −0.0 | 2.6 |
| `frontier_frozen` | +33.1 | 13.2 |
| `monte_carlo` | +34.8 | 17.7 |
| `rule_book` | +176.0 | 9.2 |
| `calling_station` | +1854.2 | 89.9 |
| `mc_tight3` | +13.0 | 2.9 |
| `exp_rng_gated2` | +3.4 | 4.8 |

- Greedy chart (`frontier_preflop_greedy`): **−1.1 ± 3.9** vs `frontier`
  (1,500 × 4).
- Premium-hand raise calibration (`frontier_preflop_premium`):
  **+5.0 ± 11.3** vs `frontier` (1,000 × 4).
- Clock: 2.28 s of 180 s, 7.9 ms max response, 1.0 s startup.
- Verdict: **+10 bb/100 gate not met.** Neutral vs `frontier`, useful vs
  house bots. Archived, not shipped.

### P2 — river subgames (`bots/frontier_solver`)

- 8-bucket river CFR+, exact best response.
- Exploitability **0.044–0.045 chips** after 3,000 iterations.
- Covered-spot advantage vs a bucket-level reconstruction of the frontier
  policy: **+171 bb/100** on `Kh Qh 7c 2s 3d`, **+282 bb/100** on
  `Ah Ad 7c 2s 3d`.
- River-only full-game bot: **−13.8 ± 5.2 bb/100 vs `frontier`** at 1,500 × 4.
  (A 300 × 2 probe had looked neutral at −3.0 ± 21.8; the small probe misled.)
- Verdict: solver is good; the uniform-range/runtime transfer is not good
  enough. Experiment, not shipped.

### P3 — street-wise blueprint (`bots/frontier_cfr`)

- 3 streets × 6 textures × 5 pots × 7 contexts × 2 positions = 90 solves.
- Export: **900 rows, 123 KB**, distributions (max error 1.2e-7), mean
  reduced-game exploitability **0.042 chips**, max 0.081.
- Lookup is microseconds; table is far below the 50 MB cap.
- Full-street bot: **−92.5 ± 12.0 bb/100 vs `frontier`** (300 × 2).
- Verdict: size/lookup/convergence pass; full-game strength fails badly.
  Archived.

### P4 — integration

- `frontier_cfr` and `frontier_solver` both pass `upstream/check_bot.py`.
- Clock-safe: max 0.4–2.5 s of 180 s, <5 ms response, <0.73 s startup.
- Neither beats `frontier`; keep the shipped bots unchanged.
- Verdict: **head-to-head gate failed; archived.**

### P12 — larger-policy self-play pilot

- 12 → 64 → 64 → 4 residual, clipped PPO, league of house bots + `frontier`
  + `exp_rng_gated2`, greedy validation.
- 5 iterations, 100k training hands, 80k validation hands, 8 workers,
  3 min 12 s.
- Greedy validation bb/100:

| Iter | Mean | vs `frontier` |
|---:|---:|---:|
| 0 (baseline) | 53.9 | **+5.2** |
| 1 | 43.4 | −23.2 |
| 2 | 53.5 | −4.1 |
| 3 | 50.7 | −21.2 |
| 4 (selected) | **66.6** | **−3.1** |
| 5 | 60.1 | −4.6 |

- Mean improves on house bots, but the **`frontier` matchup is flat/slightly
  negative**. The selected checkpoint does not beat the current bot.
- Verdict: closed as **not planned**; export stays in
  `runs/selfplay-wide/export/frontier` and is not shipped.

### P0 — solver validation (kept)

- Kuhn: value −0.05569 vs target −0.05556; exploitability 0.00162.
- Toy river: value −0.05696; exploitability 0.00606.
- `tests/test_cfr.py` covers value, exploitability, best response.

---

## 3. What was built

### Solver package (`solver/`, offline only)

| File | Purpose |
|---|---|
| `solver/tree.py` | Explicit tree + shared infoset registry. |
| `solver/cfr.py` | CPU alternating CFR+ with chance; exact best response by pure-strategy enumeration. |
| `solver/kuhn.py`, `solver/river.py` | P0 validation games. |
| `solver/public_tree.py` | Public decision/fold/showdown/chance tree; shared payoff matrices; device transfer. |
| `solver/gpu_cfr.py` | Vectorized public-tree CFR+ on CPU/CUDA; per-class regrets and average strategy; exact per-class best response. |
| `solver/public_games.py` | Toy river, synthetic tree, real 1,081-combo river board. |
| `solver/benchmark_gpu.py` | CPU/CUDA throughput and memory projections. |
| `solver/preflop.py` | 169-class preflop game, Monte Carlo equity, chart export, runtime classifier. |
| `solver/buckets.py` | `eval7`/k-means card buckets, percentile mapping, board strength samples. |
| `solver/street_game.py` | One betting street with bucket-aggregated showdown or next-street continuation. |
| `solver/river_subgame.py` | River CLI using `StreetGame` with showdown terminals. |
| `solver/blueprint.py` | Street-wise blueprint builder/exporter (texture/pot/context/position). |
| `solver/report_blueprint.py` | Table summary and convergence report. |
| `solver/subgame_eval.py` | Covered-spot comparison with a frontier-like bucket policy. |
| `solver/policy_key.py` | Shared texture/context/pot keys. |

Artifacts in `solver/data/`:

- `preflop_equity.npz` — 169×169 Monte Carlo all-in equity.
- `preflop_chart.npz` — 169-class average strategy, 34 KB.
- `blueprint.npz` — 900-row street-wise table, 123 KB.
- `buckets/` — cache, ignored by git; rebuilds automatically.

### Experiment bots (not submission candidates)

| Folder | What it does |
|---|---|
| `bots/frontier_preflop` | P1 chart + `frontier` fallback. |
| `bots/frontier_preflop_greedy` | Same chart, greedy action choice. |
| `bots/frontier_preflop_premium` | Greedy chart + premium-hand raise calibration. |
| `bots/frontier_solver` | P1 chart + river-only blueprint + `frontier` on flop/turn. |
| `bots/frontier_cfr` | P1 chart + all-street blueprint + `frontier` fallback. |

All are standalone bot folders with their own `skeleton/`, `clock_budget.py`,
`policy.py`, `initial.npz`, etc. They pass `check_bot`; they are archived.

### Self-play tooling (`pretraining.py`)

- `--hidden 64 --depth 2` builds a 12 → 64 → 64 → 4 residual correction.
- `model.json` in a staged/exported bot makes its `Player` build the matching
  network before loading `pretrained.pt`.
- `WiderResidualPolicy`, `MODEL_PATCH`, `stage_bot(hidden, depth)`,
  `export_bot(model_config=...)`.
- Existing PPO pipeline: clipped PPO, frozen linear anchor, disjoint deal
  seeds, greedy validation, checkpoint selection, telemetry.
- `tests/test_pretraining.py` covers the wider checkpoint export/load.

---

## 4. Why the CFR bots failed (diagnosis)

This is the most important section for planning.

1. **Uniform postflop ranges.** The street solver uses uniform ranges over all
   unseen combos. In a real hand the opponent's range is much narrower and
   shaped by the preflop line. The resulting blueprint is over-aggressive:
   e.g. on a two-tone flop root, the weakest strength bucket bets 33 % pot 57 %
   of the time and the strongest bucket jams 99 %. That is not a sensible
   policy against `frontier`'s range.
2. **No preflop-line conditioning.** The blueprint key is
   `(street, texture, pot, context, position)`; it does not include the
   preflop action (open/call/3-bet/limp) or a range-width dimension. The same
   flop strategy is used after a limp and after a 3-bet.
3. **Continuation approximation.** Flop and turn games end in a hand-quality
   weighted next-street value, not a solved turn/river subgame. The model
   ignores draws, future betting, and range shifts. P1 uses the same idea for
   the flop; its neutral result is consistent with the approximation being
   too crude to add EV.
4. **Texture transfer is coarse.** Six textures, with a priority order that
   maps every 5-card board to paired/monotone/two-tone (because 5 cards over
   4 suits always have a duplicate suit). The "connected/high/low" river
   entries are effectively unused, and two-tone covers very different boards.
5. **Runtime bucket transfer.** The bot maps the live hand to a strength
   percentile on its own board. Exact agreement with the live bucket table is
   ~64–65 % on the sampled boards (mean absolute error 0.4–0.8 buckets), better
   than fixed centroids (13–25 %) but still approximate.
6. **Preflop chart is neutral.** The chart's abstract opens (2.5/3.5 BB),
   limp-raise (6 BB), 3-bet (9 BB) and jam do not match `frontier`'s sizing,
   and the continuation model under-values initiative/draws. AA sometimes
   limps. Greedy and premium-raise calibrations did not reach +10.
7. **Evaluation noise is large.** Several 300 × 2 probes looked promising and
   reversed at 1,500 × 4 (e.g. `frontier_solver` −3.0 ± 21.8 → −13.8 ± 5.2).
   Always confirm with at least 1,500-hands × 4 seeds and paired duplicate
   deals.
8. **The full tree is not solved.** A simultaneous four-street tree was
   deliberately avoided; the Python traversal is too slow and the chance /
   bucket-transition layer was not implemented. The blueprint is a
   street-wise decomposition, not a full blueprint.

The shipped `frontier` is a strong heuristic for this field. Beating it
head-to-head is the real bar, not beating house bots.

---

## 5. High-value next directions (ranked)

### A. Range-conditioned postflop solver (highest expected value)

Build postflop ranges from the preflop line, then solve turn/river subgames
with those ranges. This directly attacks the main failure mode.

- Define a small set of preflop range profiles, e.g.:
  - SB open → BB call;
  - SB open → BB 3-bet → SB call;
  - SB limp → BB raise → SB call;
  - SB 3-bet → BB call;
  - blind vs blind limped.
- Represent each profile as combo weights over the 1,326 combos (or 169
  classes expanded by suits). A simple starting point: top-x % by the existing
  `preflop_strength.json` (`bots/exp_rng_gated2`) with different widths for
  opener/caller/3-bettor.
- Solve turn/river subgames on representative boards for each profile; bucket
  both ranges and export `(profile, street, texture, pot, context, position)`
  strategies.
- Integrate in a new `frontier_range_solver` experiment. Measure:
  - covered-spot EV vs the current policy;
  - full-game head-to-head at 1,500 × 4;
  - fallback rate.
- Start with the river only: it is the cheapest place to prove the transfer
  works. If a range-conditioned river bot does not beat `frontier`, the
  full-street version probably will not either.

### B. Turn/river subgame with exact board at runtime (bounded)

The bucket table build is only **3–11 ms** on this CPU. A tiny on-the-fly
solver is still too slow (Python CFR ≈ 2.4 s for 2,000 iterations at 1,081
combos), but a **precomputed library of common river boards** plus a
texture/percentile fallback is feasible.

- Precompute exact river solutions for a curated board library (e.g. 50–200
  boards spanning textures and common lines) and ship a compact table.
- Runtime: exact board match → exact strategy; otherwise range/texture
  transfer with a documented fallback.
- Measure covered-spot and full-game separately; do not let a high fallback
  rate hide a bad covered strategy.

### C. Compiled / batched full-tree solver

If the goal is a real 200 BB blueprint, the Python traversal is the blocker.

- Write a C++/Rust extension (or Numba/CUDA) over a flattened public tree with
  arrays: regrets, strategy sums, reaches, terminal matrices, chance
  transitions.
- Target ≤ 1e6 infosets, 10–20 card buckets, 5 pot/SPR buckets, 5–6 actions.
- Use `solver/gpu_cfr.py` as the correctness reference; validate against Kuhn
  and the toy river.
- Add chance transitions for board runouts (public card buckets) — the current
  `StreetGame` is single-street and has no cross-street transition matrices.
- Estimate memory: 1e6 infosets × 20 buckets × 6 actions × 4 bytes × 2 tensors
  ≈ 0.96 GB; fits the 5090. 1e7 × 50 buckets ≈ 24 GB; near the limit.
- Do a reduced-tree convergence check before the full run (3 streets, shallow
  stacks).

### D. Deep CFR / larger self-play policy (fix the P12 pitfalls)

P12's larger residual improved house-bot mean but not the `frontier` matchup.
Reasons to test next:

- Train from scratch or with a much larger residual; the 64→64 correction may
  be too constrained by the frozen linear baseline.
- Use a proper league: `frontier` snapshots, exploiter bots, house bots, and
  self-play snapshots, with sampling weights. The current P12 uses fixed
  `bots/` opponents only.
- Keep greedy validation and paired seeds; the current pipeline already does.
- Scale to 2–5M hands; the 100k pilot is only a trend check.
- Consider action abstraction / legal-action masking consistency; the policy
  still outputs 4 classes.
- Consider opponent modeling / range features; the 12 features are
  equity-based and do not encode the preflop line or opponent range.

### E. Improve the preflop chart

- Replace the analytic flop continuation with **rollouts** of `frontier` /
  `exp_rng_gated2` on sampled flops, for each `(hand class, position, pot,
  initiative)`; fit a matrix or a small model. This directly addresses P1's
  main approximation.
- Make the equity matrix blocker-aware (card removal between the two classes).
- Test pure/greedy vs mixed deployment by hand class, not globally; e.g.
  always raise premium pairs, mix only marginal hands.
- Match the abstraction to the field: `frontier` opens to ~4–6, not exactly
  5/7; add a classifier for nearby sizes (the current one already does some of
  this).
- Gate: ≥ +10 bb/100 vs `frontier` at 1,500 × 4, no new losing matchup.

### F. Exploit `frontier` directly

`frontier` is a fixed, known policy. A best-response/exploiter may be easier
than a general equilibrium.

- Model its preflop ranges and postflop thresholds (the code is in
  `bots/frontier/player.py`).
- Build a CFR best response against that model in key subgames (river
  bluff-catching, turn barrel, preflop 3-bet pots).
- Validate in the real engine; a targeted exploiter can beat a fixed bot even
  if it is not a strong general policy.
- Risk: it may overfit `frontier` and lose to the house bots; keep the
  fallback and validate the full suite.

### G. Portfolio / mixture bot

Instead of one policy, ship a small mixture of the current `frontier` and a
specialist (e.g. river solver) with a gate:

- Use the specialist only when its confidence/coverage is high.
- Fallback to `frontier` otherwise.
- Measure the fallback rate and the covered-spot EV; do not ship if the
  specialist's covered spots are not clearly positive.

---

## 6. Evaluation protocol (do not skip)

Use `arena.py` / `bench.py` with real engine games.

```sh
# screening only (fast, noisy)
python arena.py --bots <new> frontier --hands 300 --repeats 2 --workers 8 \
  --seed screen-1 --out /tmp/screen

# confirmation (the real bar)
python arena.py --bots <new> frontier frontier_numpy monte_carlo rule_book \
  calling_station mc_tight3 exp_rng_gated2 frontier_frozen \
  --hands 1500 --repeats 4 --workers 12 --seed held-out-1 --out results/<name>
```

- Positive bb/100 = the first bot wins. `arena.py` swaps seats and uses paired
  duplicate deals.
- Use **seed-level standard errors**, not hand-level.
- Small probes (300 × 2) are for screening only; they reversed a P2 result.
- Keep the final seed namespace disjoint from tuning (`held-out-1`,
  `finalbuild`).
- Check `summary.json["all_valid"]`; invalid runs must not be trusted.
- Clock/startup: `max_clock_used` should be well under 18 s (10 % of 180 s);
  max response under 10 s; startup under 2 s.
- Run `python upstream/check_bot.py bots/<name>` before any shipping claim.
- `pytest -q`, `ruff check .`, `ruff format --check .` must pass.

### Known opponent behavior

- `calling_station`: never folds; huge bb/100 for any value bettor.
- `rule_book`: high-card/pair rules; `frontier` beats it by ~+150.
- `monte_carlo`: strongest house bot; `frontier` ~+67.
- `mc_tight3`: ultra-tight; `frontier` ~+1.6 after the ultra-tight branch.
  This is the main vulnerability to watch.
- `frontier_numpy`: same policy with online updates; parity.
- `frontier_frozen`: sampled ablation; `frontier` beats it by ~+43.

---

## 7. Repository map

```
bots/frontier/              shipped primary policy (PyTorch, 12→4 linear)
bots/frontier_numpy/        shipped NumPy fallback + online SGD
bots/frontier_frozen/       shipped sampled-action ablation
bots/frontier_preflop*/     P1 experiments
bots/frontier_solver/       P2 river-only experiment
bots/frontier_cfr/          P3/P4 all-street experiment
bots/OPPONENTS.md           opponent suite + new experiment record
docs/cfr.md                 full CFR design, results, gates
docs/gpu.md                 hardware, GPU CFR benchmarks, blueprint notes
docs/selfplay.md            P12 larger-policy pilot and results
docs/results.md             consolidated results, including CFR section
solver/                     offline solver package (not imported by bots)
solver/data/                preflop equity/chart, blueprint (buckets ignored)
tests/                      solver, bot, blueprint, pretraining tests
arena.py, bench.py          real-engine duplicate-match harness
pretraining.py              PPO / larger-policy self-play pipeline
validation.json             machine-readable validation record
```

Important shipped-bot invariants:

- Do not edit `bots/frontier/skeleton/` or any `skeleton/`.
- Preserve single-thread environment variables and `torch.set_num_threads(1)`.
- No runtime writes/network/threads; no background learning outside callbacks.
- `bots/frontier` stays greedy; `frontier_frozen` is the sampled ablation.
- If a new bot wins, it needs a separate shipping gate and its own folder;
  do not overwrite the shipped bots.

---

## 8. Useful commands

```sh
# setup
python3.12 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cu132  # as available

# tests / lint
pytest tests -q
ruff check . && ruff format --check .

# solver validation
python -m solver.preflop --iterations 20000 --equity-samples 800
python -m solver.river_subgame --board Kh Qh 7c 2s 3d --iterations 20000
python -m solver.subgame_eval --iterations 3000
python -m solver.blueprint
python -m solver.report_blueprint

# GPU CFR benchmark
python -m solver.benchmark_gpu --device cuda

# P12 larger-policy pilot
python pretraining.py --hidden 64 --depth 2 \
  --opponents monte_carlo rule_book calling_station frontier exp_rng_gated2 \
  --eval-opponents frontier monte_carlo rule_book mc_tight3 \
  --hands 2000 --blocks-per-opponent 1 --iterations 5 \
  --eval-hands 1000 --eval-blocks 2 --workers 8 \
  --out runs/selfplay-wide --seed 101

# official check
python upstream/check_bot.py bots/frontier_cfr --hands 50
```

The P1/P3 chart and blueprint are deterministic given the fixed equity
artifact and solver order. Rebuilding the preflop chart takes ~13 s; the full
blueprint takes ~6.5 min on this machine.

---

## 9. Open questions worth answering first

1. Does conditioning the postflop ranges on the preflop line turn the
   river-only bot from −13.8 to positive vs `frontier`? If not, the uniform
   range is not the only problem.
2. How much of P1's neutral result is the analytic continuation vs the
   abstraction? Replace the continuation with rollouts and re-run the
   1,500 × 4 head-to-head.
3. Is the full blueprint's failure mostly flop/turn aggression? Inspect action
   frequencies by bucket/context and compare with the frontier policy; a
   simple clamp/fallback on extreme strategies may recover most of the loss.
4. Can a compiled 1e6-infoset solve be validated against the existing
   `solver/gpu_cfr.py` on small games, then scaled to a 3-street reduced tree?
5. What is the actual head-to-head variance? Use 3,000 × 5 for the final
   candidate; 1,500 × 4 is the minimum.

---

## 10. Bottom line

The CFR/self-play track produced a validated solver toolkit, a converged
river subgame solver, a compact street-wise blueprint, and a working
larger-policy PPO path. None of the resulting bots beat the shipped
`frontier` head-to-head, so the shipped bots were intentionally left
unchanged. The most promising route is **range-conditioned postflop solving**
(river first), followed by a compiled full-tree solver if the range-conditioned
subgames show a real edge.
