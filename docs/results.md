# Frontier bot: what it does and how every variant performed

This is the consolidated record of the bot work: the shipped policy, the
measured progression, and every experiment that was tried (successful or not).
Raw per-variant numbers are also summarized in `validation.json`; runnable
copies of the variants live in `bots/exp_*` and are described in
`bots/EXPERIMENTS.md`.

## 1. Current status

Three bots ship; all pass `upstream/check_bot.py` and are rules-compliant.

| Bot | Runtime | Role |
|---|---|---|
| `frontier` | PyTorch (approved; single-threaded inference only) | Primary submission |
| `frontier_numpy` | NumPy + eval7 | Default-library fallback, at parity with `frontier` |
| `frontier_frozen` | PyTorch | Ablation: same weights and branches, sampled actions instead of greedy |

Final snapshot (1,000-hand duplicate matches × 3 seeds, seed `finalbuild`;
bb/100 with seed-level standard error; positive = the bot wins):

| Bot | vs `monte_carlo` | vs `rule_book` | vs `calling_station` | vs `mc_tight3` | Record |
|---|---|---|---|---|---|
| `frontier` | **+67.0 ± 22.9** | **+150.0 ± 15.8** | **+1557.7 ± 64.1** | **+1.6 ± 8.9** | 5–1 |
| `frontier_numpy` | +76.7 ± 14.2 | +108.3 ± 43.1 | +1628.6 ± 48.6 | −4.2 ± 6.9 | 5–1 |
| `frontier_frozen` | +21.8 ± 31.9 | +49.9 ± 14.6 | +1559.4 ± 16.8 | −24.6 ± 9.4 | 3–3 |

`frontier` vs `frontier_frozen`: **+42.8 ± 10.1** (greedy beats sampling).
`frontier` vs `frontier_numpy`: −6.8 ± 8.9 — statistical parity.
Against `fold`: +29.7 ± 0.2 (previous seed set; that matchup is unaffected by
the opponent branches).

### Build history

| Commit | Change | Effect |
|---|---|---|
| `8f619c5` | cleanup, baseline | — |
| `b518a24` | greedy actions, no residual checkpoint | +58…+65 vs sampling; +42.9 vs the trained checkpoint |
| `b343bf5` | postflop raise penalty −2.0 | +77.3 vs uncalibrated |
| `6d208b8` | passive-opponent branch | +193 vs `calling_station` |
| `65db5c3` | 2× value sizing vs passives | +1114 vs `calling_station` |
| `e979f28` | ultra-tight branch | `mc_tight3` −53…−83 → −2…−12 |
| `1254cda` | fit-or-fold branch | `rule_book` +31…+43 |
| `855c83c` | refactor, docs, parity tests | behaviour-identical (0 mismatches / 480 decisions) |

## 2. How the bot works

### Inputs

`bots/frontier/policy.py` exposes one 12-value feature vector per decision:

| # | Feature | Meaning |
|---|---|---|
| 0 | `equity` | Monte Carlo showdown equity (160 samples, ≤3 ms budget) |
| 1 | `street / 5` | 0 = preflop, 0.6 flop, 0.8 turn, 1.0 river |
| 2 | `seat` | 0 = button/small blind, 1 = big blind |
| 3 | `pot / 800` | pot relative to the 400-chip starting stacks |
| 4 | `cost / 400` | chips needed to call, normalised |
| 5 | `stack / 400` | our remaining stack |
| 6 | `cost / (pot + cost)` | pot odds |
| 7 | `fold_rate` | opponent folds to our bets: `(folds+3)/(bets+10)` |
| 8 | `aggression` | fraction of our decisions where we faced a bet |
| 9 | `equity²` | non-linear equity |
| 10 | `1` | bias |
| 11 | `cost > 2` | facing-bet flag |

Equity is estimated by dealing random run-outs with `eval7` against a uniform
random opponent hand. No opponent hole cards or deck information are used.

### Policy and deployment

- A 12 → 4 linear layer (`initial.npz`) produces logits for four action classes:
  **fold**, **check/call**, **raise ~half pot**, **raise ~pot**.
- Deployment takes the **highest-probability legal action** (greedy). The
  optional 12 → 6 → 4 residual correction (`pretrained.pt`) is supported but
  **not shipped** — see below.
- Illegal classes are masked; raise-to amounts are clamped to
  `round_state.raise_bounds()`.

### Four opponent regimes (hand-calibrated on top of the learned logits)

| Regime | Detection | Effect |
|---|---|---|
| **Station** | bet rate ≤ 0.04 **and** fold rate ≤ 0.35 | no penalty; **2× value-bet sizes** |
| **Ultra-tight** | fold rate > 0.78 **and** bet rate < 0.10 | +3 raise logits when checked to; preflop +1; equity × 0.70 when facing a bet |
| **Fit-or-fold** | fold rate < 0.60, bet rate > 0.22, ≥80 decisions, ≥15 bets | penalty −0.5 instead of −2.0 |
| **Default** | everything else | penalty −2.0 on both raise logits, postflop |

The detection thresholds come from measured opponent statistics:
`calling_station`/`fold` bet 0.00 of the time, `monte_carlo` 0.06–0.21,
`rule_book` 0.24; fold-to-bet rates are ~0.05 for stations, 0.55 for
`rule_book`, 0.66–0.73 for `monte_carlo` and 0.83–0.88 for `mc_tight3`.

### Clock and safety

- BLAS/OpenMP thread counts set to 1 before imports; `torch.set_num_threads(1)`;
  inference inside `torch.no_grad`.
- No in-game training, no threads, no timers, no file writes, no network.
- `ClockBudget`: keeps 10 s of the 180 s game clock in reserve, hands out
  deadline-bounded callbacks (≤25 ms), and never replenishes from a stale
  server clock. Measured use: ~3.6 s / 180 s, max response <10 ms.

### NumPy fallback

`frontier_numpy` uses the same weights and deployment logic in pure NumPy,
plus a small online SGD update at hand end (≤8 decisions, stopped when the
clock is tight). It reaches parity with the PyTorch bot.

## 3. Measured progression

| Step | Comparison | Result (bb/100) |
|---|---|---|
| Original shipped bot (sampling + residual) | vs `monte_carlo` | **−63.8 ± 13.4** (−108.4 ± 16.7 in another seed set) |
| Greedy deployment instead of sampling | greedy vs sampling, same checkpoint | **+64.5 ± 36.4** and **+51.0 ± 18.1** |
| Drop the residual checkpoint | untrained baseline vs shipped checkpoint, both greedy | **+42.9 ± 10.1** |
| Postflop raise calibration −2.0 | calibrated vs uncalibrated greedy | **+77.3 ± 4.2** |
| Passive-opponent switch | switch vs fixed calibration | **+3.8 ± 2.6** head-to-head; **+193** vs `calling_station` |
| Passive value sizing 2× | 2× vs 1× (passive branch only) | **+1114** vs `calling_station` |
| Ultra-tight branch | `mc_tight3` vs pre-fix frontier | **−53…−83 → −2…−12** |
| Fit-or-fold branch | vs `rule_book` | **+31…+43** (e.g. +150 vs +114) |
| Overall | calibrated bot vs original shipped bot | **+95.1 ± 17.5** |

## 4. Every experiment

Comparisons are against the control used in that experiment; the control is
named in each row. All are duplicate-match bb/100 with seed-level SE.

### 4.1 Deployment

| Bot | What it does | Result |
|---|---|---|
| `exp_old_frontier` | Original: sampled actions + residual checkpoint | vs `monte_carlo` −63.8 ± 13.4 |
| `exp_argmax` | Same checkpoint, greedy | +64.5 ± 36.4 / +51.0 ± 18.1 vs sampling; +28.3 ± 8.0 vs `monte_carlo` |
| `exp_argmax_lowtemp` | Temperature-8 sampling | Between sampling and greedy |
| `exp_precise` | 1,000 equity samples instead of 160 | +8.6 ± 12.6 vs 160 samples (not significant) |

### 4.2 Residual training and distillation

| Bot | What it does | Result |
|---|---|---|
| `exp_distill_lin` | Teacher distillation on 56k real-state features, linear | −18.1 ± 19.0 vs `frontier` |
| `exp_distill_res` | Same data, residual MLP | `frontier` better by 22.9 ± 16.2 |
| `exp_ck0000` … `exp_ck0020` | PPO checkpoints from `runs/frontier-v1`, greedy | Untrained `ck0000` beat `ck0012` by 41.7 ± 19.7 and `monte_carlo` by 41.9; trained checkpoints ranged −50 … +5 vs `monte_carlo` |
| `exp_t0000` … `exp_tbest` | Greedy-validated PPO run | Untrained checkpoint best again (`t0000` +39.4 vs `monte_carlo`; `tbest` +23.6) |

### 4.3 Raise calibration

| Bot | Postflop raise bias | Result |
|---|---|---|
| `exp_bias_m025` / `m05` / `m10` | −0.25 / −0.5 / −1.0 | +50.3 / +41.3 / +50.7 vs uncalibrated |
| `exp_bias_m15` / `m20` / `m225` / `m25` / `m30` | −1.5 / −2.0 / −2.25 / −2.5 / −3.0 | Monotone improvement to −2.0; −2.0…−2.5 within noise (≤5), −3.0 slightly worse |
| `exp_bias_m50` / `m100` | −5.0 / −10.0 | Worse by 26.8 / 31.8 vs −2.0 (too passive) |
| `exp_bias_p05` | +0.5 | Worse by 58.2 vs −2.0 |
| `exp_cond_facing` | −2.5 only when facing a bet | +28.3 vs uncalibrated, but −86.8 vs −2.0 |
| `exp_cond_raised` | −2.5 only when re-raising | +5.6 vs uncalibrated |
| `exp_cond_postflop` | −2.5 postflop (≈ fixed) | +59.2 vs uncalibrated |
| `exp_cond_facing_plus` | −2.5 facing, +0.5 checked | +33.0 vs uncalibrated |
| `exp_eqgate` | −2.5 only when equity < 0.5 | Worse by 86.8 vs −2.0 |
| `exp_eqgate2` | +0.5 if equity > 0.6 else −2.5 | Worse by 118.4 |
| `exp_adapt` | Bias scaled by observed aggression | Worse by 50.8 |
| `exp_river3` | −2 flop/turn, −3 river | Worse by 3.3 |
| `exp_b_flop` / `b_turn` / `b_river` / `b_flopturn` | Penalty on only those streets | Worse by 79.3 / 84.0 / 35.0 / 84.7 vs all streets |

### 4.4 Other deployment knobs

| Bot | What it does | Result |
|---|---|---|
| `exp_size_small` / `size_large` / `size_xl` | Bet sizes 0.33/0.75, 0.75/1.5, 1.0/2.0 | Neutral (±5) |
| `exp_smallsize` | −2.0 plus small sizes | Neutral (−3.2) |
| `exp_call05` / `fold05` | +0.5 to call / fold postflop | Neutral |
| `exp_pre_m05` / `pre_p05` | ±0.5 preflop raise bias | Neutral / 9.8 worse |
| `exp_pf45` / `pf50` | Fold preflop facing a bet when equity < 0.45/0.50 | +6.2 head-to-head (45) but −36 vs `monte_carlo`; mixed |
| `exp_switch04` | Passive switch at 0.04 (**shipped**) | +2.8/+7.1 vs fixed; +193 vs `calling_station`; 5–0 |
| `exp_switch06` | Passive switch at 0.06 | Worse by 26.1 vs fixed |
| `exp_detect15` / `detect25` | −0.5 instead of 0 when passive | Better vs MC/passives but lost head-to-head to `−2.0` (+64.9 / +48.5) |
| `exp_passive_size15` / `20` / `30` / `50` | Passive branch with 1.5× / 2× / 3× / 5× sizes | vs `calling_station` +908 / +1455 / +2185 / +2611; 2× shipped (3×/5× overfit a pure station) |

### 4.5 EV / range policy (alternative architecture)

| Bot | What it does | Result |
|---|---|---|
| `exp_ev` | Equity vs narrowing ranges, board-connected calling range, EV over fold/call/bet sizes, measured fold table | vs `monte_carlo` −18.7 ± 12.2; vs `rule_book` +49.8; vs `calling_station` +763.0; lost to the learned policy by 58.6 |
| `exp_ev_passive` | `exp_ev` with postflop raises disabled | Worse |
| `exp_ev_value` | `exp_ev` raising only with strong equity | Worse |

### 4.6 Anti-tight, fit-or-fold and preflop experiments

| Bot | What it does | Result |
|---|---|---|
| `exp_fix_eq` / `exp_fix_both` | Discount equity when a rarely-betting opponent bets | Cut the tight-bot loss from ~−73 to ~−18; best pre-ultra fix |
| `exp_fix_bluff` | More aggression against high-folding opponents | Worse (over-bluffed into strong calls) |
| `exp_fix_station_eq` | Station check + equity discount | ~−18 vs tight, +76 vs `monte_carlo` |
| `exp_ultra2` / `ultra3` | Steal/bluff vs ultra-tight + equity 0.80 | `ultra3` at parity vs tight, +67 vs MC (shipped family) |
| `exp_u_disc70` | Ultra equity discount 0.70 | −7.9 vs tight, +89 vs MC (shipped value) |
| `exp_bluff_p2_pre` | +2 bluff bias and preflop +1 | Best vs tight (−2.9) but −47 vs MC; rejected |
| `exp_mid05` / `mid10` / `mid15` | Fit-or-fold branch with −0.5 / −1.0 / −1.5 | −0.5 best; shipped |
| `exp_mid05_ev` / `mid10_ev` | Mid branch with an evidence gate | `mid05_ev` shipped: +31…+43 vs `rule_book`, neutral elsewhere |
| `exp_pre_fold` / `pre_fold2` / `pre_fold_ultra` | Fold more when a rare-raiser raises preflop | Hurt vs tight bots (−28 vs −2); rejected |

### 4.7 NumPy deployment

| Bot | What it does | Result |
|---|---|---|
| `exp_n_greedy` | Greedy NumPy, no calibration | Better than sampling; learning helps (+32.1 vs no-learn) |
| `exp_n_greedy_bias` | Greedy + −2.0 + SGD (**shipped**) | +113.0 ± 10.2 vs the old NumPy bot; −4.1 ± 7.1 vs `frontier` (parity) |
| `exp_n_greedy_bias_nolearn` | Same without SGD | Slightly worse |

## 5. Methodology and noise

- **Duplicate matches**: each repeat plays two 3,000-hand (or shorter) games
  with identical deals and swapped seats; chips are summed. This cancels most
  card luck. `bb/100 = net_chips / (2 × hands) × 50`.
- **Uncertainty**: standard errors are computed across independent repeat
  seeds, not across hands. `monte_carlo` and `rule_book` are stochastic, so
  their matchups carry SEs of 5–40 bb/100; `fold` and `calling_station` are
  nearly deterministic (SE < 1).
- **Sample sizes**: exploratory sweeps used 1,000–1,500 hands × 3–5 seeds;
  final snapshots used 1,000 hands × 3 seeds (`finalbuild`) and branch
  validations used 1,500 hands × 4 seeds. Differences below ~10 bb/100 are
  usually not resolvable, except in low-variance matchups.
- **Sources**: evaluation outputs are summarized in `validation.json`; the
  per-run directories were scratch data. `bots/exp_*` lets every variant be
  re-run with `arena.py`.

## 6. What did not work, and why

- **PPO residual training** consistently produced checkpoints that played
  *worse* greedily than the untrained teacher imitation. Training optimizes the
  sampled policy; its mode (what deployment plays) drifted away from good play.
- **Teacher distillation** (95% agreement on real states vs 88% for the shipped
  weights) did not translate into strength: the teacher is not optimal, and the
  synthetic-feature training happened to learn better decision boundaries.
- **Adaptive/conditional raise gating** (equity, aggression, per-street) all
  lost to the single fixed postflop penalty. The policy's failure mode was
  uniform over-raising, not a specific spot.
- **Small preflop/turn adjustments** were inside the noise.

## 7. Opponent robustness suite

A dedicated opponent suite (`bots/OPPONENTS.md`) was built to look for
exploits: eleven hand-written archetypes (TAG, LAG, nit, trapper, river
trapper, overbetter, small-ball, maniac, wide 3-bettor, balanced, adaptive) and
fourteen parameterised Monte-Carlo variants. The archetypes are weaker than the
house bot (they lose 175–490 bb/100 to `monte_carlo`); the Monte-Carlo variants
are competitive, and several beat `monte_carlo` by +100 bb/100 or more.

Every opponent lost to `frontier` except one class:

- **`mc_tight3`** — ultra-tight (plays only ~5% of hands), large value bets,
  folds most bets — beat the pre-fix `frontier` by **53–83 bb/100**.
  Why: the passive branch treated any rarely-betting opponent as a calling
  station and doubled value-bet sizes into a range of monsters, while calling
  those bets with equity estimated against a random hand.
- Probe data separated the regimes: `mc_tight3` folds 83–88% of bets and bets
  only 2–3% of the time; `monte_carlo` folds 66–73% and bets 20%;
  `calling_station` folds ~0% and bets 0%.
- The shipped bot now has an **ultra-tight regime** (fold rate > 0.78 and bet
  rate < 0.10): steal/bluff when checked to, and discount equity by 0.70 when
  facing their bets. The station branch additionally requires a low fold rate.
- Result: `frontier` vs `mc_tight3` is now **−2…−12 bb/100** (down from
  53–83), and the final build snapshot measured **+1.6 ± 8.9** — parity — with
  no measurable change vs `monte_carlo` (+63…+81), `calling_station` or `fold`.

A fourth branch targets **fit-or-fold opponents** (fold rate < 0.60, bet rate
> 0.22, after at least 80 decisions): the postflop penalty relaxes to −0.5.
This is worth **+31…+43 bb/100 vs `rule_book`** and is neutral elsewhere
(±5 vs `monte_carlo`, unchanged vs the tight bots).

## 8. Range-aware equity experiment (attempted, not shipped)

Issues #1–#3 implemented and evaluated a range-aware equity model:

- a 169-class preflop equity-vs-random table expanded to 1,326 combos;
- opponent preflop range inference from their line, observed raise frequency
  and a VPIP/continuation width, with board-connect filtering on postflop
  raises;
- a blended equity feature `(1-w)·uniform + w·range`, with per-spot `w`.

Head-to-head vs the pre-range control (1,500-hand duplicate matches × 4 seeds):

| Variant | Result |
|---|---|
| preflop-only, `w = 0.75` | **+9.8 ± 4.3** |
| preflop-only, `w = 1.0` | +7.2 ± 5.6 |
| preflop-only, `w = 0.5` | −2.6 ± 8.1 |
| full model (0.5/0.6/0.2 + board filter) | −7.3 ± 6.5 |
| softer board filter | −2.2 ± 2.0 |

Field (paired, 1,000-hand × 3 seeds): the range builds gained vs the tight
bots (`mc_tight3` ≈ +19 vs +5…+12 for the control) but regressed vs `rule_book`
(+82…+124 vs +148…+217) and `calling_station` (+1304…+1404 vs +1441…+1593).
VPIP/continuation-aware range widths did not remove those regressions.

Decision for the plain blend: **not shipped.** The full model fails the Phase 1
gate: the linear policy's thresholds are calibrated to uniform-random equity,
and reshaping that input requires retraining, not a blend.

### Gated preflop pilot (passed)

Applying the preflop-only range (`w = 0.75`) only when the opponent's preflop
continuation width is ≤ 0.4 — i.e. they fold to our raises — and leaving loose
callers on uniform equity changed the picture (paired, 1,000 × 3):

| Matchup | Pre-range control | Gated range |
|---|---|---|
| head-to-head vs control | — | **+10.7 ± 5.6** |
| vs `monte_carlo` | +85.0 | +84.9 |
| vs `rule_book` | +145.8 | +131.9 |
| vs `calling_station` | +1497.3 | +1477.5 |
| vs `mc_tight3` | −4.9 | **+0.3 ± 0.1** |

The gated variant is a net gain with no significant house-bot regression, so
issue #6 (Phase 3B: retrain the linear layer with range-aware equity) was
pursued. The variant lives in `bots/exp_rng_gated2`.

### Phase 3B: retraining result (failed)

- Collected **55,849 decisions** from 18,000 hands (six opponents) with the
  gated range-enabled bot; labelled with the teacher computed on the
  range-aware equity.
- Teacher agreement: **94.9%** for the retrained layer vs **88.8%** for the old
  weights.
- Head-to-head: **−37.7 ± 2.9** vs the pre-range control and **−40.0 ± 4.5** vs
  the gated blend.
- Field: `monte_carlo` +39.5 vs +59.2 control; `rule_book` +181.5 vs +212.2;
  `calling_station` +1238.7 vs +1442.7; `mc_tight3` −40.7 vs −29.6;
  `mc_tight2_3bet` −36.1 vs −8.6.

Decision: **not shipped.** Better teacher agreement did not translate into
strength (the same lesson as the earlier distillation). The gated preflop pilot
`exp_rng_gated2` remains the best range variant (+10.7 vs the control) and is
retained as a candidate; the shipped bots stay on the pre-range build.

## 9. Limitations and next steps

- Everything is tuned against the house bots; the tournament opponents are
  other teams. The passive branch and the −2.0 penalty are the most
  overfitting-prone choices. The passive branch only fires on opponents that
  literally almost never bet.
- The bot is a single deterministic strategy; a strong team could exploit its
  fixed thresholds over 3,000 hands.
- The next meaningful step is architectural, not more threshold tuning: a
  precomputed CFR-style blueprint or self-play training with a strength-based
  (greedy) objective, plus richer features (range-aware equity, SPR, board
  texture).

## 5. CFR / self-play experiments (November 2026)

The CFR track built an offline solver toolkit and three experiment bots.  None
replaced the shipped `frontier`; the detailed design and gates are in
[docs/cfr.md](cfr.md).

### 5.1 P1 preflop chart (`frontier_preflop`)

169-class CFR+ chart with a flop continuation value.  1,500-hand duplicate
matches × 4 seeds, positive = the chart wins:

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

Greedy deployment: −1.1 ± 3.9 vs `frontier`; premium-hand raise calibration:
+5.0 ± 11.3 (1,000 × 4).  The +10 bb/100 gate was not met.  Clock: 2.28 s of
180 s, 7.9 ms max response.

### 5.2 P2 river subgames (`frontier_solver`)

Bucketed river CFR+ (8 buckets) reached 0.044–0.045 chips exploitability and
+171 to +282 bb/100 against a bucket-level reconstruction of the frontier
policy on the sampled boards.  The river-only full-game bot lost
**−13.8 ± 5.2** to `frontier` in the 1,500 × 4 confirmation; the 300 × 2 probe
had looked neutral (−3.0 ± 21.8).

### 5.3 P3/P4 street-wise blueprint (`frontier_cfr`)

900-row / 123 KB table with 0.042-chip mean reduced-game exploitability.
The all-street bot lost **−92.5 ± 12.0** to `frontier`, so the full blueprint is
archived.  Both `frontier_cfr` and `frontier_solver` pass `check_bot` and are
clock-safe (0.4–0.6 s of 180 s, <4 ms response).

### 5.4 Self-play pilot (#12)

A larger 12 → 64 → 64 → 4 residual and league PPO path are implemented in
`pretraining.py`; see [docs/selfplay.md](selfplay.md).  The pilot is a
compute-limited trend check, not a shipped policy.
