# Experiment bots

Development artifacts kept for reproducibility. None of these are submission
candidates: the candidates are `frontier` (PyTorch) and `frontier_numpy`
(default libraries). Every folder is a complete bot, so it can be evaluated
directly, e.g.

```sh
python arena.py --bots exp_bias_m20 monte_carlo rule_book --hands 1000 --repeats 3 --workers 8
```

Results below are duplicate-seed estimates from the session that produced them
(1,000–1,500 hands, 3–5 repeats). They are noisy; treat differences below
~10 bb/100 as unresolved.

## Deployment

| Bot | What it is | Result |
|---|---|---|
| `exp_old_frontier` | Original shipped build: sampled actions + residual checkpoint | Lost to `monte_carlo` by −63.8 ± 13.4 bb/100 |
| `exp_argmax` | Same checkpoint, greedy (argmax) actions | Beat the sampling build by ~+60 bb/100; beat `monte_carlo` by ~+28 |
| `exp_argmax_lowtemp` | Temperature-8 sampling | Between sampling and greedy |
| `exp_precise` | Greedy with 1,000 equity samples instead of 160 | +8.6 ± 12.6 (no significant gain) |

## Residual training / distillation

| Bot | What it is | Result |
|---|---|---|
| `exp_distill_lin` | Linear policy distilled from the teacher on 56k real-state features | −18.1 ± 19.0 vs `frontier` (worse) |
| `exp_distill_res` | Residual distilled from the teacher on the same data | Worse than `frontier` by 22.9 ± 16.2 |
| `exp_ck0000` … `exp_ck0020` | Greedy play of PPO checkpoints from `runs/frontier-v1` | Untrained checkpoint (`ck0000`) was best; trained ones lost |
| `exp_t0000` … `exp_tbest` | Greedy play of checkpoints from the greedy-validation run | Same conclusion: training degraded greedy play |

## Raise calibration (the shipped fix)

All are relative to greedy actions without calibration.

| Bot | Postflop raise bias | Result |
|---|---|---|
| `exp_bias_m025` / `m05` / `m10` / `m15` | −0.25 / −0.5 / −1.0 / −1.5 | Each better than no bias; −1.0…−1.5 still short of optimum |
| `exp_bias_m20` | −2.0 | **Best balance; shipped as `frontier` (+77.3 ± 4.2 vs the uncalibrated build)** |
| `exp_bias_m225` / `m25` / `m30` | −2.25 / −2.5 / −3.0 | Within noise of −2.0; −3.0 slightly worse |
| `exp_bias_m50` / `m100` | −5.0 / −10.0 | Too passive (≈ never raise) |
| `exp_bias_p05` | +0.5 | Worse (policy already over-raised) |
| `exp_cond_facing` | −2.5 only when facing a bet | Better than no bias, worse than −2.0 everywhere |
| `exp_cond_raised` | −2.5 only when re-raising | Small gain over no bias |
| `exp_cond_facing_plus` | −2.5 facing a bet, +0.5 when checked to | Worse than −2.0 |
| `exp_eqgate` / `eqgate2` | Gate by equity (<0.5 / >0.6) | Much worse |
| `exp_adapt` | Bias scaled by observed aggression | Much worse |
| `exp_river3` | −2 flop/turn, −3 river | Slightly worse than −2 everywhere |
| `exp_b_flop` / `b_turn` / `b_river` / `b_flopturn` | Penalty on only those streets | All worse; every street needs it |
| `exp_detect15` / `detect25` | Relax to −0.5 when the opponent rarely bets | Better vs passives, lost the mirror matchup; 4–1 vs 5–0 |
| `exp_switch04` | Drop the penalty entirely when the opponent's betting frequency ≤ 0.04 | **Shipped as the passive-opponent branch**: 5–0, +193 bb/100 vs `calling_station` |
| `exp_switch06` | Same switch at 0.06 | Triggered too often vs aggressive bots; worse than 0.04 |
| `exp_passive_size15` / `size20` / `size30` / `size50` | Passive branch plus 1.5x / 2x / 3x / 5x value-bet sizes | All improve vs callers; 2x shipped (3x/5x scored higher against a pure station but risk overfitting) |
| `exp_call05` / `fold05` | +0.5 to call / fold postflop | Neutral |
| `exp_pre_m05` / `pre_p05` | ±0.5 preflop raise bias | Neutral / slightly worse |
| `exp_pf45` / `pf50` | Fold preflop facing a bet when equity < 0.45/0.50 | Mixed; worse vs `monte_carlo` |

## Bet sizing

| Bot | Sizes (half-pot / pot class) | Result |
|---|---|---|
| `exp_size_small`, `exp_bias_m05_small`, `exp_bias_m025_small`, `exp_bias_m10_small`, `exp_smallsize` | 0.33 / 0.75 | Neutral or slightly worse |
| `exp_bias_m10_fold`, `exp_bias_m10_call` | −1.0 with ±0.5 fold/call | Neutral |
| `exp_size_large` | 0.75 / 1.5 | Neutral |
| `exp_size_xl` | 1.0 / 2.0 | Neutral |

## EV / range policy (alternative architecture)

| Bot | What it is | Result |
|---|---|---|
| `exp_ev` | Hand-written EV policy: Monte Carlo equity vs narrowing ranges, EV over fold/call/bet sizes, measured fold table | Reconstructed from the session; beat `rule_book`/`calling_station` but lost to `monte_carlo` (≈ −19 bb/100) and to the learned policy |
| `exp_ev_passive` | `exp_ev` with postflop raises disabled | Worse |
| `exp_ev_value` | `exp_ev` raising only with strong equity | Worse |

## NumPy deployment

| Bot | What it is | Result |
|---|---|---|
| `exp_n_greedy` | `frontier_numpy` with greedy actions, no calibration | Better than sampling |
| `exp_n_greedy_nolearn` | Same, online SGD disabled | Slightly worse than keeping SGD |
| `exp_n_greedy_bias` | Greedy + −2.0 postflop, keeps SGD | **Shipped as `frontier_numpy`** (+113.0 ± 10.2 vs the old NumPy bot; parity with `frontier`) |
| `exp_n_greedy_bias_nolearn` | Same without SGD | Slightly worse |

## Opponent-regime calibration (ultra-tight / fit-or-fold / preflop)

| Bot | What it does | Result |
|---|---|---|
| `exp_fix_eq` / `exp_fix_both` | Discount equity when a rarely-betting opponent bets | Cut the tight-bot loss from ~−73 to ~−18; pre-ultra best |
| `exp_fix_bluff` | More aggression against high-folding opponents | Worse (over-bluffed into strong calls) |
| `exp_fix_station` / `exp_fix_station_eq` | Station check, then + equity discount | `station_eq` best: ~−18 vs tight, +76 vs `monte_carlo` |
| `exp_fix_station_eq75` | Stronger discount (0.75) | Hurt vs `monte_carlo` |
| `exp_fix_tightA` / `tightB` | Aggression + discount branch | Worse than the simpler `station_eq` |
| `exp_bluff_p1` / `p2` / `p3` / `p2_pre` | Raise-logit boost vs folders (and preflop) | `p2_pre` best vs tight (−2.9) but −47 vs `monte_carlo`; rejected |
| `exp_ultra2` / `exp_ultra2_nodisc` / `exp_ultra3` | Ultra-tight branch, with/without discount, +3 bias | `ultra3` shipped; no-discount −36.7 vs tight |
| `exp_u_disc60` / `u_disc70` / `u_bias4` / `u_pre2` | Ultra parameter sweep | `disc70` chosen (−7.9 vs tight, +89 vs MC) |
| `exp_mid05` / `mid10` / `mid15` | Fit-or-fold branch at −0.5 / −1.0 / −1.5 | `mid05` best |
| `exp_mid05_ev` / `mid10_ev` | Mid branch with an evidence gate | `mid05_ev` shipped: +31…+43 vs `rule_book` |
| `exp_pre_fold` / `pre_fold2` / `pre_fold_ultra` | Fold more when a rare-raiser raises preflop | Hurt vs tight bots; rejected |

The shipped behaviour is reproduced by `exp_ultra3` and `exp_mid05_ev`.

## Range-aware equity experiments

| Bot | What it is | Result |
|---|---|---|
| `ctrl_pre_range` | Pre-range build used as the control | — |
| `exp_rng_p50` / `p75` / `p100` | Preflop-only range blend at w=0.5 / 0.75 / 1.0 | p75 best: +9.8 ± 4.3 vs control; p100 +7.2; p50 −2.6 |
| `exp_rng_mild` | Full model with w=0.3/0.4/0.1 | Mixed, no consistent gain |
| `exp_rng_soft` | Softer board filter (pairs, draws, overcards) | −2.2 ± 2.0 vs control |
| `exp_rng_w40` | Full model with bet blend 0.4 | No gain |
| `exp_rng_noultra` | Full model without the ultra-tight equity discount | Worse vs aggressive bots |
| `exp_rng_full_d70` | Duplicate of the range-enabled full build | Reference |
| `exp_rng_vpip` / `vpip2` / `vpip3` | VPIP- and checked-BB-aware preflop widths | Gains vs tight bots; `rule_book`/`calling_station` regressions remained |

The range track failed its Phase 1 gate (≥+10 vs a target with no regression),
so it is not shipped. See `docs/results.md` §8.

| `exp_rng_gated` | Preflop-only range, applied only when continuation width ≤ 0.5 | +6.1/+13.9 vs control; +113.6 vs MC; rule_book −42 |
| `exp_rng_gated2` | Same at ≤ 0.4 (**Phase 3B pilot**) | **Passed**: +10.7 ± 5.6 head-to-head, house bots at parity, tight3 +0.3 vs −4.9 |

## Phase 3B retraining

| Bot | What it is | Result |
|---|---|---|
| `exp_3b` | Gated preflop range model + linear layer retrained on 55,849 real states labelled by the teacher with range-aware features | 94.9% teacher agreement (old 88.8%) but **−37.7 ± 2.9** vs the pre-range control and **−40.0 ± 4.5** vs `exp_rng_gated2`; field regressions. Not shipped. |
