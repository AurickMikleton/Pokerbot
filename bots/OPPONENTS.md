# Opponent suite

Bots built to stress-test `frontier` against plausible opponent styles. None of
these are submission candidates. Run any of them directly:

```sh
python arena.py --bots frontier mc_tight3 --hands 1500 --repeats 4 --workers 8
```

## Hand-written archetypes (`arch_*`)

Generic heuristic bots parameterised over tightness, aggression, bluffing,
sizing and trapping. They are **weaker than the house `monte_carlo` bot**, so
they test style robustness rather than peak strength.

| Bot | Style | `frontier` vs it (bb/100) |
|---|---|---|
| `arch_tag` | tight-aggressive | +227.5 ± 4.0 |
| `arch_lag` | loose-aggressive | +276.0 ± 16.8 |
| `arch_nit` | very tight | +159.4 ± 12.7 |
| `arch_trapper` | slow-plays strong hands | +110.6 ± 3.8 |
| `arch_trap_river` | never bets, check-calls, raises river | +246.2 ± 25.3 |
| `arch_overbet` | 1.6–2× pot polarised bets | +207.1 ± 26.4 |
| `arch_smallball` | min-bets and small sizing | +211.6 ± 11.9 |
| `arch_maniac` | raises most hands | +405.7 ± 27.0 |
| `arch_counter` | wide 3-bets + overbets | +260.4 ± 16.8 |
| `arch_balanced` | mixed, balanced bluff/value | +239.5 ± 13.4 |
| `arch_adaptive` | adjusts bluff/call to our fold rate | +296.6 ± 17.8 |

Sanity check against the house bot: `arch_tag` −266.7, `arch_trapper` −175.3,
`arch_balanced` −357.8, `arch_adaptive` −454.4, `arch_counter` −490.2 bb/100 vs
`monte_carlo`, confirming the family is weak.

## Competitive Monte-Carlo variants (`mc_*`)

Parameterised versions of the strongest house bot (`monte_carlo`). Several are
stronger than it, making them a meaningful test.

| Bot | Idea | `frontier` vs it | vs `monte_carlo` |
|---|---|---|---|
| `mc_aggr` | lower value thresholds, more bluffs, 3-bets | +159.5 ± 37.4 | −61.1 ± 16.1 |
| `mc_tight` | tighter value/call thresholds | +31.7 ± 7.0 | +159.9 ± 24.1 |
| `mc_trap` | slow-plays strong hands | +185.2 ± 25.7 | −15.7 ± 27.6 |
| `mc_3bet` | adds preflop 3-bets | +91.0 ± 27.2 | +3.3 ± 11.9 |
| `mc_adapt` | adjusts to our fold rate | +121.0 ± 26.1 | −59.3 ± 11.5 |
| `mc_overbet` | 1.6×/2× value sizes | +132.3 ± 36.7 | −138.5 ± 32.5 |
| `mc_tight_big` | tight + big value sizes | +22.8 ± 8.8 | +57.1 ± 4.3 |
| `mc_tight_trap` | tight + trapping | +54.4 ± 11.6 | +117.6 ± 24.7 |
| `mc_tight_3bet` | tight + 3-bets | +24.4 ± 5.8 | +101.4 ± 10.7 |
| `mc_tight2` | very tight, value-oriented | +8.0 ± 10.7 | +133.0 ± 11.3 |
| `mc_tight2_big` | very tight + big sizes | +4.8 ± 9.3 | +34.6 ± 21.8 |
| `mc_tight2_3bet` | very tight + 3-bets | −6.4 ± 7.2 | +118.9 ± 19.2 |
| `mc_tight2_adapt` | very tight + adaptation | +9.7 ± 8.1 | — |
| `mc_tight3` | **ultra tight** (top ~5% hands, large value bets, folds most bets) | **−71.5 ± 17.5** (before fix) | +113.3 ± 22.3 |

### The one real vulnerability

`mc_tight3` exposed a genuine leak: the old passive branch treated any opponent
that rarely bet as a calling station, so `frontier` doubled its value-bet sizes
into a range of monsters, while calling those monsters' bets with equity
estimated against a random hand.

Probe data drove the fix:

| Opponent | Folds to our bets | Bets (our facing-bet rate) |
|---|---|---|
| `mc_tight3` | 0.83–0.88 | 0.02–0.03 |
| `monte_carlo` | 0.66–0.73 | 0.20 |
| `rule_book` | 0.54–0.57 | 0.25 |
| `calling_station` | ~0 | 0.00 |

The shipped bot now distinguishes three regimes:

- **Station** (rarely bets **and** rarely folds): drop the raise penalty, 2×
  value-bet sizes.
- **Ultra-tight** (folds >78% of bets and bets <10% of the time): steal/bluff
  when checked to (raise-logit +3, preflop +1) and respect their bets
  (equity × 0.70).
- **Everything else**: the standard −2.0 postflop raise penalty.

Result: `frontier` vs `mc_tight3` moved from **−53…−83** to **−8…−18 bb/100**
(small residual edge for the tight bot, within a few standard errors of
parity), with no measurable change vs `monte_carlo` (+63…+81), `rule_book`,
`calling_station` or `fold`.

Reproduce the fix comparison:

```sh
python arena.py --bots frontier exp_ultra3 mc_tight3 monte_carlo --hands 1500 --repeats 4 --workers 8
```

## CFR experiments (`frontier_*`)

These are solver integrations, not shipped bots.  They are useful for testing
the lookup path and the fallback, and they pass `upstream/check_bot.py`.

| Bot | What it does | Head-to-head vs `frontier` |
|---|---|---|
| `frontier_preflop` | P1 169-class preflop chart + `frontier` fallback | −5.4 ± 11.7 (1,500 × 4) |
| `frontier_preflop_greedy` | Same chart, greedy action choice | −1.1 ± 3.9 (1,500 × 4) |
| `frontier_preflop_premium` | Greedy chart + premium-hand raise calibration | +5.0 ± 11.3 (1,000 × 4) |
| `frontier_solver` | P1 chart + river-only blueprint + `frontier` on flop/turn | −13.8 ± 5.2 (1,500 × 4) |
| `frontier_cfr` | P1 chart + all-street blueprint + `frontier` fallback | −92.5 ± 12.0 (300 × 2) |

The full blueprint is archived; the river-only and preflop variants are
neutral rather than upgrades.  The charts and tables are described in
`docs/cfr.md`.
