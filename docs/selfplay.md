# Self-play / league pilot (ticket #12)

## Status

Tooling is implemented; the pilot is a compute-limited experiment alongside
the CFR track.  The shipped bots are unchanged unless a separate shipping gate
passes.

## What is implemented

`pretraining.py` already runs clipped PPO on real engine rollouts with a
frozen linear anchor, disjoint train/validation deal seeds, greedy validation
and checkpoint selection.  The P12 extension adds:

- `--hidden 64 --depth 2`: replace the 12 → 6 → 4 residual correction with a
  12 → 64 → 64 → 4 MLP, while keeping the frozen 12 → 4 linear baseline.
- `model.json` architecture metadata in staged/exported bot folders, so the
  larger checkpoint loads into the same network.
- A league of training/evaluation opponents selected with `--opponents` and
  `--eval-opponents` (house bots, `frontier`, `exp_rng_gated2`, …).
- Greedy validation with paired duplicate seeds, unchanged from the existing
  pipeline.

## Pilot command

```sh
python pretraining.py \
  --opponents monte_carlo rule_book calling_station frontier exp_rng_gated2 \
  --eval-opponents frontier monte_carlo rule_book mc_tight3 \
  --hidden 64 --depth 2 \
  --hands 2000 --blocks-per-opponent 1 --iterations 5 \
  --eval-hands 1000 --eval-blocks 2 --workers 8 \
  --out runs/selfplay-wide --seed 101
```

This is about 100k training hands plus 80k validation hands, not the 2–5M
target.  It is a trend check, not a strength claim; scale `--hands` and
`--iterations` only if the validation curve rises.

## Gate

- Keep the larger policy only if greedy validation beats `frontier`
  head-to-head (and the arena check has no new losing matchup).
- Otherwise archive the run, record the validation curve and close #12 as not
  planned.  The CFR track remains primary.

## Pilot result

The pilot ran 5 iterations (100k training hands, 80k validation hands, 64→64
residual, 8 workers) in **3 min 12 s** on this machine.  Greedy validation
bb/100, positive = the learner wins:

| Iteration | Mean | vs `frontier` | vs `monte_carlo` | vs `rule_book` | vs `mc_tight3` |
|---:|---:|---:|---:|---:|---:|
| 0 (baseline) | 53.9 | **+5.2** | +69.9 | +145.1 | −4.5 |
| 1 | 43.4 | −23.2 | +54.0 | +156.9 | −13.9 |
| 2 | 53.5 | −4.1 | +49.2 | +195.3 | −26.3 |
| 3 | 50.7 | −21.2 | +63.2 | +179.0 | −18.3 |
| 4 (selected) | **66.6** | **−3.1** | +68.1 | +226.1 | −24.6 |
| 5 | 60.1 | −4.6 | +83.6 | +189.1 | −27.7 |

The overall mean rises because the larger policy beats the house bots harder,
but the **head-to-head against `frontier` is flat/slightly negative** and the
checkpoint selection picked iteration 4 (−3.1 vs `frontier`).  This is the same
pattern as the earlier residual training: the untrained zero correction is the
best frontier matchup.  **The ticket is closed as not planned; the export under
`runs/selfplay-wide/export/frontier` is not shipped.**
