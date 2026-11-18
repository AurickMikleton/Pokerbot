# Opponent-selected frontier pretraining

`train.py` now plays real engine games against your chosen bots and trains the
**current 12 → 6 → 4 residual network**. Its frozen linear baseline is preserved;
deployed `frontier` no longer adapts in-game. The old synthetic teacher flow
is available explicitly as `warmstart.py`.

## Start a run

Activate your Python 3.12 environment with NumPy, eval7 and CPU PyTorch, then:

```sh
python train.py --opponents calling_station rule_book monte_carlo \
  --iterations 20 --hands 1000 --blocks-per-opponent 2 \
  --eval-opponents rule_book monte_carlo --eval-hands 1000 --eval-blocks 3 \
  --eval-every 2 --workers 2 --out runs/frontier-v1
```

Select any number of names from `bots/` using `--opponents`. Each iteration plays
`opponents × blocks-per-opponent × 2 × hands` training hands. The example above
plays 12,000 training hands per iteration, 240,000 over 20 iterations. Validation
adds games at iteration zero, every second iteration and the final iteration.
Use shorter runs first; validation and subprocess startup can take substantial
time. A small end-to-end smoke run is:

```sh
python train.py --opponents calling_station rule_book --iterations 2 --hands 20 \
  --eval-blocks 1 --workers 2 --out runs/smoke
```

`--out` must be a new directory. Existing runs are never overwritten. `--seed`
controls learner sampling and update shuffles. Deal seeds are separate for
training and validation. Validation uses the same deal blocks for each checkpoint
and includes both seat orders. Monte Carlo budgets, opponent randomness and host
scheduling still prevent a promise of bit-identical reruns.

## Telemetry

The terminal reports active hands, completed blocks, opponent chip returns,
bb/100, validity, loss, decision count and the selected checkpoint. Each run saves:

| File | Contents |
|---|---|
| `report.html` | Local auto-refreshing validation curve and iteration table; open in your browser |
| `progress.json` | Active phase, iteration and observed rollout progress, refreshed during games |
| `metrics.jsonl` | One append-only iteration record for streaming/tooling |
| `metrics.csv` | Flat iteration table for a spreadsheet |
| `metrics.json` | Full per-opponent scores and uncertainty, action counts, loss, entropy, KL, gradients, throughput, fallbacks and clock metrics |
| `config.json` | Opponents, budgets, device, hyperparameters and source/baseline hashes |
| `rollouts/` | Per-game logs, observed trajectories, progress and engine timing |
| `checkpoints/` | Correction weights from iteration zero and every completed update |
| `latest.pt` | Most recent completed update, regardless of validation score |
| `best.pt` | Best validation score, including the starting model as a candidate |
| `summary.json` | Final selection and export location |
| `failure.json`, `invalid.json` | Failure information when a run is aborted |

The displayed action counts are policy-sampled decisions, with clock fallbacks
reported separately. bb/100 converts chips at a 2-chip big blind. Standard error
uses independent **duplicate blocks**, not individual hands; one block has no
standard-error estimate. The overall validation score equally weights opponents.
A few hands or blocks do not establish strength. The report curve shows change
across iterations; the JSON stores the numerical score and uncertainty.

## Learning and selection

1. Snapshot the current correction and fixed baseline.
2. Start fresh, isolated learner processes for each game. Disable in-game learning
   during rollouts so the samples come from that snapshot. Opponents behave as
   their implementations normally do.
3. Record only the learner's observed feature vectors, legal masks, sampled
   actions and own terminal chip return. No opponent hole cards or deck seeds
   enter the policy inputs. The engine's full logs remain evaluation artifacts.
4. Update only correction parameters with clipped PPO, a per-opponent running
   reward baseline, entropy regularization, an anchor KL penalty, and gradient
   clipping. Weight decisions so long hands do not dominate merely by having
   more actions. Defaults: two optimization epochs, learning rate 0.001.
5. Evaluate without learner adaptation on separate fixed validation deals. Keep
   the best checkpoint; if no update improves validation, export iteration zero.

The collector's log writes exist **only in temporary/local training bot copies**.
They are never added to the competition Player or exported submission. The
export loads a fixed `pretrained.pt` correction once at process startup and never
updates it, so every game starts from the same weights. Deployed play is greedy
(argmax over the masked policy); the collector enables `SAMPLE_ACTIONS` so
rollouts sample and the PPO ratios carry signal. Without a pretrained
file the zero-initialized residual is exactly the linear baseline. The baseline
`.npz` format and unchanged skeleton are preserved.

Validation selects the model, so it is not a final unbiased test. After selecting,
run fresh tournament deal seeds with `arena.py`, including full-length games and
all house bots. Validation now plays the deployed greedy policy (training
rollouts still sample), so a checkpoint is promoted only if it actually wins
games. Training against weak opponents can overfit;
Monte Carlo remains a useful stronger baseline.
No improvement or equilibrium-play guarantee is implied by finishing a run.

## Use the result

A completed run creates `runs/frontier-v1/export/frontier/`, a self-contained bot
folder with the selected correction, exact baseline, unchanged skeleton, metadata
and ordinary `player.py`. It contains no training collector or runtime file
writes. Run the official checker on this folder:

```sh
python upstream/check_bot.py runs/frontier-v1/export/frontier --hands 3000
```

To use it as the repository's default frontier initialization, explicitly copy
**both** files while no evaluation/training processes are running:

```sh
python -c "import shutil; from pathlib import Path; src=Path('runs/frontier-v1/export/frontier'); dst=Path('bots/frontier'); [shutil.copy2(src/name,dst/name) for name in ('initial.npz','pretrained.pt')]"
```

Then `arena.py --bots frontier ...` will load it automatically. Your original
repository weights are not replaced by training itself. The nonlinear residual
cannot be exported as the old linear NumPy policy; `frontier_numpy` and the old
linear `frontier_frozen` remain separate baselines.

For another offline training session, `--initial-checkpoint runs/frontier-v1/best.pt`
starts from that correction but initializes a new optimizer and telemetry run.
This is a warm start, not an exact optimizer resume. Use the corresponding
baseline file in `bots/frontier/initial.npz` when supplying an external correction.
Re-running `warmstart.py` changes the baseline; do not mix a residual trained on
one baseline with a different baseline.

## CPU, GPU and competition limits

`--workers 2` parallelizes independent **CPU engine games**, with at most two bot
processes per worker. More workers require more memory and can increase clock
contention. Collection and validation always use the official 180-second game
clock and 10-second response limit. Existing frontier budget guards remain on.
Any crash, illegal action, timeout, missing trajectory or failed connection
aborts the iteration before optimization/promotion and retains diagnostics.

`--device cuda` optionally moves only offline PPO tensor updates to your GPU;
`--device auto` chooses CUDA when available. Engine/eval7 rollouts and exported
bots stay CPU-only and single-threaded. This small model may run faster on CPU;
no GPU speedup is claimed, and CUDA execution was not available for verification
in this workspace. CPU is the default.

Offline training can persist checkpoints across games; tournament adaptation
cannot. PyTorch still needs organizer approval, and the submission's library,
size, no-network and fresh-game rules still apply. Training telemetry is not
part of tournament runtime behavior.
