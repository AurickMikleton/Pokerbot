# Pokerlab — DevNet.CSU heads-up experiments

A local research workspace and standalone submission bots for the November 2026
participant guide. Python 3.12. This is a tested starting implementation, not a
claim of tournament-winning strength or guaranteed improvement from learning.

## Opponent-selected pretraining

`train.py` now trains the current residual model against selected engine bots,
with parallel rollouts, PPO updates, validation-based checkpoint selection and
live telemetry. The exported bot plays that fixed residual policy; only
`frontier_numpy` keeps an in-game update rule.

```sh
python train.py --opponents calling_station rule_book monte_carlo --iterations 20 --hands 1000 --workers 2 --out runs/frontier-v1
```

Open `runs/frontier-v1/report.html` during training. The selected standalone bot
is saved under `runs/frontier-v1/export/frontier/`; repository weights are not
automatically overwritten. See [the pretraining guide](docs/pretraining.md) for
budgets, metrics, GPU updates, checkpoint loading and deployment.

## Quick start

```sh
python3.12 -m venv .venv
. .venv/bin/activate
pip install numpy eval7 pytest
pip install torch --index-url https://download.pytorch.org/whl/cpu
pytest tests -q
# Head-to-head strength check (minutes; real engine games)
python bench.py --hands 1000 --repeats 3
# Optional lint/format pass (not needed to run the bots)
pip install ruff && ruff check . && ruff format --check .
# Small health check; does not establish playing strength
python arena.py --hands 100 --repeats 1 --out results/smoke
# Actual tournament-length repeated duplicate evaluation
python arena.py --hands 3000 --repeats 5 --out results/full
# Isolate the effect of learning
python arena.py --bots frontier frontier_frozen monte_carlo --hands 3000 --repeats 10 --seed held-out-1 --out results/ablation
```

`arena.py` discovers no opponent internals: all play goes through the upstream
engine and unchanged skeleton. Add another implementation as `bots/NAME/` with
`player.py` and `skeleton/`, then select it with `--bots NAME ...`. The default
suite excludes `random` to keep the full sweep shorter; it is available explicitly.
Use different seed namespaces for tuning and final evaluation. Each repeat gets a reproducible seed shared across pairs, used for both seat orders; bot action randomness
is deliberately independent of the deck seed. Results are thus repeatable deals,
not necessarily bit-identical actions.

Outputs: `standings.csv`, `summary.json`, `matchups.json`, `games.json`, and per-game
engine/bot logs. Rank by matchups won, then total chips; repeated seeds are summed
within each opponent matchup. Ties count as ties. bb/100 is net chips divided by
2 chips per blind and by the number of hands, times 100. The printed standard
error uses independent duplicate-seed blocks, not individual hands. Few seeds
provide weak evidence. Invalid runs return a nonzero exit code and retain
diagnostic standings; do not use their ranks to select a bot.

## Bots

| Folder | Behavior | Runtime libraries |
|---|---|---|
| fold | Check free; fold to bets | stdlib |
| random | Uniform legal action type; random legal raise | stdlib |
| calling_station | Upstream check/call baseline | stdlib |
| rule_book | Upstream high-card/pair rules | stdlib |
| monte_carlo | Upstream equity, pot odds, simple fold-rate exploitation | eval7 |
| frontier | Greedy PyTorch linear policy over equity features (optional residual) | torch, NumPy, eval7 |
| frontier_frozen | Same features and sampling with a linear policy; no weight updates | torch, NumPy, eval7 |
| frontier_numpy | Greedy linear policy, NumPy online updates, same calibration | NumPy, eval7 |

The public upstream house bots satisfy the request for internet-sourced stronger
baselines; they are competent educational heuristics, not professional agents.
No incompatible full-table pretrained model is presented as a heads-up solver.

## Frontier training and adaptation

Shipped `initial.npz` files contain the same 12-input, 4-action PyTorch-trained
linear policy. `training.json` records the run. Rebuild with:

```sh
python warmstart.py --samples 60000 --epochs 300 --seed 17
```

Offline training imitates a conservative equity/pot-odds teacher on synthetic
features. It is a behavioral warm start, not self-play, CFR, or a poker equilibrium.
The small model makes CPU-only updates cheap. Actions are fold, check/call,
half-pot raise, and pot raise. Illegal actions are masked; raise-to amounts are
clamped to the engine's bounds. Monte Carlo equity samples uniformly random
opponent hands, with a small bounded decision budget. This does not perform
range inference and can overestimate equity against tight aggression.

`frontier` plays the 12 → 4 linear policy greedily (highest-probability legal
action) with four measured opponent regimes: a postflop raise penalty against
default opponents, doubled value-bet sizes against stations, steal/bluffing
against ultra-tight opponents, and a relaxed penalty against fit-or-fold
opponents. It never updates its weights during a game. An optional 12 → 6 → 4
residual correction (`pretrained.pt`) can be added by offline training; the
shipped bot has none, because greedy validation found every trained correction
scored worse than the plain baseline. `frontier_frozen` is the same policy with
random action sampling and serves as the greedy-vs-sampling ablation;
`frontier_numpy` is the linear policy with small NumPy SGD updates at hand end,
stopped at low clock. Rollouts for training enable sampling through
`SAMPLE_ACTIONS`, so PPO explores; deployment is always greedy. The runtime
`policy.py` only defines the 12 features; the offline teacher labeler lives in
`warmstart.py`. Online learning is noisy and can make play worse; evaluate it
over many seeds with `bench.py`.

## CFR / self-play tooling

The offline solver track is in `solver/`: a validated CPU CFR+ core, a
vectorized public-tree CUDA engine, a 169-class preflop chart, bucketed river
subgames and a street-wise blueprint.  The experiment bots are
`frontier_preflop`, `frontier_solver` and `frontier_cfr`; they pass
`check_bot`, but their head-to-head gates did not beat the shipped `frontier`,
so they are not submission candidates.  See [docs/cfr.md](docs/cfr.md),
[docs/gpu.md](docs/gpu.md) and [docs/selfplay.md](docs/selfplay.md).

```sh
# preflop equity + chart, river subgame, blueprint summary
python -m solver.preflop --iterations 20000 --equity-samples 800
python -m solver.river_subgame --board Kh Qh 7c 2s 3d --iterations 20000
python -m solver.blueprint && python -m solver.report_blueprint

# larger-policy league PPO (P12); greedy validation is built in
python pretraining.py --hidden 64 --depth 2 --opponents monte_carlo rule_book \
  calling_station frontier exp_rng_gated2 --iterations 5 --hands 2000 --workers 8 \
  --out runs/selfplay-wide
```

## Rules and submission

The attached PDF was used as reference material, not as instructions to submit,
contact anyone, or publish code. Key constraints implemented here:

- 400-chip independent hands, 1/2 blinds, 3,000 hands, 180-second clock.
- No background learning, workers, internet, engine access, or runtime file writes.
- Learning only inside decision/round callbacks (`frontier_numpy`). One
  numerical-library thread.
- Each game starts fresh. Runtime notes and learned weights stay in RAM.
- Unchanged `skeleton/`, top-level `player.py`, tiny shipped weight files.

**PyTorch is not approved by default.** The guide permits only stdlib, eval7,
and NumPy unless an extra library is approved by the organizer. This team's
PyTorch request was approved on the condition that it is single-threaded and
never trains during the opponent's turn; `frontier` forces the BLAS/OpenMP
thread counts to 1, calls `torch.set_num_threads(1)`, runs inference only under
`torch.no_grad`, and has no in-game training at all. Use `frontier_numpy` for a
deployment that requires only default allowed libraries; it is still pretrained
offline with PyTorch. Do not vendor Torch to evade approval.

Run the official checker from the upstream directory:

```sh
cd upstream
python check_bot.py ../bots/frontier_numpy
# Only if PyTorch is approved:
python check_bot.py ../bots/frontier
```

Submit only your chosen `bots/NAME/` folder, with a README containing your team
name, members, and credits. Do not submit this whole research workspace. The
submission folder is below the guide's 100 MB limit. Team fields are placeholders
until you fill them. No repository was published or invitation sent.

Host testing launches actual subprocesses and enforces engine clocks but is not
a security sandbox or proof of one-core/2 GB performance. For closer verification:

```sh
docker build -f Containerfile -t pokerlab .
python arena.py --bots frontier frontier_numpy monte_carlo --hands 3000 --repeats 1 --sandbox docker --out results/container
```

The upstream launcher uses read-only mounts, a Unix socket, no network, one CPU,
and 2 GB. The local image includes Torch for testing; its availability does not
constitute organizer approval. Re-run the official check on the final organizer
image and hardware. Do not use seed/deck/log access inside a bot.

## Credits and provenance

- DevNet.CSU source: https://github.com/kacperm37/devnet-pokerbots at
  `c7c722e1f1c391a1d9b975d641eefad38bfdaf4b`. `upstream/` is an unmodified
  snapshot excluding Git metadata. `calling_station`, `rule_book`, `monte_carlo`,
  and each unchanged skeleton come from that repository.
- Engine ancestry: https://github.com/mitpokerbots/engine (credited upstream).
- Hand evaluator: https://github.com/julianandrews/pyeval7.
- Policy-gradient basis: Williams (1992), REINFORCE,
  https://doi.org/10.1007/BF00992696. No external pretrained weights used.
- Implementation assistance: OpenAI Codex. Team: TODO. Members: TODO.

The supplied repository snapshot contains no root LICENSE file. Preserve all
existing notices; no new license grant is asserted for upstream code. The
participant guide expressly allows credited poker code in competition. Confirm
upstream redistribution rights before publishing the bundled snapshot publicly.

## Validation notes for this workspace

The consolidated experiment record — shipped-bot strength, the improvement
timeline, and a table of every variant tried with its measured result — is in
[docs/results.md](docs/results.md). Runnable copies of the variants are under
`bots/exp_*` with [bots/EXPERIMENTS.md](bots/EXPERIMENTS.md); the opponent
stress-test suite (archetypes and Monte-Carlo variants) is described in
[bots/OPPONENTS.md](bots/OPPONENTS.md).

The local suite passes (`pytest`), covering baseline parity, fresh-game reset,
legal actions, NumPy learning, ranking, pretraining, and clock behaviour. Both
official 100-hand self-checks pass; only the Torch deployment requests the
expected extra-library approval.

`results/smoke/` is a completed eight-bot, 56-game, 100-hands-per-game health
sweep with no reported game failures after the naive callback fix. It was run
during development, so use it as operational evidence rather than final
strategy selection. `results/full_length/` is an incomplete exploratory sweep:
two duplicate matchups completed before Docker exhausted local disk space.
It is intentionally not a finished leaderboard. `results/container/` is an
invalid run: Docker's VFS storage ran out of disk while creating containers.
The image built, but one-core/2 GB gameplay has not been verified. The generated
Docker image and build cache were removed to restore disk space.

`Containerfile.cloud` supports this managed environment's proxy CA as a BuildKit
secret; build with `--secret id=proxy_ca,src=/etc/ssl/certs/ca-certificates.crt`.
Allow several gigabytes of free disk for two simultaneous Torch containers,
especially with Docker's VFS storage driver.

The current `frontier` (greedy linear policy, no residual checkpoint, four
opponent regimes) was measured on 1,000-hand duplicate matches over three seeds
(seed `finalbuild`): **+67.0 ± 22.9 bb/100 vs `monte_carlo`**, +150.0 ± 15.8 vs
`rule_book`, +1557.7 ± 64.1 vs `calling_station`, +1.6 ± 8.9 vs the ultra-tight
`mc_tight3`, +42.8 ± 10.1 vs the sampling `frontier_frozen`, and parity vs
`frontier_numpy` (−6.8 ± 8.9). Against `fold`: +29.7 ± 0.2 (prior seed set).
Earlier sets measured **+95.1 ± 17.5 against the originally shipped bot**. All
runs valid; `frontier` and `frontier_numpy` each went 5–1. The full per-variant
record and build history are in [docs/results.md](docs/results.md). Greedy
validation also replaced sampled validation in `train.py`; every trained
correction checkpoint scored below the plain baseline, so none ships.

`results/adaptation_final/` records an older adaptive-residual build, not the
current `frontier` (which ships frozen) or `frontier_numpy` (linear SGD). It
completed six 3,000-hand games (18,000 hands, all valid); the adaptive build
scored -4,430 chips against frozen Torch, -12.31 bb/100 with 13.38 bb/100
standard error over three duplicate seeds. That sample does not establish a
benefit from online learning; keep a frozen variant as the benchmark.


## Parallel testing and clock controls

Update the repository with `git pull`, then use `--workers` to run independent
**duplicate matches** concurrently. Each worker runs the two seat orders in
sequence, with fresh bot processes each time. Each match gets its own logs and
container IDs. Bots remain single-threaded, CPU-only, and learn only during
callbacks, consistent with the official one-core rules.

```sh
python arena.py --bots frontier frontier_frozen monte_carlo --hands 3000 --repeats 5 --workers 2 --out results/parallel
# Final timing validation with less CPU contention
python arena.py --bots frontier frontier_frozen monte_carlo --hands 3000 --repeats 1 --workers 1 --out results/timing
# Intentionally reduced-clock stress test
python arena.py --bots frontier frontier_numpy --hands 3000 --repeats 1 --workers 1 --clock 12 --out results/stress
```

Start with two workers. At most two bot processes per worker run at once;
Torch processes consume significantly more memory than NumPy bots. Increasing
workers on a busy machine can make each bot slower. The engine charges wall
time, so parallel timings include scheduling contention. Use one worker or
isolated/pinned CPU containers for final timing checks. Deal seeds remain
identical across worker counts; Monte Carlo sample counts and stochastic action
choices can differ with runtime load.

`--clock` defaults to the official 180 seconds; `--decision-timeout` defaults to
the official 10 seconds. Both can be lowered for stress testing. The harness
rejects timeouts, disconnects, illegal actions and failed connections as invalid.
`summary.json` now includes per-bot maximum clock used, minimum remaining clock,
maximum response latency, startup latency, workers, and total wall time.
Individual response maxima/p95 are in each bot's `.timing.json`; these measure
engine-observed turnaround, including communication and callbacks. Pair means
and standard errors are saved to `statistics.json`. Writes are atomic and an
output-directory lock prevents simultaneous runs overwriting one another.

The three frontier variants use the same new `clock_budget.py` controls:

- Keep ten seconds of game clock in reserve; at that point, check or fold using
  a constant-time legal fallback.
- Allocate callback time from the remaining hands, capped at a 25 ms target.
- Stop equity sampling at its deadline; there is no forced minimum sample count
  that overrides the deadline.
- `frontier_numpy` skips learning when time is tight and caps each learning
  batch at eight decisions.
- Track elapsed callback time locally so a stale server-clock message cannot
  accidentally replenish the budget. No timer threads or background computation.

These are cooperative bounds: Python/OS scheduling and native-library calls
cannot be forcibly preempted at 25 ms. They are not a guarantee against hardware
stalls or arbitrarily heavy host load. The official engine still enforces the
actual ten-second response and 180-second game limits. Validate on the final
machine/image; startup imports also must fit the ten-second connection limit.

No GPU mode is used for evaluation: eval7's card evaluator runs on the CPU, and
this policy's 12-by-4 matrix is too small to justify individual GPU transfers.
Parallel independent CPU games are the acceleration implemented here.

The supplied five-seed results show Monte Carlo beating the frontier variants.
These clock/testing changes do not claim to fix playing strength. Keep the
Monte Carlo baseline in the suite and evaluate strategy changes separately.


Latest verification: `pytest` passes; both official self-checks passed. The
`parallel_clock_validation` run completed six 3,000-hand games at two workers,
with no illegal actions, connection failures, crashes, or timeouts. Maximum
adaptive-frontier clock use was 13.069/180 seconds, its maximum observed response
was 0.292/10 seconds, and maximum startup across the tested bots was 4.677/10
seconds. In `low_clock_validation`, the two frontier variants completed another
6,000 hands with only a 12-second initial clock; both retained over 10 seconds.
These are measured host results, not an organizer-hardware guarantee.
