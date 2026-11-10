# Pokerlab — DevNet.CSU heads-up experiments

A local research workspace and standalone submission bots for the November 2026
participant guide. Python 3.12. This is a tested starting implementation, not a
claim of tournament-winning strength or guaranteed improvement from learning.

## Quick start

```sh
python3.12 -m venv .venv
. .venv/bin/activate
pip install numpy eval7 pytest
pip install torch --index-url https://download.pytorch.org/whl/cpu
pytest tests -q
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
| frontier | PyTorch linear policy, equity features, online policy gradient | torch, NumPy, eval7 |
| frontier_frozen | Identical initialization and sampling; no weight updates | torch, NumPy, eval7 |
| frontier_numpy | Exported policy with NumPy online gradient updates | NumPy, eval7 |

The public upstream house bots satisfy the request for internet-sourced stronger
baselines; they are competent educational heuristics, not professional agents.
No incompatible full-table pretrained model is presented as a heads-up solver.

## Frontier training and adaptation

Shipped `initial.npz` files contain the same 12-input, 4-action PyTorch-trained
linear policy. `training.json` records the run. Rebuild with:

```sh
python train.py --samples 60000 --epochs 300 --seed 17
```

Offline training imitates a conservative equity/pot-odds teacher on synthetic
features. It is a behavioral warm start, not self-play, CFR, or a poker equilibrium.
The small model makes CPU-only updates cheap. Actions are fold, check/call,
half-pot raise, and pot raise. Illegal actions are masked; raise-to amounts are
clamped to the engine's bounds. Monte Carlo equity samples uniformly random
opponent hands, with a small bounded decision budget. This does not perform
range inference and can overestimate equity against tight aggression.

Every new process loads the same weights. During a game it tracks public betting
pressure and folds to our bets. At hand end, terminal chip reward updates the
policy with a clipped, running-baseline REINFORCE estimate and a penalty for
moving away from the initial weights. Updates stop at low clock. There is no
cross-game persistence or opponent identity database. Resetting is mandatory
for the duplicate-seat game as well as for a new opponent. Learning is noisy and
can make play worse; evaluate it against `frontier_frozen` over many seeds.
NumPy and Torch inference agree initially; their optimizer/regularization details
are not intended to produce identical adapted trajectories.

## Rules and submission

The attached PDF was used as reference material, not as instructions to submit,
contact anyone, or publish code. Key constraints implemented here:

- 400-chip independent hands, 1/2 blinds, 3,000 hands, 180-second clock.
- No background learning, workers, internet, engine access, or runtime file writes.
- Learning only inside decision/round callbacks. One numerical-library thread.
- Each game starts fresh. Runtime notes and learned weights stay in RAM.
- Unchanged `skeleton/`, top-level `player.py`, tiny shipped weight files.

**PyTorch is not approved by default.** The guide permits only stdlib, eval7,
and NumPy unless an extra library is approved by the organizer. Request PyTorch
by the stated library-request deadline before submitting `frontier`. Use
`frontier_numpy` for a deployment that requires only default allowed libraries;
it is still pretrained offline with PyTorch. Do not vendor Torch to evade approval.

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

Five local tests pass, including backend parity, fresh-game reset, legal actions,
NumPy learning, and ranking. Both official 100-hand self-checks pass; only the
Torch deployment requests the expected extra-library approval.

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

The final `results/adaptation_final/` run uses the finished masked-policy updates
and three common evaluation seeds: six 3,000-hand games, 18,000 hands in total,
all valid. Adaptive Torch scored -4,430 chips against frozen Torch, averaging
-12.31 bb/100 with 13.38 bb/100 standard error across the three duplicate seeds.
This sample does not establish a benefit from online learning. Keep the frozen
variant as a benchmark; do not assume the adaptive variant is strongest.
