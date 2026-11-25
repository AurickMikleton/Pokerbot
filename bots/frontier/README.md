# frontier

Team: TODO
Members: TODO

See the Pokerlab README for algorithm details.
Source: https://github.com/kacperm37/devnet-pokerbots at c7c722e1f1c391a1d9b975d641eefad38bfdaf4b.
Unchanged skeleton and house bots credited to DevNet.CSU / MIT Pokerbots.
Hand evaluator: eval7. Development assistance: OpenAI Codex.

Ships the frozen 12 → 4 linear baseline (`initial.npz`) and plays the
highest-probability legal action, with a small postflop raise penalty calibrated
by duplicate-match testing (the raw policy over-raised). The penalty is skipped
against opponents whose measured betting frequency is near zero, where value
betting is better; those opponents also face doubled value-bet sizes. A third
branch (fit-or-fold: folds ~55% and bets ~25%) relaxes the penalty for more
aggression, and an ultra-tight branch (folds >78% of bets, bets <10%) steals
when checked to and respects their bets. Weights never
change during a game and every process starts from the same checkpoint. An optional `pretrained.pt` residual
correction can be added by `train.py`; no checkpoint ships because greedy
validation found the residual underperformed the plain baseline. Offline
collectors enable exploratory sampling (see docs/pretraining.md).

PyTorch was approved by the organizer for this team. The bot keeps the
approval conditions: `OMP_NUM_THREADS`/`MKL_NUM_THREADS`/`OPENBLAS_NUM_THREADS`
are set to 1 before the numerical imports, `torch.set_num_threads(1)` runs
before any tensor work, and every forward pass is inference-only under
`torch.no_grad`. It never trains during a game and does no work outside its own
turn (no threads, timers or background processes). `frontier_numpy` remains the
default-library-only deployment.
