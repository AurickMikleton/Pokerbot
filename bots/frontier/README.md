# frontier

Team: TODO
Members: TODO

See the Pokerlab README for algorithm details.
Source: https://github.com/kacperm37/devnet-pokerbots at c7c722e1f1c391a1d9b975d641eefad38bfdaf4b.
Unchanged skeleton and house bots credited to DevNet.CSU / MIT Pokerbots.
Hand evaluator: eval7. Development assistance: OpenAI Codex.

Ships the frozen 12 → 4 linear baseline (`initial.npz`) and plays the
highest-probability legal action. Weights never change during a game and every
process starts from the same checkpoint. An optional `pretrained.pt` residual
correction can be added by `train.py`; no checkpoint ships because greedy
validation found the residual underperformed the plain baseline. Offline
collectors enable exploratory sampling (see docs/pretraining.md).

This bot needs organizer approval for PyTorch. Use `frontier_numpy` for a
default-library-only deployment.
