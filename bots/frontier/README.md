# frontier

Team: TODO
Members: TODO

See the Pokerlab README for algorithm details.
Source: https://github.com/kacperm37/devnet-pokerbots at c7c722e1f1c391a1d9b975d641eefad38bfdaf4b.
Unchanged skeleton and house bots credited to DevNet.CSU / MIT Pokerbots.
Hand evaluator: eval7. Development assistance: OpenAI Codex.

Ships a frozen 12 → 4 linear baseline (`initial.npz`) plus a pretrained
12 → 6 → 4 residual correction (`pretrained.pt`). Weights never change during a
game; every process starts from the same checkpoint. Trained offline with
`train.py` (see docs/pretraining.md).

This bot needs organizer approval for PyTorch. Use `frontier_numpy` for a
default-library-only deployment.
