# frontier_frozen

Team: TODO
Members: TODO

See the Pokerlab README for algorithm details.
Source: https://github.com/kacperm37/devnet-pokerbots at c7c722e1f1c391a1d9b975d641eefad38bfdaf4b.
Unchanged skeleton and house bots credited to DevNet.CSU / MIT Pokerbots.
Hand evaluator: eval7. Development assistance: OpenAI Codex.

Ablation bot: the same 12 → 4 linear policy, `initial.npz` and opponent-regime
branches as `frontier`, but actions are sampled from the softmax instead of
taken greedily. It exists to measure how much deployment action selection
matters; prefer `frontier`.

This bot needs organizer approval for PyTorch.
