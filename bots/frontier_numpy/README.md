# frontier_numpy

Team: TODO
Members: TODO

Default-library-only deployment: the same 12 → 4 linear policy as `frontier`
(`initial.npz`), played greedily with the same postflop raise calibration (including the
passive-opponent exception, fit-or-fold and ultra-tight branches), plus small
NumPy SGD updates at the end of each hand. It needs only NumPy and eval7,
so it requires no PyTorch approval.
Source: https://github.com/kacperm37/devnet-pokerbots at c7c722e1f1c391a1d9b975d641eefad38bfdaf4b.
Unchanged skeleton and house bots credited to DevNet.CSU / MIT Pokerbots.
Hand evaluator: eval7. Development assistance: OpenAI Codex.
