# frontier_cfr (P3/P4 experiment)

A full-street, street-wise CFR blueprint with a fallback to the shipped
`frontier` policy.

- **Preflop:** the P1 169-class chart (`preflop_chart.npz`).
- **Flop / turn / river:** `blueprint.npz` (built by
  `python -m solver.blueprint`) stores bucket strategies for six board
  textures, five pot buckets, seven action contexts and eight strength
  buckets. Flop/turn games use a zero-sum, hand-quality-weighted next-street
  continuation; the river is an exact bucketed showdown solve.
- **Runtime:** `blueprint.py` classifies the board texture and the action
  context, buckets the live hand with `buckets.py`, samples a legal action and
  clamps raises to `raise_bounds()`. Any missing key, illegal action or low
  clock falls back to `frontier`.
- No runtime writes, threads or network. The bot imports only NumPy, eval7,
  torch (for the fallback policy) and the unchanged skeleton.

The table is a street-wise decomposition, not a simultaneous four-street tree;
see `docs/cfr.md` and `docs/gpu.md` for the approximation, convergence and
remaining full-blueprint work.

**Result:** −92.5 ± 12.0 bb/100 vs `frontier` (300 × 2).  The all-street
blueprint is archived; keep the shipped `frontier`.
