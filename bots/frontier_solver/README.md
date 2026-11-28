# frontier_solver (P2 experiment)

The P1 preflop chart plus a **river strategy table** distilled from bucketed
river CFR+ subgames. On the river the bot maps the board to a texture, the pot
to the nearest solved pot bucket and its hand to a strength-quantile bucket,
then samples the corresponding blueprint strategy. Flop and turn fall back to
the shipped `frontier` policy; the preflop chart handles the first street.

- `blueprint.npz`: context table produced by `python -m solver.blueprint`,
  restricted to river entries by `streets={5}`.
- `blueprint.py`: runtime lookup and legal-action mapping.
- `buckets.py`: in-memory card bucketing (no cache writes in the bot).
- `policy_key.py`: shared texture/context/pot keys.
- `preflop_chart.npz` and `preflop_chart.py`: P1 chart.

The exact river solve, bucket construction and exploitability checks live in
`solver/river_subgame.py` and `tests/test_river_subgame.py`.

**Result:** −13.8 ± 5.2 bb/100 vs `frontier` (1,500 × 4).  The river subgame
itself is converged and beats a bucket reconstruction, but the full-game
integration is archived, not shipped.
