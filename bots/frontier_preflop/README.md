# frontier_preflop (P1 experiment)

The shipped `frontier` policy plus a **solved preflop chart**. The chart is the
average strategy of a 169-class, heads-up CFR+ solve over a fixed preflop
abstraction (2.5/3.5 BB open, 6 BB limp-raise, 9 BB 3-bet, jam). Flop
continuations are valued with the 169x169 preflop-equity matrix plus a small
position/initiative adjustment; the approximation and its noise are recorded
in `docs/cfr.md`.

- `preflop_chart.npz`: classes, per-node average strategies, action labels and
  provenance. Built by `python -m solver.preflop`.
- `preflop_chart.py`: maps a live preflop state to the nearest abstraction key
  and samples a legal chart action.
- Everything else is the shipped `frontier` policy, used as the fallback for
  out-of-abstraction raises, low clock and illegal actions.

No runtime writes, threads or network. `torch.set_num_threads(1)` and the
single-thread environment variables are unchanged from `frontier`.

**Result:** −5.4 ± 11.7 bb/100 vs `frontier` (1,500 × 4); the +10 gate was
not met, so this folder is an archived experiment, not a submission candidate.
