"""River subgame solver over card buckets (a ``StreetGame`` with showdown terminals)."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from solver.street_game import StreetGame

DATA = Path(__file__).resolve().parent / "data"


class RiverSubgame(StreetGame):
    def __init__(self, board=("2c", "7h", "Qs", "9d", "3c"), **kwargs):
        super().__init__(board=board, terminal="showdown", **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--board", nargs=5, default=["2c", "7h", "Qs", "9d", "3c"])
    parser.add_argument("--pot", type=float, default=100.0)
    parser.add_argument("--stack", type=float, default=300.0)
    parser.add_argument("--buckets", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=20000)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    game = RiverSubgame(board=args.board, pot=args.pot, stack=args.stack, buckets=args.buckets)
    solver = game.solve(iterations=args.iterations, device=args.device)
    label = hashlib.sha1("|".join(args.board).encode()).hexdigest()[:8]
    out = args.out or DATA / "river" / f"{label}_p{int(args.pot)}_k{args.buckets}.npz"
    data = game.export(solver, out)
    print(
        json.dumps(
            dict(
                board=args.board,
                buckets=args.buckets,
                public_nodes=solver.stats()["public_nodes"],
                average_value=solver.average_value(),
                exploitability=solver.exploitability(),
                exploitability_pct_pot=100 * solver.exploitability() / (args.pot / 2),
                table_bytes=int(sum(v.nbytes for v in data.values())),
                out=str(out),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
