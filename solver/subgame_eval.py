"""Evaluate a solved subgame against a fixed, frontier-like bucket policy.

This is a covered-spot check for P2: the CFR average strategy is compared with
the 12-feature linear frontier policy (default postflop raise calibration) on
the same bucketed river game.  It is not a full-game arena result.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from solver.river_subgame import RiverSubgame

FRONTIER = Path(__file__).resolve().parents[1] / "bots" / "frontier"


def features(equity, street, seat, pot, cost, stack, fold_rate, aggression):
    pot_scale = 800.0
    stack_scale = 400.0
    return np.array(
        [
            equity,
            street / 5,
            seat,
            pot / pot_scale,
            cost / stack_scale,
            stack / stack_scale,
            cost / max(1, pot + cost),
            fold_rate,
            aggression,
            equity**2,
            1.0,
            cost > 2,
        ],
        dtype=np.float32,
    )


def frontier_logits(equity, spot, player):
    x = features(
        equity,
        1.0,
        player,
        spot.pot if hasattr(spot, "pot") else 100.0,
        spot.to_call,
        400.0,
        0.3,
        0.2,
    )
    with np.load(FRONTIER / "initial.npz") as data:
        z = data["weight"] @ x + data["bias"]
    z[2] += -2.0
    z[3] += -2.0
    return z


def frontier_policy(game, solver, player):
    """Return a per-bucket fixed action label for every decision state."""
    showdown = next(
        state
        for state, terminal in game.terminals.items()
        if terminal[0] == "showdown" and terminal[1] == 0
    )
    matrix = game.showdown_matrix(showdown).numpy()
    opponent = game.range1 if player == 0 else game.range0
    ev = matrix @ opponent if player == 0 else -(matrix.T @ game.range0)
    equity = np.clip(0.5 + ev / game.pot, 0.0, 1.0)
    choices = {}
    view = _SpotView(game.pot)
    for state, spot in game.spots.items():
        if spot.player != player:
            continue
        labels = game._actions_for(spot)
        view.to_call = spot.to_call
        selected = []
        for bucket in range(game.k):
            z = frontier_logits(equity[bucket], view, player)
            ranked = [i for i in np.argsort(-z) if i in (0, 1, 2, 3)]
            choice = None
            for index in ranked:
                if index == 0 and "f" in labels:
                    choice = "f"
                elif index == 1 and ("c" in labels or "x" in labels):
                    choice = "c" if "c" in labels else "x"
                elif index == 2:
                    target = "r" if spot.to_call > 0 else "b33"
                    choice = target if target in labels else None
                elif index == 3:
                    target = "j" if spot.to_call > 0 else "b125"
                    choice = target if target in labels else None
                if choice:
                    break
            if choice is None:
                choice = "x" if "x" in labels else ("c" if "c" in labels else "f")
            selected.append(choice)
        choices[state] = selected
    return choices


class _SpotView:
    def __init__(self, pot):
        self.to_call = 0
        self.pot = pot


def _value(game, solver, state, reach0, reach1, policy_player, choices):
    kind = game.kind(state)
    if kind == "fold":
        return np.full(len(reach0), game.fold_payoff(state) * reach1.sum())
    if kind == "showdown":
        return game.showdown_matrix(state).numpy() @ reach1
    spot = game.spots[state]
    labels = game.actions(state)
    if spot.player == policy_player:
        choice = choices[state]
        probs = np.array(
            [
                [1.0 if label == choice[bucket] else 0.0 for label in labels]
                for bucket in range(len(choice))
            ]
        )
    else:
        probs = solver.average_strategy((spot.player, state)).detach().numpy()
    values = []
    if spot.player == 0:
        for index, label in enumerate(labels):
            child = game.child(state, label)
            values.append(
                _value(
                    game, solver, child, reach0 * probs[:, index], reach1, policy_player, choices
                )
            )
    else:
        for index, label in enumerate(labels):
            child = game.child(state, label)
            values.append(
                _value(
                    game, solver, child, reach0, reach1 * probs[:, index], policy_player, choices
                )
            )
    if spot.player == 0:
        return (probs * np.stack(values, axis=1)).sum(axis=1)
    return np.stack(values, axis=1).sum(axis=1)


def policy_value(game, solver, policy_player, choices):
    value = _value(game, solver, game.root(), game.range0, game.range1, policy_player, choices)
    return float(game.range0 @ value)


def evaluate(game, solver, iterations):
    baseline0 = frontier_policy(game, solver, 0)
    baseline1 = frontier_policy(game, solver, 1)
    solver_vs_base = policy_value(game, solver, 1, baseline1)
    base_vs_solver = policy_value(game, solver, 0, baseline0)
    advantage = solver_vs_base - base_vs_solver
    return dict(
        solver_value=float(solver.average_value()),
        exploitability=float(solver.exploitability()),
        solver_vs_baseline_chips=solver_vs_base,
        baseline_vs_solver_chips=base_vs_solver,
        advantage_chips=advantage,
        advantage_bb_per_100=advantage * 50.0,
        iterations=iterations,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--board", nargs=5, default=["Kh", "Qh", "7c", "2s", "3d"])
    parser.add_argument("--pot", type=float, default=100.0)
    parser.add_argument("--buckets", type=int, default=8)
    parser.add_argument("--iterations", type=int, default=3000)
    args = parser.parse_args()
    game = RiverSubgame(board=args.board, pot=args.pot, buckets=args.buckets)
    solver = game.solve(iterations=args.iterations)
    print(json.dumps(evaluate(game, solver, args.iterations), indent=2))


if __name__ == "__main__":
    main()
