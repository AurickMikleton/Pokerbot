"""Explicit game tree for small two-player zero-sum games."""

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Node:
    kind: str  # "terminal" | "chance" | "decision"
    payoff: float = 0.0
    children: list = field(default_factory=list)
    probs: list = field(default_factory=list)
    player: int = -1
    infoset: tuple = ()
    actions: tuple = ()


@dataclass
class InfoSet:
    player: int
    n_actions: int
    regrets: np.ndarray
    strategy_sum: np.ndarray


def build_tree(game):
    """Build an explicit tree and the shared infoset registry."""
    infosets = {}
    root = _build(game, game.root(), infosets)
    return root, infosets


def _build(game, state, infosets):
    if game.is_terminal(state):
        return Node("terminal", payoff=float(game.payoff(state)))

    outcomes = game.chance(state)
    if outcomes is not None:
        children = [_build(game, child, infosets) for _, child in outcomes]
        return Node("chance", children=children, probs=[p for p, _ in outcomes])

    player = game.player(state)
    key = game.infoset(state)
    actions = tuple(game.actions(state))
    if key in infosets:
        info = infosets[key]
        assert info.player == player
        assert info.n_actions == len(actions)
    else:
        infosets[key] = InfoSet(
            player=player,
            n_actions=len(actions),
            regrets=np.zeros(len(actions)),
            strategy_sum=np.zeros(len(actions)),
        )
    children = [_build(game, game.child(state, action), infosets) for action in actions]
    return Node(
        "decision",
        player=player,
        infoset=key,
        actions=actions,
        children=children,
    )
