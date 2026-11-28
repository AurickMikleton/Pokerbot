"""Public betting tree for vectorized, GPU-friendly CFR."""

from dataclasses import dataclass, field

import torch


@dataclass
class PublicNode:
    kind: str  # "decision" | "fold" | "showdown" | "chance"
    player: int = -1
    key: tuple = ()
    actions: tuple = ()
    children: list = field(default_factory=list)
    probs: tuple = ()
    fold_payoff: float = 0.0  # to player 0
    matrix: torch.Tensor | None = None  # [n0, n1], payoff to player 0


def build_public_tree(game):
    return _build(game, game.root())


def _build(game, state):
    kind = game.kind(state)
    if kind == "fold":
        return PublicNode("fold", fold_payoff=float(game.fold_payoff(state)))
    if kind == "showdown":
        return PublicNode("showdown", matrix=game.showdown_matrix(state))
    if kind == "chance":
        outcomes = game.chance(state)
        return PublicNode(
            "chance",
            children=[_build(game, child) for _, child in outcomes],
            probs=tuple(prob for prob, _ in outcomes),
        )
    player = game.player(state)
    actions = tuple(game.actions(state))
    return PublicNode(
        "decision",
        player=player,
        key=(player, game.key(state)),
        actions=actions,
        children=[_build(game, game.child(state, action)) for action in actions],
    )


def to_device(node, device, dtype, cache=None):
    """Copy a tree to a device/dtype, sharing repeated matrices once."""
    if cache is None:
        cache = {}
    if node.kind == "showdown":
        key = id(node.matrix)
        if key not in cache:
            cache[key] = node.matrix.to(device=device, dtype=dtype)
        return PublicNode("showdown", matrix=cache[key])
    if node.kind == "fold":
        return PublicNode("fold", fold_payoff=node.fold_payoff)
    if node.kind == "chance":
        return PublicNode(
            "chance",
            children=[to_device(child, device, dtype, cache) for child in node.children],
            probs=node.probs,
        )
    return PublicNode(
        "decision",
        player=node.player,
        key=node.key,
        actions=node.actions,
        children=[to_device(child, device, dtype, cache) for child in node.children],
    )


def count_nodes(node):
    if node.kind == "decision":
        return 1 + sum(count_nodes(child) for child in node.children)
    if node.kind == "chance":
        return 1 + sum(count_nodes(child) for child in node.children)
    return 1


def matrix_bytes(node, seen=None):
    if seen is None:
        seen = set()
    if node.kind == "showdown":
        if id(node.matrix) in seen:
            return 0
        seen.add(id(node.matrix))
        return node.matrix.numel() * node.matrix.element_size()
    if node.kind in ("decision", "chance"):
        return sum(matrix_bytes(child, seen) for child in node.children)
    return 0
