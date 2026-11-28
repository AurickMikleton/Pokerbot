"""Street-level CFR with card buckets and a continuation value.

The river is solved exactly over bucket-aggregated showdowns.  Flop and turn
games end in a *continuation* terminal: a zero-sum, hand-quality-weighted
estimate of the next street's value.  This is the same style of approximation
as the preflop chart's flop continuation, and it keeps each street's public
tree small enough to solve in seconds.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import eval7
import numpy as np
import torch

from solver.buckets import bucket_board
from solver.gpu_cfr import GPUCFR
from solver.public_tree import build_public_tree

RANKS = "23456789TJQKA"
SUITS = "cdhs"
DECK = [rank + suit for rank in RANKS for suit in SUITS]
CARDS = {name: eval7.Card(name) for name in DECK}


@dataclass(frozen=True)
class Spot:
    history: str
    player: int
    contrib: tuple
    to_call: int
    raises: int
    checked: bool
    aggressor: int


class StreetGame:
    """A fixed-board betting street; ``terminal`` is ``showdown`` or ``continuation``."""

    def __init__(
        self,
        board,
        pot=100.0,
        stack=300.0,
        buckets=8,
        bet_fractions=(0.33, 0.75, 1.25),
        max_raises=2,
        range_top=(1.0, 1.0),
        terminal="showdown",
        continuation_bonus=0.02,
        position_bonus=0.01,
        cache=True,
    ):
        self.board = tuple(board)
        self.street = len(self.board)
        self.pot = float(pot)
        self.stack = float(stack)
        self.k = int(buckets)
        self.bet_fractions = tuple(bet_fractions)
        self.max_raises = int(max_raises)
        self.terminal = terminal
        self.continuation_bonus = float(continuation_bonus)
        self.position_bonus = float(position_bonus)
        self.table = bucket_board(self.board, k=self.k, cache=cache)
        self.combos = self.table.combos
        self.labels = self.table.labels
        self.n = len(self.combos)
        self.ranks = np.array(
            [
                eval7.evaluate([CARDS[c] for c in combo] + [CARDS[c] for c in self.board])
                for combo in self.combos
            ],
            dtype=np.float64,
        )
        masks = np.array(
            [(1 << DECK.index(a)) | (1 << DECK.index(b)) for a, b in self.combos],
            dtype=np.int64,
        )
        self.valid = (masks[:, None] & masks[None, :]) == 0
        self.sign = np.sign(self.ranks[:, None] - self.ranks[None, :]).astype(np.float64)
        self.sign[~self.valid] = 0.0
        self.quality = self._quality()
        self.r0 = self._combo_range(range_top[0])
        self.r1 = self._combo_range(range_top[1])
        onehot = np.zeros((self.n, self.k), dtype=np.float64)
        onehot[np.arange(self.n), self.labels] = 1.0
        self.onehot = onehot
        self.range0 = onehot.T @ self.r0
        self.range1 = onehot.T @ self.r1
        self.range0 /= max(self.range0.sum(), 1e-30)
        self.range1 /= max(self.range1.sum(), 1e-30)
        self.spots = {}
        self.terminals = {}
        self._build("", player=1, contrib=(0, 0), to_call=0, raises=0, checked=False, aggressor=-1)
        self.matrices = {}

    # ------------------------------------------------------------------ helpers
    def _quality(self):
        if self.street >= 5:
            score = self.ranks
        else:
            features = self.table.features
            score = features[:, 0].copy()
            if features.shape[1] >= 4:
                score += 0.15 * features[:, 1] + 0.10 * features[:, 2] + 0.05 * features[:, 3]
        centered = score - score.mean()
        return centered / (centered.std() + 1e-12)

    def _combo_range(self, top):
        if top >= 1.0:
            return np.full(self.n, 1.0 / self.n, dtype=np.float64)
        order = np.argsort(self.ranks)[::-1]
        keep = order[: max(1, int(self.n * top))]
        weights = np.zeros(self.n, dtype=np.float64)
        weights[keep] = 1.0
        return weights / weights.sum()

    def _build(self, history, player, contrib, to_call, raises, checked, aggressor):
        if to_call > 0:
            actions = ["f", "c"]
            if raises < self.max_raises and self.stack > max(contrib) + 1:
                actions.append("r")
            if self.stack > max(contrib) + 1:
                actions.append("j")
        else:
            actions = ["x"]
            if self.stack > max(contrib) + 1:
                actions += [f"b{int(round(f * 100))}" for f in self.bet_fractions]
                actions.append("j")
        self.spots[history] = Spot(
            history, player, tuple(contrib), int(to_call), raises, checked, aggressor
        )
        for action in actions:
            child = self._child(
                history, player, contrib, to_call, raises, checked, aggressor, action
            )
            if child is None:
                continue
            key = history + "/" + action
            if child[0] == "terminal":
                self.terminals[key] = child[1]
            else:
                self._build(key, *child[1:])

    def _child(self, history, player, contrib, to_call, raises, checked, aggressor, action):
        contrib = list(contrib)
        other = 1 - player
        if action == "f":
            return ("terminal", ("fold", player, aggressor))
        if action == "c":
            contrib[player] += to_call
            return ("terminal", ("showdown", int(contrib[0]), aggressor))
        if action == "x":
            if checked:
                return ("terminal", ("showdown", int(contrib[0]), aggressor))
            return ("node", other, tuple(contrib), 0, raises, True, aggressor)
        if action == "j":
            raise_to = int(round(self.stack))
        elif action.startswith("b"):
            raise_to = int(contrib[player]) + int(round(self.pot * int(action[1:]) / 100))
        elif action == "r":
            raise_to = (
                int(contrib[player])
                + to_call
                + max(to_call, int(round(0.75 * (self.pot + sum(contrib)))))
            )
        else:
            return None
        raise_to = min(int(self.stack), raise_to)
        if raise_to <= contrib[player]:
            return None
        contrib[player] = raise_to
        new_to_call = contrib[player] - contrib[other]
        if new_to_call <= 0:
            return None
        new_raises = raises + (1 if to_call > 0 else 0)
        return ("node", other, tuple(contrib), new_to_call, new_raises, False, player)

    def _actions_for(self, spot):
        if spot.to_call > 0:
            actions = ["f", "c"]
            if spot.raises < self.max_raises and self.stack > max(spot.contrib) + 1:
                actions.append("r")
            if self.stack > max(spot.contrib) + 1:
                actions.append("j")
            return actions
        actions = ["x"]
        if self.stack > max(spot.contrib) + 1:
            actions += [f"b{int(round(f * 100))}" for f in self.bet_fractions]
            actions.append("j")
        return actions

    # ------------------------------------------------------------------ game API
    def root(self):
        return ""

    def kind(self, state):
        if state in self.spots:
            return "decision"
        return "fold" if self.terminals[state][0] == "fold" else "showdown"

    def player(self, state):
        return self.spots[state].player

    def key(self, state):
        return self.spots[state].history

    def actions(self, state):
        return tuple(
            action
            for action in self._actions_for(self.spots[state])
            if state + "/" + action in self.terminals or state + "/" + action in self.spots
        )

    def child(self, state, action):
        return state + "/" + action

    def fold_payoff(self, state):
        folder = self.terminals[state][1]
        return self.pot / 2.0 if folder == 1 else -self.pot / 2.0

    def showdown_matrix(self, state):
        terminal = self.terminals[state]
        added, aggressor = terminal[1], terminal[2]
        key = (added, aggressor if self.terminal == "continuation" else -1)
        if key in self.matrices:
            return self.matrices[key]
        weights = self.r0[:, None] * self.r1[None, :] * self.valid
        payoff = self.sign * (self.pot / 2.0 + added)
        if self.terminal == "continuation":
            # Zero-sum, hand-quality-weighted continuation: the last aggressor
            # and the in-position BB get a small edge proportional to relative
            # hand quality.
            scale = self.continuation_bonus * (self.pot + 2.0 * added)
            edge = scale * (self.quality[:, None] - self.quality[None, :])
            if aggressor == 0:
                payoff = payoff + edge
            elif aggressor == 1:
                payoff = payoff - edge
            payoff = payoff - self.position_bonus * (self.pot + 2.0 * added) * (
                self.quality[:, None] - self.quality[None, :]
            )
        denom = self.onehot.T @ (weights @ self.onehot)
        numer = self.onehot.T @ ((weights * payoff) @ self.onehot)
        matrix = np.divide(numer, denom, out=np.zeros_like(numer), where=denom > 0)
        tensor = torch.as_tensor(matrix, dtype=torch.float32)
        self.matrices[key] = tensor
        return tensor

    # ------------------------------------------------------------------ solve/export
    def solve(self, iterations=5000, device="cpu", dtype=torch.float32):
        root = build_public_tree(self)
        solver = GPUCFR(
            root,
            self.k,
            self.k,
            device=device,
            dtype=dtype,
            r0=self.range0.astype(np.float32),
            r1=self.range1.astype(np.float32),
        )
        solver.run(iterations)
        return solver

    def export(self, solver, path):
        keys, actions, strategies = [], [], []
        width = max(4, max(len(self._actions_for(spot)) for spot in self.spots.values()))
        for history, spot in self.spots.items():
            strategy = solver.average_strategy((spot.player, history)).detach().cpu().numpy()
            labels = self._actions_for(spot)
            padded = np.zeros((self.k, width), dtype=np.float32)
            padded[:, : len(labels)] = strategy
            keys.append(f"{spot.player}:{history}")
            actions.append(list(labels) + [""] * (width - len(labels)))
            strategies.append(padded)
        data = dict(
            board=np.array(self.board),
            pot=np.float32(self.pot),
            stack=np.float32(self.stack),
            buckets=np.int32(self.k),
            combos=np.array(self.combos),
            labels=self.labels.astype(np.int16),
            range0=self.range0.astype(np.float32),
            range1=self.range1.astype(np.float32),
            keys=np.array(keys),
            actions=np.array(actions),
            strategies=np.stack(strategies).astype(np.float32),
            bet_fractions=np.array(self.bet_fractions, dtype=np.float32),
            max_raises=np.int32(self.max_raises),
            terminal=np.array(self.terminal),
            centroids=self.table.centroids.astype(np.float32),
            metadata=np.array(
                json.dumps(
                    dict(
                        board=list(self.board),
                        pot=self.pot,
                        stack=self.stack,
                        buckets=self.k,
                        bet_fractions=self.bet_fractions,
                        max_raises=self.max_raises,
                        terminal=self.terminal,
                        continuation_bonus=self.continuation_bonus,
                        position_bonus=self.position_bonus,
                        solver="solver/gpu_cfr.py public-tree CFR+",
                    )
                )
            ),
        )
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **data)
        return data
