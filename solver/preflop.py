"""Heads-up preflop CFR: 169 hand classes, fixed action abstraction, chart export.

The preflop tree ends in one of three terminal kinds:

* fold, with a constant payoff;
* all-in showdown, with the 169x169 preflop equity matrix;
* a flop continuation, with a 169x169 matrix that values the pot plus a small
  position/initiative adjustment (the approximation is documented in docs/cfr.md).

Only the average strategy is exported.  The runtime bot classifies an arbitrary
preflop state into one of the abstraction's ``(player, pips)`` keys, so opponent
raise sizes that are close to the abstraction still get a chart action.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import random
from dataclasses import dataclass
from pathlib import Path

import eval7
import numpy as np
import torch

from solver.gpu_cfr import GPUCFR
from solver.public_tree import build_public_tree

RANKS = "23456789TJQKA"
SUITS = "cdhs"
DECK = [rank + suit for rank in RANKS for suit in SUITS]
DATA = Path(__file__).resolve().parent / "data"
EQUITY_PATH = DATA / "preflop_equity.npz"
CHART_PATH = DATA / "preflop_chart.npz"


def hand_class(first: str, second: str) -> str:
    """Canonical 169-class name for two cards (e.g. ``AA``, ``AKs``, ``AKo``)."""
    if first[0] == second[0]:
        return first[0] + second[0]
    high, low = sorted((first[0], second[0]), key=RANKS.index, reverse=True)
    return high + low + ("s" if first[1] == second[1] else "o")


def all_combos():
    return [(DECK[i], DECK[j]) for i in range(len(DECK)) for j in range(i + 1, len(DECK))]


def class_combos():
    out = {}
    for first, second in all_combos():
        out.setdefault(hand_class(first, second), []).append((first, second))
    return {name: out[name] for name in sorted(out)}


CLASS_COMBOS = class_combos()
CLASSES = sorted(CLASS_COMBOS)
CLASS_INDEX = {name: index for index, name in enumerate(CLASSES)}


def class_index(cards) -> int:
    return CLASS_INDEX[hand_class(cards[0], cards[1])]


def class_weights():
    """Prior probability of each class, from the 1,326 physical combos."""
    counts = np.array([len(CLASS_COMBOS[name]) for name in CLASSES], dtype=np.float64)
    return counts / counts.sum()


# --------------------------------------------------------------------------- equity
_CARDS = {name: eval7.Card(name) for name in DECK}


def _eval_cards(names):
    return eval7.evaluate([_CARDS[name] for name in names])


def _pair_equity(args):
    i, j, samples, seed = args
    rng = random.Random(seed)
    first = CLASS_COMBOS[CLASSES[i]]
    second = CLASS_COMBOS[CLASSES[j]]
    total = 0.0
    done = 0
    while done < samples:
        a = first[rng.randrange(len(first))]
        b = second[rng.randrange(len(second))]
        if a[0] == b[0] or a[0] == b[1] or a[1] == b[0] or a[1] == b[1]:
            continue
        known = {a[0], a[1], b[0], b[1]}
        deck = [card for card in DECK if card not in known]
        board = rng.sample(deck, 5)
        mine = _eval_cards(a + tuple(board))
        theirs = _eval_cards(b + tuple(board))
        total += 1.0 if mine > theirs else 0.5 if mine == theirs else 0.0
        done += 1
    return i, j, total / samples


def build_preflop_equity(samples=800, seed=17, workers=24):
    """Monte Carlo all-in equity for every ordered class pair (win + half tie)."""
    tasks = [
        (i, j, samples, seed * 100003 + i * 169 + j)
        for i in range(len(CLASSES))
        for j in range(i + 1, len(CLASSES))
    ]
    equity = np.full((len(CLASSES), len(CLASSES)), 0.5, dtype=np.float64)
    if workers > 1:
        with mp.get_context("fork").Pool(workers) as pool:
            for i, j, value in pool.imap_unordered(_pair_equity, tasks, chunksize=64):
                equity[i, j] = value
                equity[j, i] = 1.0 - value
    else:
        for task in tasks:
            i, j, value = _pair_equity(task)
            equity[i, j] = value
            equity[j, i] = 1.0 - value
    np.fill_diagonal(equity, 0.5)
    DATA.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(EQUITY_PATH, classes=np.array(CLASSES), equity=equity.astype(np.float32))
    return equity.astype(np.float32)


def load_preflop_equity(samples=800, seed=17):
    if EQUITY_PATH.is_file():
        with np.load(EQUITY_PATH) as data:
            if list(data["classes"]) == CLASSES:
                return data["equity"].astype(np.float32)
    return build_preflop_equity(samples=samples, seed=seed)


# --------------------------------------------------------------------------- game
# Public decision nodes.  Keys are ``(player, (sb_in, bb_in))``; the same pips
# key merges the 2.5x and 3.5x 4-bet-jam branches at runtime.
NODES = {
    "": (0, (1, 2), ("f", "c", "r5", "r7")),
    "c": (1, (2, 2), ("x", "r6")),
    "cr6": (0, (2, 6), ("f", "c", "r18", "j")),
    "cr6r18": (1, (18, 6), ("f", "c", "j")),
    "cr6j": (1, (400, 6), ("f", "c")),
    "cr6r18j": (0, (18, 400), ("f", "c")),
    "r5": (1, (5, 2), ("f", "c", "r18")),
    "r5r18": (0, (5, 18), ("f", "c", "j")),
    "r5r18j": (1, (400, 18), ("f", "c")),
    "r7": (1, (7, 2), ("f", "c", "r18")),
    "r7r18": (0, (7, 18), ("f", "c", "j")),
    "r7r18j": (1, (400, 18), ("f", "c")),
}

TRANSITIONS = {
    ("", "f"): "f",
    ("", "c"): "c",
    ("", "r5"): "r5",
    ("", "r7"): "r7",
    ("c", "x"): "cx",
    ("c", "r6"): "cr6",
    ("cr6", "f"): "cr6f",
    ("cr6", "c"): "cr6c",
    ("cr6", "r18"): "cr6r18",
    ("cr6", "j"): "cr6j",
    ("cr6r18", "f"): "cr6r18f",
    ("cr6r18", "c"): "cr6r18c",
    ("cr6r18", "j"): "cr6r18j",
    ("cr6j", "f"): "cr6jf",
    ("cr6j", "c"): "cr6jc",
    ("cr6r18j", "f"): "cr6r18jf",
    ("cr6r18j", "c"): "cr6r18jc",
    ("r5", "f"): "r5f",
    ("r5", "c"): "r5c",
    ("r5", "r18"): "r5r18",
    ("r5r18", "f"): "r5r18f",
    ("r5r18", "c"): "r5r18c",
    ("r5r18", "j"): "r5r18j",
    ("r5r18j", "f"): "r5r18jf",
    ("r5r18j", "c"): "r5r18jc",
    ("r7", "f"): "r7f",
    ("r7", "c"): "r7c",
    ("r7", "r18"): "r7r18",
    ("r7r18", "f"): "r7r18f",
    ("r7r18", "c"): "r7r18c",
    ("r7r18", "j"): "r7r18j",
    ("r7r18j", "f"): "r7r18jf",
    ("r7r18j", "c"): "r7r18jc",
}

FOLD_PAYOFF = {
    "f": -1.0,
    "cr6f": -2.0,
    "cr6r18f": 6.0,
    "cr6jf": 6.0,
    "cr6r18jf": -18.0,
    "r5f": 2.0,
    "r5r18f": -5.0,
    "r5r18jf": 18.0,
    "r7f": 2.0,
    "r7r18f": -7.0,
    "r7r18jf": 18.0,
}

# (pot, last aggressor) for flop continuations; aggressor 0 = SB, 1 = BB, -1 = none.
CONTINUATION = {
    "cx": (4.0, -1),
    "cr6c": (12.0, 1),
    "cr6r18c": (36.0, 0),
    "r5c": (10.0, 0),
    "r7c": (14.0, 0),
    "r5r18c": (36.0, 1),
    "r7r18c": (36.0, 1),
}

ALLIN = {"cr6jc", "cr6r18jc", "r5r18jc", "r7r18jc"}


# The classifier maps arbitrary pips to one of the abstraction keys above.
# It is deliberately small: every branch is a range-overlap decision, not a
# lookup of exact raise sizes.
def classify_preflop(pips, player):
    """Return ``(player, pips)`` for the nearest abstraction node, or ``None``."""
    p0, p1 = int(pips[0]), int(pips[1])
    if player == 0:
        if p0 == 1 and p1 == 2:
            return (0, (1, 2))
        if p0 == 2 and 2 < p1 < 100:
            return (0, (2, 6))
        if p0 > 2 and p1 > p0:
            if p1 >= 100:
                return (0, (18, 400)) if p0 >= 18 else None
            return (0, (5, 18)) if p0 <= 6 else (0, (7, 18))
        if p0 == 18 and p1 >= 100:
            return (0, (18, 400))
        return None
    if player == 1:
        if p0 == 2 and p1 == 2:
            return (1, (2, 2))
        if p0 > 2 and p1 == 2:
            if p0 >= 100:
                return None  # open jams are outside the abstraction
            return (1, (5, 2)) if p0 <= 6 else (1, (7, 2))
        if p0 > p1 > 2:
            if p0 >= 100:
                if p1 == 6:
                    return (1, (400, 6))
                if p1 >= 18:
                    return (1, (400, 18))
                return None
            if p1 == 6:
                return (1, (18, 6))
            return None
        return None
    return None


@dataclass
class PreflopGame:
    equity: np.ndarray
    continuation_bonus: float = 0.02

    def __post_init__(self):
        self.matrices = {}
        self.equity_t = torch.as_tensor(self.equity, dtype=torch.float32)

    def root(self):
        return ""

    def kind(self, state):
        if state in NODES:
            return "decision"
        if state in ALLIN:
            return "showdown"
        if state in CONTINUATION:
            return "showdown"
        return "fold"

    def player(self, state):
        return NODES[state][0]

    def key(self, state):
        return NODES[state][1]

    def actions(self, state):
        return NODES[state][2]

    def child(self, state, action):
        return TRANSITIONS[(state, action)]

    def fold_payoff(self, state):
        return FOLD_PAYOFF[state]

    def showdown_matrix(self, state):
        if state in self.matrices:
            return self.matrices[state]
        if state in ALLIN:
            matrix = self.equity_t * 800.0 - 400.0
        else:
            pot, aggressor = CONTINUATION[state]
            # Zero-sum continuation value: preflop equity share of the pot plus
            # a small position/initiative adjustment.  BB acts last postflop.
            bonus = self.continuation_bonus * pot
            if aggressor == 0:
                bonus *= 0.0
            elif aggressor == 1:
                bonus *= -2.0
            else:
                bonus *= -1.0
            matrix = (self.equity_t - 0.5) * pot + bonus
        self.matrices[state] = matrix
        return matrix


def solve_preflop(iterations=20000, samples=800, seed=17, device="cpu"):
    equity = load_preflop_equity(samples=samples, seed=seed)
    game = PreflopGame(equity)
    weights = class_weights().astype(np.float32)
    solver = GPUCFR(
        build_public_tree(game),
        len(CLASSES),
        len(CLASSES),
        device=device,
        r0=weights,
        r1=weights,
    )
    solver.run(iterations)
    return solver, game, weights


def export_chart(solver, path=CHART_PATH, metadata=None):
    keys, actions, strategies = [], [], []
    for state, (player, pips, node_actions) in NODES.items():
        key = (player, pips)
        strategy = solver.average_strategy((player, pips)).detach().cpu().numpy()
        width = max(len(node_actions), 4)
        padded = np.zeros((len(CLASSES), width), dtype=np.float32)
        padded[:, : len(node_actions)] = strategy
        if key in keys:
            continue
        keys.append(key)
        actions.append(list(node_actions) + [""] * (width - len(node_actions)))
        strategies.append(padded)
    data = dict(
        classes=np.array(CLASSES),
        strategies=np.stack(strategies).astype(np.float32),
        actions=np.array(actions),
        keys=np.array([f"{player}:{p0},{p1}" for player, (p0, p1) in keys]),
        weights=class_weights().astype(np.float32),
        metadata=np.array(json.dumps(metadata or {})),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **data)
    return data


def load_chart(path=CHART_PATH):
    with np.load(path) as raw:
        return {name: raw[name] for name in raw.files}


def chart_lookup(chart, pips, player):
    """Return ``(actions, strategy)`` for a state, or ``None`` if uncovered."""
    key = classify_preflop(pips, player)
    if key is None:
        return None
    label = f"{key[0]}:{key[1][0]},{key[1][1]}"
    rows = np.flatnonzero(chart["keys"] == label)
    if not len(rows):
        return None
    row = int(rows[0])
    return list(chart["actions"][row]), chart["strategies"][row]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=20000)
    parser.add_argument("--equity-samples", type=int, default=800)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = parser.parse_args()
    solver, game, _weights = solve_preflop(
        iterations=args.iterations, samples=args.equity_samples, seed=args.seed, device=args.device
    )
    data = export_chart(
        solver,
        metadata=dict(
            iterations=args.iterations,
            equity_samples=args.equity_samples,
            seed=args.seed,
            solver="solver/gpu_cfr.py public-tree CFR+",
            continuation="equity share plus +/-2% pot position/initiative bonus",
            abstraction="2.5/3.5bb open, 6bb limp-raise, 9bb 3-bet, jam",
        ),
    )
    print(
        json.dumps(
            dict(
                decision_infosets=solver.stats()["decision_infosets"],
                average_value=solver.average_value(),
                exploitability=solver.exploitability(),
                chart_bytes=int(sum(v.nbytes for v in data.values())),
            ),
            indent=2,
        )
    )
    print(f"wrote {CHART_PATH}")


if __name__ == "__main__":
    main()
