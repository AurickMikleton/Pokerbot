"""Public-tree games used to validate and benchmark the GPU CFR engine."""

import itertools

import eval7
import torch

RANKS = "23456789TJQKA"
SUITS = "cdhs"
DECK = [rank + suit for rank in RANKS for suit in SUITS]


class ToyRiver:
    """Three abstract hand classes, one bet size; matches solver.river.RiverToyGame."""

    def __init__(self, classes=3):
        self.classes = classes
        self.matrix_checked = self._matrix(1.0)
        self.matrix_bet = self._matrix(3.0)

    def _matrix(self, stake):
        return torch.tensor(
            [
                [float((mine > theirs) - (mine < theirs)) * stake for theirs in range(self.classes)]
                for mine in range(self.classes)
            ],
            dtype=torch.float32,
        )

    def root(self):
        return ("",)

    def kind(self, state):
        history = state[0]
        if history in ("bf", "kbf"):
            return "fold"
        if history in ("kk", "bc", "kbc"):
            return "showdown"
        return "decision"

    def player(self, state):
        return 0 if state[0] in ("", "kb") else 1

    def key(self, state):
        return state[0]

    def actions(self, state):
        return ("check", "bet") if state[0] in ("", "k") else ("fold", "call")

    def child(self, state, action):
        code = {"check": "k", "bet": "b", "fold": "f", "call": "c"}[action]
        return (state[0] + code,)

    def fold_payoff(self, state):
        return 1.0 if state[0] == "bf" else -1.0

    def showdown_matrix(self, state):
        return self.matrix_checked if state[0] == "kk" else self.matrix_bet


class SyntheticTree:
    """Full binary public betting tree, used for throughput/memory benchmarks."""

    def __init__(self, depth, classes):
        self.depth = depth
        self.classes = classes
        ranks = torch.arange(classes, dtype=torch.float32)
        self.matrix = torch.sign(ranks[:, None] - ranks[None, :])

    def root(self):
        return (0, 0)

    def kind(self, state):
        return "showdown" if state[0] >= self.depth else "decision"

    def player(self, state):
        return state[0] % 2

    def key(self, state):
        return state

    def actions(self, state):
        return ("a", "b")

    def child(self, state, action):
        depth, path = state
        return (depth + 1, path * 2 + (0 if action == "a" else 1))

    def showdown_matrix(self, state):
        return self.matrix


class RiverBoard:
    """A real one-street river subgame on a fixed board.

    Combos come from the unseen deck; hand overlap is treated as impossible
    (payoff 0). This is a demo/benchmark of the GPU engine, not the final
    card-abstraction model.
    """

    def __init__(self, board=("2c", "7h", "Qs", "9d", "3c"), pot=2.0, bet=1.0):
        self.board = tuple(board)
        self.pot = pot
        self.bet = bet
        unseen = [card for card in DECK if card not in self.board]
        self.combos = list(itertools.combinations(unseen, 2))
        self.classes = len(self.combos)
        board_cards = [eval7.Card(card) for card in self.board]
        scores = torch.tensor(
            [eval7.evaluate([eval7.Card(a), eval7.Card(b)] + board_cards) for a, b in self.combos],
            dtype=torch.float32,
        )
        sign = torch.sign(scores[:, None] - scores[None, :])
        mask = torch.tensor(
            [1 << unseen.index(a) | 1 << unseen.index(b) for a, b in self.combos],
            dtype=torch.int64,
        )
        overlap = (mask[:, None] & mask[None, :]) != 0
        sign[overlap] = 0.0
        self.matrix_checked = sign * (pot / 2.0)
        self.matrix_bet = sign * (pot / 2.0 + bet)
        self.fold_value = pot / 2.0

    def root(self):
        return ("",)

    def kind(self, state):
        history = state[0]
        if history in ("bf", "kbf"):
            return "fold"
        if history in ("kk", "bc", "kbc"):
            return "showdown"
        return "decision"

    def player(self, state):
        return 0 if state[0] in ("", "kb") else 1

    def key(self, state):
        return state[0]

    def actions(self, state):
        return ("check", "bet") if state[0] in ("", "k") else ("fold", "call")

    def child(self, state, action):
        code = {"check": "k", "bet": "b", "fold": "f", "call": "c"}[action]
        return (state[0] + code,)

    def fold_payoff(self, state):
        return self.fold_value if state[0] == "bf" else -self.fold_value

    def showdown_matrix(self, state):
        return self.matrix_checked if state[0] == "kk" else self.matrix_bet
