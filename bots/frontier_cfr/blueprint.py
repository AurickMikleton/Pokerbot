"""Runtime lookup for the street-wise CFR blueprint."""

from pathlib import Path

import numpy as np

from buckets import bucket_board, percentile_bucket
from policy_key import (
    classify_context,
    classify_texture,
    nearest_pot,
)
from skeleton.actions import CallAction, CheckAction, FoldAction, RaiseAction


class Blueprint:
    def __init__(self, path, k=8, streets=None):
        path = Path(path)
        if not path.is_file():
            self.rows = {}
            self.strategies = None
            return
        with np.load(path) as data:
            self.strategies = data["strategies"]
            self.labels = [str(label) for label in data["labels"]]
            self.pots = [float(pot) for pot in data["pots"]]
            self.keys = [str(key) for key in data["keys"]]
            self.centroids = data.get("centroids")
            self.feature_mean = data.get("feature_mean")
            self.feature_std = data.get("feature_std")
        allowed = None if streets is None else {int(street) for street in streets}
        self.rows = {
            key: index
            for index, key in enumerate(self.keys)
            if allowed is None or int(key.split("|")[0]) in allowed
        }
        self.k = k
        self.tables = {}

    def table(self, board):
        board = tuple(board)
        if board not in self.tables:
            self.tables[board] = bucket_board(board, k=self.k, cache=False)
        return self.tables[board]

    def _lookup_row(self, street, texture, pot, context, player):
        pot_key = int(nearest_pot(pot, self.pots))
        key = f"{street}|{texture}|{pot_key}|{context}|{player}"
        return self.rows.get(key)

    def _lookup(self, street, texture, pot, context, player):
        row = self._lookup_row(street, texture, pot, context, player)
        if row is None:
            return None
        return self.strategies[row]

    def pick(
        self,
        cards,
        board,
        street,
        pot,
        pips,
        player,
        raises,
        checked,
        root,
        legal,
        bounds,
        rng,
        mode="sample",
    ):
        if self.strategies is None or not board:
            return None
        if self.centroids is not None:
            bucket = percentile_bucket(board, tuple(cards), k=self.k)
            row = self._lookup_row(
                street,
                classify_texture(board),
                max(1.0, pot - sum(pips)),
                classify_context(
                    pips[1 - player] - pips[player],
                    max(1.0, pot - sum(pips)),
                    raises,
                    checked,
                    "" if root else "x",
                ),
                player,
            )
            if row is None:
                return None
            # The percentile mapping uses the live board's own strength
            # distribution, which transfers better than fixed centroids.
        else:
            table = self.table(board)
            bucket = table.bucket(tuple(cards))
            if bucket < 0:
                return None
        initial_pot = max(1.0, pot - sum(pips))
        texture = classify_texture(board)
        context = classify_context(
            pips[1 - player] - pips[player], initial_pot, raises, checked, "" if root else "x"
        )
        strategy = self._lookup(street, texture, initial_pot, context, player)
        if strategy is None:
            return None
        probs = strategy[bucket]
        actions, weights = [], []
        for label, prob in zip(self.labels, probs):
            if prob <= 0:
                continue
            if label == "f" and FoldAction in legal:
                action = FoldAction()
            elif label == "c" and (CallAction in legal or CheckAction in legal):
                action = CheckAction() if CheckAction in legal else CallAction()
            elif label == "x" and CheckAction in legal:
                action = CheckAction()
            elif label in ("b33", "b75", "b125") and RaiseAction in legal:
                fraction = int(label[1:]) / 100.0
                target = pips[player] + (pips[1 - player] - pips[player])
                target += round(fraction * (pot + (pips[1 - player] - pips[player])))
                action = RaiseAction(max(int(bounds[0]), min(int(bounds[1]), int(target))))
            elif label == "r" and RaiseAction in legal:
                to_call = pips[1 - player] - pips[player]
                target = pips[player] + to_call + max(to_call, round(0.75 * (pot + to_call)))
                action = RaiseAction(max(int(bounds[0]), min(int(bounds[1]), int(target))))
            elif label == "j" and RaiseAction in legal:
                action = RaiseAction(int(bounds[1]))
            else:
                continue
            actions.append(action)
            weights.append(float(prob))
        if not actions or sum(weights) <= 0:
            return None
        if mode == "greedy":
            return actions[int(np.argmax(weights))]
        return actions[rng.choices(range(len(actions)), weights=weights)[0]]
