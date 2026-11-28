"""In-memory preflop chart lookup with a conservative action mapper."""

from pathlib import Path

import numpy as np

from skeleton.actions import CallAction, CheckAction, FoldAction, RaiseAction


def classify_preflop(pips, player):
    """Mirror solver/preflop.py: nearest abstraction key or ``None`` (fallback)."""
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


class PreflopChart:
    """Load the exported average strategy and map it to engine actions."""

    def __init__(self, path, mode="sample"):
        path = Path(path)
        if not path.is_file():
            self.rows = {}
            self.strategies = None
            return
        with np.load(path) as data:
            self.classes = [str(name) for name in data["classes"]]
            self.index = {name: i for i, name in enumerate(self.classes)}
            self.strategies = data["strategies"]
            self.actions = [[str(a) for a in row] for row in data["actions"]]
            self.rows = {str(key): i for i, key in enumerate(data["keys"])}
        self.mode = mode

    @staticmethod
    def _class_name(cards):
        ranks = "23456789TJQKA"
        first, second = cards
        if first[0] == second[0]:
            return first[0] + second[0]
        high, low = sorted((first[0], second[0]), key=ranks.index, reverse=True)
        return high + low + ("s" if first[1] == second[1] else "o")

    def _labels(self, key, cards):
        row = self.rows.get(f"{key[0]}:{key[1][0]},{key[1][1]}")
        if row is None or self.strategies is None:
            return None
        class_index = self.index.get(self._class_name(cards))
        if class_index is None:
            return None
        labels = self.actions[row]
        probs = self.strategies[row][class_index]
        return labels, probs

    def pick(self, pips, player, cards, legal, bounds, rng, mode=None):
        """Return ``(engine_action, label)`` or ``None`` to use the fallback policy."""
        key = classify_preflop(pips, player)
        if key is None:
            return None
        found = self._labels(key, cards)
        if found is None:
            return None
        labels, probs = found
        actions = []
        weights = []
        for label, prob in zip(labels, probs):
            if not label:
                continue
            if label == "f":
                legal_now = FoldAction in legal
                action = FoldAction()
            elif label == "c":
                legal_now = CallAction in legal
                action = CallAction()
            elif label == "x":
                legal_now = CheckAction in legal
                action = CheckAction()
            elif label == "j":
                legal_now = RaiseAction in legal
                action = RaiseAction(int(bounds[1]))
            else:
                legal_now = RaiseAction in legal
                target = int(label[1:])
                action = RaiseAction(max(int(bounds[0]), min(int(bounds[1]), target)))
            if legal_now and prob > 0:
                actions.append((action, label))
                weights.append(float(prob))
        if not actions:
            return None
        total = sum(weights)
        if total <= 0:
            return None
        mode = mode or self.mode
        if mode == "greedy":
            choice = int(np.argmax(weights))
        else:
            choice = rng.choices(range(len(actions)), weights=weights)[0]
        return actions[choice]
