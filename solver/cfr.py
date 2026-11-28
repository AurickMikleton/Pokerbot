"""CFR+ solver and exact best-response/exploitability for small games."""

import itertools

import numpy as np


class CFRSolver:
    """Alternating CFR+ over an explicit tree with chance nodes.

    The average strategy is the only artifact intended for export.
    """

    def __init__(self, root, infosets):
        self.root = root
        self.infosets = infosets
        self.iteration = 0

    @staticmethod
    def _current_strategy(info):
        positive = np.maximum(info.regrets, 0.0)
        total = positive.sum()
        if total > 0:
            return positive / total
        return np.full(info.n_actions, 1.0 / info.n_actions)

    def average_strategy(self, key):
        info = self.infosets[key]
        total = info.strategy_sum.sum()
        if total > 0:
            return info.strategy_sum / total
        return np.full(info.n_actions, 1.0 / info.n_actions)

    def run(self, iterations):
        for _ in range(iterations):
            self.iteration += 1
            self._traverse(self.root, 1.0, 1.0, 1.0, 0)
            self._traverse(self.root, 1.0, 1.0, 1.0, 1)

    def _traverse(self, node, reach0, reach1, chance, update):
        if node.kind == "terminal":
            return node.payoff if update == 0 else -node.payoff
        if node.kind == "chance":
            return sum(
                prob * self._traverse(child, reach0, reach1, chance * prob, update)
                for prob, child in zip(node.probs, node.children)
            )

        info = self.infosets[node.infoset]
        strategy = self._current_strategy(info)
        if node.player == update:
            values = np.zeros(info.n_actions)
            for i, child in enumerate(node.children):
                if update == 0:
                    values[i] = self._traverse(child, reach0 * strategy[i], reach1, chance, update)
                else:
                    values[i] = self._traverse(child, reach0, reach1 * strategy[i], chance, update)
            node_value = float(strategy @ values)
            own = reach0 if update == 0 else reach1
            opponent = reach1 if update == 0 else reach0
            info.regrets = np.maximum(0.0, info.regrets + (values - node_value) * opponent * chance)
            info.strategy_sum += own * strategy
            return node_value

        node_value = 0.0
        for i, child in enumerate(node.children):
            if node.player == 0:
                value = self._traverse(child, reach0 * strategy[i], reach1, chance, update)
            else:
                value = self._traverse(child, reach0, reach1 * strategy[i], chance, update)
            node_value += strategy[i] * value
        return node_value

    def average_value(self):
        return self._average_value(self.root)

    def _average_value(self, node):
        if node.kind == "terminal":
            return node.payoff
        if node.kind == "chance":
            return sum(
                prob * self._average_value(child) for prob, child in zip(node.probs, node.children)
            )
        strategy = self.average_strategy(node.infoset)
        return sum(
            strategy[i] * self._average_value(child) for i, child in enumerate(node.children)
        )

    def _pure_value(self, node, player, pure):
        if node.kind == "terminal":
            return node.payoff if player == 0 else -node.payoff
        if node.kind == "chance":
            return sum(
                prob * self._pure_value(child, player, pure)
                for prob, child in zip(node.probs, node.children)
            )
        if node.player == player:
            return self._pure_value(node.children[pure[node.infoset]], player, pure)
        strategy = self.average_strategy(node.infoset)
        return sum(
            strategy[i] * self._pure_value(child, player, pure)
            for i, child in enumerate(node.children)
        )

    def best_response(self, player):
        keys = [key for key, info in self.infosets.items() if info.player == player]
        counts = [self.infosets[key].n_actions for key in keys]
        best = -float("inf")
        for combo in itertools.product(*[range(count) for count in counts]):
            pure = dict(zip(keys, combo))
            best = max(best, self._pure_value(self.root, player, pure))
        return best

    def exploitability(self):
        """NashConv / 2 for a two-player zero-sum game."""
        return (self.best_response(0) + self.best_response(1)) / 2.0
