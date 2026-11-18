"""Shared feature schema and compact baseline policy; no hidden-card inputs."""

import numpy as np


def features(equity, street, seat, pot, cost, stack, fold_rate, aggression):
    return np.array(
        [
            equity,
            street / 5,
            seat,
            pot / 800,
            cost / 400,
            stack / 400,
            cost / max(1, pot + cost),
            fold_rate,
            aggression,
            equity**2,
            1.0,
            cost > 2,
        ],
        dtype=np.float32,
    )


def teacher(x):
    e, street, seat, pot, cost, stack, odds, fold, agg, _, _, facing = x
    # Conservative equity discount is a heuristic, not a solved poker strategy.
    adjusted = (
        e ** (1 + min(1.5, cost / max(0.001, pot - cost)) * (0.5 if street == 0 else 1))
        if facing
        else e
    )
    if adjusted > 0.80:
        return 3
    if adjusted > 0.65 and cost <= pot:
        return 2
    if cost > 0:
        return 1 if adjusted > odds + 0.05 else 0
    return 1


class NumpyPolicy:
    """Linear softmax policy with the simple SGD update used by frontier_numpy."""

    def __init__(self, path):
        with np.load(path) as initial:
            self.w = initial["weight"].copy()
            self.b = initial["bias"].copy()
        self.base_w = self.w.copy()
        self.base_b = self.b.copy()

    def logits(self, x):
        return self.w @ x + self.b

    def update(self, x, action, adv, mask):
        z = self.logits(x)
        z[~mask] = -1e9
        q = np.exp(z - z.max())
        q /= q.sum()
        grad = -q
        grad[action] += 1
        self.w += 0.003 * (adv * grad[:, None] * x[None, :] - 0.02 * (self.w - self.base_w))
        self.b += 0.003 * (adv * grad - 0.02 * (self.b - self.base_b))
