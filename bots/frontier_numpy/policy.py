"""Feature schema and the NumPy linear policy used by frontier_numpy."""

import numpy as np

from skeleton.states import STARTING_STACK

POT_SCALE = 2 * STARTING_STACK
STACK_SCALE = STARTING_STACK


def features(equity, street, seat, pot, cost, stack, fold_rate, aggression):
    return np.array(
        [
            equity,
            street / 5,
            seat,
            pot / POT_SCALE,
            cost / STACK_SCALE,
            stack / STACK_SCALE,
            cost / max(1, pot + cost),
            fold_rate,
            aggression,
            equity**2,
            1.0,
            cost > 2,
        ],
        dtype=np.float32,
    )


class NumpyPolicy:
    """Linear softmax policy with the small SGD update used in-game."""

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
