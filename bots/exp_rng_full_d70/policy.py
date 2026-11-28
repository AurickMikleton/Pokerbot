"""Shared feature schema for the frontier bots; no hidden-card inputs."""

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
