"""Cooperative deadlines: no worker, signal handler or background computation."""

import time

from skeleton.states import NUM_ROUNDS


class ClockBudget:
    """Charges wall time to the engine clock and hands out short callbacks."""

    RESERVE = 10.0
    MAX_CALLBACK = 0.025

    def __init__(self, now=None):
        self.now = now or time.perf_counter
        self.available = float("inf")
        self.deadline = 0.0

    def begin(self, game):
        started = self.now()
        # Never replenish local time from a stale/rounded server-clock message.
        self.available = min(self.available, max(0.0, game.game_clock))
        hands_left = max(1, NUM_ROUNDS - game.round_num + 1)
        usable = max(0.0, self.available - self.RESERVE)
        allowance = min(self.MAX_CALLBACK, 0.7 * usable / (hands_left * 6))
        self.deadline = started + allowance
        return started

    def end(self, started):
        self.available = max(0.0, self.available - max(0.0, self.now() - started))

    def remaining(self):
        return max(0.0, self.deadline - self.now())
