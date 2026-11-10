"""Cooperative deadlines: no worker, signal handler, or background computation."""
import time

class ClockBudget:
    RESERVE = 10.0
    MAX_CALLBACK = 0.025
    MAX_TRACE = 8

    def __init__(self, now=None):
        self.now = now or time.perf_counter
        self.available = float('inf')
        self.deadline = 0.0
        self.max_callback = 0.0

    def begin(self, game):
        started = self.now()
        # Never replenish local time from a stale/rounded server-clock message.
        self.available = min(self.available, max(0.0, game.game_clock))
        hands_left = max(1, 3001-game.round_num)
        usable = max(0.0, self.available-self.RESERVE)
        allowance = min(self.MAX_CALLBACK, 0.7*usable/(hands_left*6))
        self.deadline = started + allowance
        return started

    def end(self, started):
        elapsed = max(0.0, self.now()-started)
        self.available = max(0.0, self.available-elapsed)
        self.max_callback = max(self.max_callback, elapsed)

    def remaining(self):
        return max(0.0, self.deadline-self.now())

    def can_learn(self):
        return self.available > self.RESERVE+2 and self.remaining() > .002
