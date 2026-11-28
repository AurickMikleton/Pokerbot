"""NumPy-only variant: greedy linear policy with in-game SGD, no PyTorch."""

import os

# Set before numerical-library imports. One thread, no background work.
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

import random
import time
from pathlib import Path

import eval7
import numpy as np

from clock_budget import ClockBudget
from policy import NumpyPolicy, features
from skeleton.actions import CallAction, CheckAction, FoldAction, RaiseAction
from skeleton.bot import Bot
from skeleton.runner import parse_args, run_bot
from skeleton.states import STARTING_STACK

POT_TOTAL = 2 * STARTING_STACK
EQUITY_SAMPLES = 160
EQUITY_BUDGET = 0.003
EQUITY_MARGIN = 0.001
MIN_REMAINING = 0.0003
RAISE_FRACTIONS = (0.5, 1.0)
MAX_TRACE = 8

POSTFLOP_RAISE_BIAS = -2.0
PASSIVE_RATIO = 0.04
STATION_FOLD_RATE = 0.35
ULTRA_FOLD_RATE = 0.78
ULTRA_BET_RATE = 0.10
ULTRA_RAISE_BIAS = 3.0
ULTRA_PREFLOP_BIAS = 1.0
ULTRA_EQUITY_DISCOUNT = 0.70
MID_FOLD_RATE = 0.60
MID_BET_RATE = 0.22
MID_BIAS = -0.5
PASSIVE_VALUE_SCALE = 2.0


class Player(Bot):
    def __init__(self):
        self.budget = ClockBudget()
        root = Path(__file__).resolve().parent
        self.rng = random.Random(int.from_bytes(os.urandom(8), "little"))
        self.fold_count = 3.0
        self.bet_count = 10.0
        self.aggressive = 3.0
        self.observed = 10.0
        self.trace = []
        self.mean = 0.0
        self.raised = False
        self.passive_now = False
        self.deck_names = [rank + suit for rank in "23456789TJQKA" for suit in "cdhs"]
        self.cards = {name: eval7.Card(name) for name in self.deck_names}
        self.net = NumpyPolicy(root / "initial.npz")

    def handle_new_round(self, g, s, a):
        self.trace = []
        self.raised = False

    def handle_round_over(self, g, t, a):
        started = self.budget.begin(g)
        try:
            self._learn(g, t, a)
        finally:
            self.budget.end(started)

    def _learn(self, g, t, a):
        if self.raised:
            self.bet_count += 1
            if t.deltas[a] > 0 and not t.previous_state.hands[1 - a]:
                self.fold_count += 1
        reward = t.deltas[a] / STARTING_STACK
        advantage = float(np.clip(reward - self.mean, -1, 1))
        self.mean = 0.99 * self.mean + 0.01 * reward
        # Update only in engine callbacks, never during the opponent's turn.
        if self.budget.available > ClockBudget.RESERVE + 2 and self.budget.remaining() > 0.002:
            if self.trace:
                self.trace = self.trace[-MAX_TRACE:]
                for x, action, mask in self.trace:
                    if self.budget.remaining() < MIN_REMAINING:
                        break
                    self.net.update(x, action, advantage / len(self.trace), mask)

    def equity(self, cards, board, budget):
        known = set(cards) | set(board)
        deck = [self.cards[name] for name in self.deck_names if name not in known]
        hole = [self.cards[card] for card in cards]
        shared = [self.cards[card] for card in board]
        draw_count = 2 + 5 - len(board)
        deadline = time.perf_counter() + budget
        total = 0.0
        samples = 0
        while samples < EQUITY_SAMPLES and time.perf_counter() < deadline:
            draw = self.rng.sample(deck, draw_count)
            full = shared + draw[2:]
            mine = eval7.evaluate(hole + full)
            theirs = eval7.evaluate(draw[:2] + full)
            total += 1 if mine > theirs else 0.5 if mine == theirs else 0
            samples += 1
        return total / samples if samples else 0.5

    def get_action(self, g, s, a):
        started = self.budget.begin(g)
        try:
            return self._get_action(g, s, a)
        finally:
            self.budget.end(started)

    def _get_action(self, g, s, a):
        legal = s.legal_actions()
        cost = s.pips[1 - a] - s.pips[a]
        pot = POT_TOTAL - sum(s.stacks)
        if self.budget.available <= ClockBudget.RESERVE or self.budget.remaining() < MIN_REMAINING:
            return self._fallback(legal)
        self.observed += 1
        self.aggressive += cost > 2
        bet_rate = self.aggressive / max(1.0, self.observed)
        fold_rate = self.fold_count / self.bet_count
        self.passive_now = bet_rate <= PASSIVE_RATIO and fold_rate <= STATION_FOLD_RATE
        budget = min(EQUITY_BUDGET, max(0.0, self.budget.remaining() - EQUITY_MARGIN))
        eq = self.equity(s.hands[a], s.deck[: s.street], budget)
        ultra = fold_rate > ULTRA_FOLD_RATE and bet_rate < ULTRA_BET_RATE
        if s.street > 0 and cost > 0 and ultra:
            eq *= ULTRA_EQUITY_DISCOUNT
        if self.budget.remaining() < MIN_REMAINING:
            return self._fallback(legal)
        x = features(eq, s.street, a, pot, cost, s.stacks[a], fold_rate, bet_rate)
        z = self.net.logits(x)
        if s.street > 0:
            bias = self._raise_bias(cost, ultra, bet_rate, fold_rate)
            z[2] += bias
            z[3] += bias
        elif ultra and cost <= 1:
            z[2] += ULTRA_PREFLOP_BIAS
            z[3] += ULTRA_PREFLOP_BIAS
        mask = np.array(
            [
                FoldAction in legal,
                CheckAction in legal or CallAction in legal,
                RaiseAction in legal,
                RaiseAction in legal,
            ]
        )
        z[~mask] = -1e9
        choice = int(np.argmax(z))
        self.trace.append((x, choice, mask))
        if choice == 0:
            return FoldAction()
        if choice == 1:
            return CheckAction() if CheckAction in legal else CallAction()
        lo, hi = s.raise_bounds()
        scale = PASSIVE_VALUE_SCALE if self.passive_now else 1.0
        target = s.pips[a] + cost + round(RAISE_FRACTIONS[choice - 2] * (pot + cost) * scale)
        self.raised = True
        return RaiseAction(max(lo, min(hi, target)))

    def _raise_bias(self, cost, ultra, bet_rate, fold_rate):
        if self.passive_now:
            return 0.0
        if cost <= 0 and ultra:
            return ULTRA_RAISE_BIAS
        if (
            not ultra
            and self.observed > 80
            and self.bet_count > 15
            and fold_rate < MID_FOLD_RATE
            and bet_rate > MID_BET_RATE
        ):
            return MID_BIAS
        return POSTFLOP_RAISE_BIAS

    @staticmethod
    def _fallback(legal):
        return CheckAction() if CheckAction in legal else FoldAction()


if __name__ == "__main__":
    run_bot(Player(), parse_args())
