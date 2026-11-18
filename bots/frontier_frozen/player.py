"""Frozen linear policy: identical features and sampling, no weight updates."""

import os

# Set before numerical-library imports. One thread, no background work.
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

import random
import time
from pathlib import Path

import eval7
import numpy as np
import torch

from clock_budget import ClockBudget
from policy import features
from skeleton.actions import CallAction, CheckAction, FoldAction, RaiseAction
from skeleton.bot import Bot
from skeleton.runner import parse_args, run_bot


class Player(Bot):
    def __init__(self):
        self.budget = ClockBudget()
        root = Path(__file__).resolve().parent
        self.rng = random.Random(int.from_bytes(os.urandom(8), "little"))
        self.fold_count = 3.0
        self.bet_count = 10.0
        self.aggressive = 3.0
        self.observed = 10.0
        self.raised = False
        torch.set_num_threads(1)
        self.net = torch.nn.Linear(12, 4)
        with np.load(root / "initial.npz") as initial, torch.no_grad():
            self.net.weight.copy_(torch.from_numpy(initial["weight"]))
            self.net.bias.copy_(torch.from_numpy(initial["bias"]))

    def handle_new_round(self, g, s, a):
        self.raised = False

    def handle_round_over(self, g, t, a):
        won = t.deltas[a] > 0
        shown = bool(t.previous_state.hands[1 - a])
        if self.raised:
            self.bet_count += 1
            if won and not shown:
                self.fold_count += 1

    def equity(self, cards, board, budget):
        known = set(cards + board)
        deck = [eval7.Card(r + s) for r in "23456789TJQKA" for s in "cdhs" if r + s not in known]
        hole = list(map(eval7.Card, cards))
        shared = list(map(eval7.Card, board))
        total = 0.0
        n = 0
        deadline = time.perf_counter() + budget
        while n < 160 and time.perf_counter() < deadline:
            draw = self.rng.sample(deck, 7 - len(board))
            full = shared + draw[2:]
            h = eval7.evaluate(hole + full)
            o = eval7.evaluate(draw[:2] + full)
            total += 1 if h > o else 0.5 if h == o else 0
            n += 1
        return total / n if n else 0.5

    def get_action(self, g, s, a):
        started = self.budget.begin(g)
        try:
            return self._get_action(g, s, a)
        finally:
            self.budget.end(started)

    def _get_action(self, g, s, a):
        legal = s.legal_actions()
        cost = s.pips[1 - a] - s.pips[a]
        pot = 800 - sum(s.stacks)
        if self.budget.available <= ClockBudget.RESERVE or self.budget.remaining() < 0.0003:
            return CheckAction() if CheckAction in legal else FoldAction()
        self.observed += 1
        self.aggressive += cost > 2
        budget = min(0.003, max(0.0, self.budget.remaining() - 0.001))
        eq = self.equity(s.hands[a], s.deck[: s.street], budget)
        if self.budget.remaining() < 0.0003:
            return CheckAction() if CheckAction in legal else FoldAction()
        x = features(
            eq,
            s.street,
            a,
            pot,
            cost,
            s.stacks[a],
            self.fold_count / self.bet_count,
            self.aggressive / self.observed,
        )
        with torch.no_grad():
            z = self.net(torch.from_numpy(x)).numpy()
        # Restrict policy support to legal actions; two raise sizes are raise-to totals.
        mask = np.array(
            [
                FoldAction in legal,
                CheckAction in legal or CallAction in legal,
                RaiseAction in legal,
                RaiseAction in legal,
            ]
        )
        z[~mask] = -1e9
        probs = np.exp(z - z.max())
        probs /= probs.sum()
        choice = self.rng.choices(range(4), weights=probs)[0]
        if choice == 0:
            return FoldAction()
        if choice == 1:
            return CheckAction() if CheckAction in legal else CallAction()
        lo, hi = s.raise_bounds()
        target = s.pips[a] + cost + round((0.5 if choice == 2 else 1.0) * (pot + cost))
        self.raised = True
        return RaiseAction(max(lo, min(hi, target)))


if __name__ == "__main__":
    run_bot(Player(), parse_args())
