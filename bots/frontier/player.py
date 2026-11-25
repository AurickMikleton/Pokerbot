"""Pretrained residual policy over Monte Carlo equity features."""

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

# Optional file beside this script holding model.correction.state_dict().
RESIDUAL_CHECKPOINT = "pretrained.pt"
# Deployment plays the most likely action; offline collectors flip this on so
# rollouts explore and the importance ratios stay informative.
SAMPLE_ACTIONS = False
# Measured calibration: the learned policy raises too often after the flop.
# A small logit penalty on both raise actions improved head-to-head results by
# ~2x the standard error across several seed sets; preflop stealing is unchanged.
POSTFLOP_RAISE_BIAS = -2.0
# Against an opponent that almost never bets, value betting beats that defensive
# calibration. 0.04 of decisions facing a bet cleanly separates passive bots
# (0.00) from aggressive ones (0.06-0.24) in measured games.
PASSIVE_RATIO = 0.04
# A true station never bets *and* does not fold. A tight opponent can also
# bet rarely, but its bets are strong and it folds to pressure; keep them apart.
STATION_FOLD_RATE = 0.35
# Ultra-tight opponents (rarely bet, fold almost every bet) are best attacked
# by stealing/bluffing; their few bets should be respected.
ULTRA_FOLD_RATE = 0.78
ULTRA_BET_RATE = 0.10
ULTRA_RAISE_BIAS = 3.0
ULTRA_PREFLOP_BIAS = 1.0
ULTRA_EQUITY_DISCOUNT = 0.70
# Fit-or-fold opponents (fold ~55%, bet ~25%) reward more aggression than
# the defensive calibration; stations and ultra-tight bots are excluded.
MID_FOLD_RATE = 0.60
MID_BET_RATE = 0.22
MID_BIAS = -0.5
# Value-bet bigger when the opponent does not fold: 2x the normal sizes.
PASSIVE_VALUE_SCALE = 2.0


class ResidualPolicy(torch.nn.Module):
    """Frozen linear baseline plus a small pretrained MLP correction."""

    def __init__(self, initial_path):
        super().__init__()
        self.baseline = torch.nn.Linear(12, 4)
        self.correction = torch.nn.Sequential(
            torch.nn.Linear(12, 6),
            torch.nn.ReLU(),
            torch.nn.Linear(6, 4),
        )
        with np.load(initial_path) as initial, torch.no_grad():
            self.baseline.weight.copy_(torch.from_numpy(initial["weight"]))
            self.baseline.bias.copy_(torch.from_numpy(initial["bias"]))
            # A zero output layer keeps a fresh residual at exactly the baseline.
            self.correction[-1].weight.zero_()
            self.correction[-1].bias.zero_()
        self.baseline.requires_grad_(False)

    def forward(self, x):
        return self.baseline(x) + self.correction(x)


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
        self.passive_now = False
        torch.set_num_threads(1)
        self.net = ResidualPolicy(root / "initial.npz")
        if RESIDUAL_CHECKPOINT and (root / RESIDUAL_CHECKPOINT).is_file():
            state = torch.load(root / RESIDUAL_CHECKPOINT, map_location="cpu", weights_only=True)
            self.net.correction.load_state_dict(state)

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

    def record(self, x, action, mask):
        """Hook for offline trajectory collectors; a no-op in the deployed bot."""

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
        self.passive_now = (
            self.aggressive / max(1.0, self.observed) <= PASSIVE_RATIO
            and self.fold_count / self.bet_count <= STATION_FOLD_RATE
        )
        budget = min(0.003, max(0.0, self.budget.remaining() - 0.001))
        eq = self.equity(s.hands[a], s.deck[: s.street], budget)
        ultra = (
            self.fold_count / self.bet_count > ULTRA_FOLD_RATE
            and self.aggressive / max(1.0, self.observed) < ULTRA_BET_RATE
        )
        if s.street > 0 and cost > 0 and ultra:
            eq *= ULTRA_EQUITY_DISCOUNT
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
        if s.street > 0:
            if self.passive_now:
                bias = 0.0
            elif cost <= 0 and ultra:
                bias = ULTRA_RAISE_BIAS
            elif (
                not ultra
                and self.observed > 80
                and self.bet_count > 15
                and self.fold_count / self.bet_count < MID_FOLD_RATE
                and self.aggressive / max(1.0, self.observed) > MID_BET_RATE
            ):
                bias = MID_BIAS
            else:
                bias = POSTFLOP_RAISE_BIAS
            z[2] += bias
            z[3] += bias
        elif ultra and cost <= 1:
            z[2] += ULTRA_PREFLOP_BIAS
            z[3] += ULTRA_PREFLOP_BIAS
        if SAMPLE_ACTIONS:
            probs = np.exp(z - z.max())
            probs /= probs.sum()
            choice = self.rng.choices(range(4), weights=probs)[0]
        else:
            choice = int(np.argmax(z))
        self.record(x, choice, mask)
        if choice == 0:
            return FoldAction()
        if choice == 1:
            return CheckAction() if CheckAction in legal else CallAction()
        lo, hi = s.raise_bounds()
        scale = PASSIVE_VALUE_SCALE if self.passive_now else 1.0
        target = s.pips[a] + cost + round((0.5 if choice == 2 else 1.0) * (pot + cost) * scale)
        self.raised = True
        return RaiseAction(max(lo, min(hi, target)))


if __name__ == "__main__":
    run_bot(Player(), parse_args())
