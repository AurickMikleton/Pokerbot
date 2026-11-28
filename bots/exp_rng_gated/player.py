"""Greedy linear policy over Monte Carlo equity features."""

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
from range_model import RangeModel
from skeleton.actions import CallAction, CheckAction, FoldAction, RaiseAction
from skeleton.bot import Bot
from skeleton.runner import parse_args, run_bot
from skeleton.states import STARTING_STACK

POT_TOTAL = 2 * STARTING_STACK
EQUITY_SAMPLES = 160
EQUITY_BUDGET = 0.003
EQUITY_MARGIN = 0.001
MIN_REMAINING = 0.0003
# Two raise-to sizes: half pot and full pot.
RAISE_FRACTIONS = (0.5, 1.0)

# Measured deployment calibration; see bots/OPPONENTS.md and docs/results.md.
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

# Range-aware equity: blend uniform-random and opponent-range estimates.
RANGE_BLEND_PREFLOP = 0.75
RANGE_BLEND_BET = 0.75
RANGE_BLEND_CHECK = 0.75
RANGE_POSTFLOP_FILTER = False
TOP_LIMP = 0.80
TOP_CALL = 0.45
TOP_3BET = 0.08
TOP_UNKNOWN = 0.75
TOP_RAISE_MIN = 0.08
TOP_RAISE_MAX = 0.40

# Optional file beside this script holding model.correction.state_dict().
RESIDUAL_CHECKPOINT = "pretrained.pt"
# Deployment plays the most likely action; offline collectors flip this on so
# rollouts explore and the importance ratios stay informative.
SAMPLE_ACTIONS = False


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
        self.deck_names = [rank + suit for rank in "23456789TJQKA" for suit in "cdhs"]
        self.cards = {name: eval7.Card(name) for name in self.deck_names}
        self.range_model = RangeModel(root / "preflop_strength.json")
        self.pre_ops = 0.0
        self.pre_raises = 0.0
        self.pre_counted = False
        self.opp_raise_seen = False
        self.opp_top = None
        self.vpip_hands = 0.0
        self.vpip_ops = 0.0
        self.opp_vpip = None
        self.pre_raised = False
        self.cont_ops = 0.0
        self.cont_folds = 0.0
        torch.set_num_threads(1)
        self.net = ResidualPolicy(root / "initial.npz")
        checkpoint = root / RESIDUAL_CHECKPOINT
        if checkpoint.is_file():
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            self.net.correction.load_state_dict(state)

    def handle_new_round(self, g, s, a):
        self.raised = False
        self.pre_counted = False
        self.opp_raise_seen = False
        self.opp_top = None
        self.opp_vpip = None
        self.pre_raised = False

    def handle_round_over(self, g, t, a):
        if self.pre_raised:
            self.cont_ops += 1
            if (
                t.previous_state.street == 0
                and t.deltas[a] > 0
                and not t.previous_state.hands[1 - a]
            ):
                self.cont_folds += 1
        if self.opp_vpip is None:
            self.vpip_ops += 1
        if self.raised:
            self.bet_count += 1
            if t.deltas[a] > 0 and not t.previous_state.hands[1 - a]:
                self.fold_count += 1

    def equity(self, cards, board, budget, top_fraction, aggressive, blend):
        known = set(cards) | set(board)
        deck = [self.cards[name] for name in self.deck_names if name not in known]
        hole = [self.cards[card] for card in cards]
        shared = [self.cards[card] for card in board]
        ranged = (
            self.range_model.candidates(
                known,
                top_fraction,
                board=board if RANGE_POSTFLOP_FILTER else (),
                aggressive=aggressive and RANGE_POSTFLOP_FILTER,
            )
            if blend > 0
            else []
        )
        draw_count = 2 + 5 - len(board)
        deadline = time.perf_counter() + budget
        total_uniform = 0.0
        total_range = 0.0
        samples = 0
        ranged_samples = 0
        while samples < EQUITY_SAMPLES and time.perf_counter() < deadline:
            draw = self.rng.sample(deck, draw_count)
            full = shared + draw[2:]
            mine = eval7.evaluate(hole + full)
            theirs = eval7.evaluate(draw[:2] + full)
            total_uniform += 1 if mine > theirs else 0.5 if mine == theirs else 0
            if ranged:
                used = {str(card) for card in draw}
                opponent = None
                for _ in range(3):
                    candidate = ranged[self.rng.randrange(len(ranged))]
                    if candidate[0] not in used and candidate[1] not in used:
                        opponent = candidate
                        break
                if opponent is not None:
                    other = eval7.evaluate(
                        [self.cards[opponent[0]], self.cards[opponent[1]]] + full
                    )
                    total_range += 1 if mine > other else 0.5 if mine == other else 0
                    ranged_samples += 1
            samples += 1
        if not samples:
            return 0.5
        eq_uniform = total_uniform / samples
        if not ranged_samples:
            return eq_uniform
        return (1.0 - blend) * eq_uniform + blend * (total_range / ranged_samples)

    def _call_top(self):
        vpip = (self.vpip_hands + 2.0) / (self.vpip_ops + 4.0)
        return min(1.0, max(0.15, 0.15 + 0.9 * vpip))

    def _continuation_width(self):
        return 1.0 - (self.cont_folds + 1.0) / (self.cont_ops + 3.0)

    def _range_top(self, s, a, cost, pot):
        if s.street == 0:
            if not self.pre_counted:
                self.pre_ops += 1
                self.pre_counted = True
            if a == 1:
                if cost > 0:
                    if not self.opp_raise_seen:
                        self.pre_raises += 1
                        self.opp_raise_seen = True
                    pfr = (self.pre_raises + 1.0) / (self.pre_ops + 6.0)
                    self.opp_top = min(TOP_RAISE_MAX, max(TOP_RAISE_MIN, 0.05 + 1.5 * pfr))
                else:
                    self.opp_top = self._call_top()
            elif cost > 2:
                if not self.opp_raise_seen:
                    self.pre_raises += 1
                    self.opp_raise_seen = True
                self.opp_top = TOP_3BET
            return self.opp_top if self.opp_top is not None else TOP_UNKNOWN
        if self.opp_vpip is None:
            self.opp_vpip = not (a == 0 and pot <= 6)
            self.vpip_ops += 1
            if self.opp_vpip:
                self.vpip_hands += 1
        if self.opp_top is None:
            self.opp_top = 1.0 if (a == 0 and pot <= 6) else self._call_top()
        return self.opp_top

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
        pot = POT_TOTAL - sum(s.stacks)
        if self.budget.available <= ClockBudget.RESERVE or self.budget.remaining() < MIN_REMAINING:
            return self._fallback(legal)
        self.observed += 1
        self.aggressive += cost > 2
        bet_rate = self.aggressive / max(1.0, self.observed)
        fold_rate = self.fold_count / self.bet_count
        self.passive_now = bet_rate <= PASSIVE_RATIO and fold_rate <= STATION_FOLD_RATE
        budget = min(EQUITY_BUDGET, max(0.0, self.budget.remaining() - EQUITY_MARGIN))
        top = self._range_top(s, a, cost, pot)
        blend = (
            RANGE_BLEND_PREFLOP
            if s.street == 0
            else (RANGE_BLEND_BET if cost > 0 else RANGE_BLEND_CHECK)
        )
        if self._continuation_width() > 0.5:
            blend = 0.0
        eq = self.equity(s.hands[a], s.deck[: s.street], budget, top, cost > 0, blend)
        ultra = fold_rate > ULTRA_FOLD_RATE and bet_rate < ULTRA_BET_RATE
        if s.street > 0 and cost > 0 and ultra:
            eq *= ULTRA_EQUITY_DISCOUNT
        if self.budget.remaining() < MIN_REMAINING:
            return self._fallback(legal)
        x = features(eq, s.street, a, pot, cost, s.stacks[a], fold_rate, bet_rate)
        with torch.no_grad():
            z = self.net(torch.from_numpy(x)).numpy()
        if s.street > 0:
            bias = self._raise_bias(cost, ultra, bet_rate, fold_rate)
            z[2] += bias
            z[3] += bias
        elif ultra and cost <= 1:
            z[2] += ULTRA_PREFLOP_BIAS
            z[3] += ULTRA_PREFLOP_BIAS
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
        target = s.pips[a] + cost + round(RAISE_FRACTIONS[choice - 2] * (pot + cost) * scale)
        self.raised = True
        if s.street == 0:
            self.pre_raised = True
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
