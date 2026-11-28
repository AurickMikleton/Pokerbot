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

from blueprint import Blueprint
from clock_budget import ClockBudget
from policy import features
from preflop_chart import PreflopChart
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

# Optional file beside this script holding model.correction.state_dict().
RESIDUAL_CHECKPOINT = "pretrained.pt"
# Deployment plays the most likely action; offline collectors flip this on so
# rollouts explore and the importance ratios stay informative.
SAMPLE_ACTIONS = False
CHART_MODE = "sample"
POSTFLOP_MODE = "sample"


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
        self.chart = PreflopChart(root / "preflop_chart.npz")
        self.blueprint = Blueprint(root / "blueprint.npz", k=8, streets={5})
        self.preflop_decisions = 0
        self.preflop_hits = 0
        self.postflop_decisions = 0
        self.postflop_hits = 0
        torch.set_num_threads(1)
        self.net = ResidualPolicy(root / "initial.npz")
        checkpoint = root / RESIDUAL_CHECKPOINT
        if checkpoint.is_file():
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            self.net.correction.load_state_dict(state)

    def handle_new_round(self, g, s, a):
        self.raised = False

    def handle_round_over(self, g, t, a):
        if self.raised:
            self.bet_count += 1
            if t.deltas[a] > 0 and not t.previous_state.hands[1 - a]:
                self.fold_count += 1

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

    @staticmethod
    def street_info(state):
        """Count raises and detect a check in the current street history."""
        chain = []
        cur = state
        while cur is not None and getattr(cur, "street", None) == state.street:
            chain.append(cur)
            cur = cur.previous_state
        chain.reverse()
        raises = 0
        checked = False
        for previous, current in zip(chain, chain[1:]):
            actor = previous.button % 2
            if current.pips[actor] == previous.pips[actor]:
                checked = True
                continue
            checked = False
            facing = previous.pips[1 - actor] > previous.pips[actor]
            if facing and current.pips[actor] > max(previous.pips):
                raises += 1
        return raises, checked, len(chain) <= 1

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
        if s.street == 0:
            self.preflop_decisions += 1
            picked = self.chart.pick(
                s.pips, a, s.hands[a], legal, s.raise_bounds(), self.rng, mode=CHART_MODE
            )
            if picked is not None:
                action, _label = picked
                self.preflop_hits += 1
                if isinstance(action, RaiseAction):
                    self.raised = True
                return action
        else:
            self.postflop_decisions += 1
            raises, checked, root = self.street_info(s)
            picked = self.blueprint.pick(
                s.hands[a],
                s.deck[: s.street],
                s.street,
                pot,
                s.pips,
                a,
                raises,
                checked,
                root,
                legal,
                s.raise_bounds(),
                self.rng,
                mode=POSTFLOP_MODE,
            )
            if picked is not None:
                self.postflop_hits += 1
                if isinstance(picked, RaiseAction):
                    self.raised = True
                return picked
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
