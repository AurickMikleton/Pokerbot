import os

# Set before numerical-library imports. No worker threads or background learning.
for key in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
    os.environ[key] = "1"

import random
import time
from pathlib import Path
import numpy as np
import eval7
from skeleton.bot import Bot
from skeleton.actions import FoldAction, CallAction, CheckAction, RaiseAction
from skeleton.runner import run_bot, parse_args
from policy import features, NumpyPolicy
from clock_budget import ClockBudget

BACKEND = "torch"
ADAPT = True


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
        self.last_raise = False
        if BACKEND == "torch":
            import torch

            torch.set_num_threads(1)
            self.torch = torch
            self.net = torch.nn.Linear(12, 4)
            z = np.load(root / "initial.npz")
            with torch.no_grad():
                self.net.weight.copy_(torch.from_numpy(z["weight"]))
                self.net.bias.copy_(torch.from_numpy(z["bias"]))
            self.base = [v.detach().clone() for v in self.net.parameters()]
            self.optimizers = (
                torch.optim.Muon(
                    [self.net.weight],
                    lr=1e-3,
                    momentum=0.9,
                    weight_decay=0.0,
                ),
                torch.optim.SGD(
                    [self.net.bias],
                    lr=0.01,
                    momentum=0.9,
                ),
            )
            self.schedulers = tuple(
                torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer,
                    T_max=1000,  # T_max needs to be tuned or pinned to max games played
                    eta_min=1e-6,
                )
                for optimizer in self.optimizers
            )
        else:
            self.net = NumpyPolicy(root / "initial.npz")

    def handle_new_round(self, g, s, a):
        self.trace = []
        self.last_raise = False
        self.raised = False

    def handle_round_over(self, g, t, a):
        started = self.budget.begin(g)
        try:
            self._handle_round_over(g, t, a)
        finally:
            self.budget.end(started)

    def _handle_round_over(self, g, t, a):
        won = t.deltas[a] > 0
        shown = bool(t.previous_state.hands[1 - a])
        if self.raised:
            self.bet_count += 1
            if won and not shown:
                self.fold_count += 1
        reward = t.deltas[a] / 400
        advantage = float(np.clip(reward - self.mean, -1, 1))
        self.mean = 0.99 * self.mean + 0.01 * reward
        # Update only in engine callbacks, never during the opponent's turn.
        if ADAPT and self.budget.can_learn() and self.trace:
            self.trace = self.trace[-ClockBudget.MAX_TRACE :]
            if BACKEND == "torch":
                torch = self.torch
                x = torch.tensor(np.stack([v[0] for v in self.trace]))
                actions = torch.tensor([v[1] for v in self.trace])
                masks = torch.tensor(np.stack([v[2] for v in self.trace]))
                loss = (
                    -advantage
                    * self.net(x)
                    .masked_fill(~masks, -1e9)
                    .log_softmax(-1)
                    .gather(1, actions[:, None])
                    .mean()
                )
                loss = loss + 0.01 * sum(
                    (v - b).square().sum()
                    for v, b in zip(self.net.parameters(), self.base)
                )
                for optimizer in self.optimizers:
                    optimizer.zero_grad(set_to_none=True)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)

                for optimizer, scheduler in zip(self.optimizers, self.schedulers):
                    optimizer.step()
                    scheduler.step()
            else:
                for x, action, mask in self.trace:
                    self.net.update(x, action, advantage / len(self.trace), mask)

    def equity(self, cards, board, budget):
        known = set(cards + board)
        deck = [
            eval7.Card(r + s)
            for r in "23456789TJQKA"
            for s in "cdhs"
            if r + s not in known
        ]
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
        if (
            self.budget.available <= ClockBudget.RESERVE
            or self.budget.remaining() < 0.0003
        ):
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
        if BACKEND == "torch":
            with self.torch.no_grad():
                z = self.net(self.torch.from_numpy(x)).numpy().copy()
        else:
            z = self.net.logits(x)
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
        self.trace.append((x, choice, mask))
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
