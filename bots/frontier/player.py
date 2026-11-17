import os

# Set before numerical-library imports. No worker threads or background learning.
for key in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
    os.environ[key] = "1"

import random
import time
from pathlib import Path
import eval7
import numpy as np
from skeleton.actions import CallAction, CheckAction, FoldAction, RaiseAction
from skeleton.bot import Bot
from skeleton.runner import parse_args, run_bot

from clock_budget import ClockBudget
from policy import features

import torch
from hessian import Hessian

ADAPT = False
LEARNING_RATE = 1e-3
HESSIAN_DAMPING = 1.0
HESSIAN_CG_STEPS = 5
HESSIAN_CLOCK_RESERVE = 0.001
# Optional filename beside this script. Save only model.correction.state_dict().
RESIDUAL_CHECKPOINT = "pretrained.pt"


class ResidualPolicy(torch.nn.Module):
    def __init__(self, initial_path):
        super().__init__()
        self.baseline = torch.nn.Linear(12, 4)
        # Identical initial correction in every fresh game, even without a checkpoint.
        # Keep initialization independent of offline minibatch/action RNG state.
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(17)
            self.correction = torch.nn.Sequential(
                torch.nn.Linear(12, 6),
                torch.nn.ReLU(),
                torch.nn.Linear(6, 4),
            )
        with np.load(initial_path) as initial, torch.no_grad():
            self.baseline.weight.copy_(torch.from_numpy(initial["weight"]))
            self.baseline.bias.copy_(torch.from_numpy(initial["bias"]))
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
        self.trace = []
        self.mean = 0.0
        self.raised = False
        torch.set_num_threads(1)
        self.net = ResidualPolicy(root / "initial.npz")
        if RESIDUAL_CHECKPOINT is not None and (root / RESIDUAL_CHECKPOINT).is_file():
            state = torch.load(
                root / RESIDUAL_CHECKPOINT, map_location="cpu", weights_only=True
            )
            self.net.correction.load_state_dict(state)
        if ADAPT:
            self.trainable = tuple(self.net.correction.parameters())
            self.base = tuple(p.detach().clone() for p in self.trainable)
            self.optimizer = Hessian(
                self.net,
                lr=LEARNING_RATE,
                damping=HESSIAN_DAMPING,
                cg_steps=HESSIAN_CG_STEPS,
            )

    def handle_new_round(self, g, s, a):
        self.trace = []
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
            x = torch.from_numpy(np.stack([v[0] for v in self.trace]))
            actions = torch.tensor([v[1] for v in self.trace])
            masks = torch.from_numpy(np.stack([v[2] for v in self.trace]))

            def loss_fn():
                log_probs = self.net(x).masked_fill(~masks, -1e9).log_softmax(-1)
                policy_loss = -advantage * log_probs.gather(1, actions[:, None]).mean()
                anchor_loss = sum(
                    (p - initial).square().sum()
                    for p, initial in zip(self.trainable, self.base)
                )
                return policy_loss + 0.01 * anchor_loss

            def has_time():
                return self.budget.remaining() > HESSIAN_CLOCK_RESERVE

            self.optimizer.step_closure(loss_fn, has_time=has_time)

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
