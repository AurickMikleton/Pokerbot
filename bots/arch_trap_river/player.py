"""Parameterized heuristic opponent archetype (development testing)."""

import os

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

import random
import time

import eval7

from clock_budget import ClockBudget
from skeleton.actions import CallAction, CheckAction, FoldAction, RaiseAction
from skeleton.bot import Bot
from skeleton.runner import parse_args, run_bot
from skeleton.states import STARTING_STACK

RANKS = "23456789TJQKA"
SUITS = "cdhs"
CHEN = {
    "A": 10.0, "K": 8.0, "Q": 7.0, "J": 6.0, "T": 5.0, "9": 4.5,
    "8": 4.0, "7": 3.5, "6": 3.0, "5": 2.5, "4": 2.0, "3": 1.5, "2": 1.0,
}


def chen(cards):
    (ra, sa), (rb, sb) = cards
    score = max(CHEN[ra], CHEN[rb])
    if ra == rb:
        return max(5.0, CHEN[ra] * 2)
    if sa == sb:
        score += 2.0
    gap = abs(RANKS.index(ra) - RANKS.index(rb)) - 1
    score -= {0: 0.0, 1: 1.0, 2: 2.0, 3: 3.0}.get(gap, 4.0)
    if gap <= 1 and max(RANKS.index(ra), RANKS.index(rb)) < RANKS.index("Q"):
        score += 1.0
    return score


PARAMS = {'open_tight': 10, 'open_loose': 8, 'open_weak': 6, 'iso': 8, 'threebet': 13, 'threebet_freq': 0.5, 'call_score': 8, 'cheap_call': 6, 'size': 0.7, 'river_size': 1.2, 'value': 0.65, 'aggression': 0.02, 'bluff': 0.01, 'bluff_max': 0.2, 'maniac': 0.0, 'trap': 0.95, 'raise_threshold': 0.72, 'call_margin': 0.03, 'river_raise_eq': 0.72, 'river_value_eq': 0.78, 'river_value_freq': 0.9}


class Player(Bot):
    def __init__(self):
        self.budget = ClockBudget()
        self.rng = random.Random(int.from_bytes(os.urandom(8), "little"))
        self.p = PARAMS
        self.fold_seen = 0
        self.bet_opps = 0
        self.bets_faced = 0
        self.decisions = 0
        self.bet_this_hand = False

    def handle_new_round(self, g, s, a):
        self.bet_this_hand = False

    def handle_round_over(self, g, t, a):
        if self.bet_this_hand:
            self.bet_opps += 1
            if t.deltas[a] > 0 and not t.previous_state.hands[1 - a]:
                self.fold_seen += 1

    def get_action(self, g, s, a):
        started = self.budget.begin(g)
        try:
            legal = s.legal_actions()
            if self.budget.remaining() < 0.0003 or self.budget.available <= ClockBudget.RESERVE:
                return CheckAction() if CheckAction in legal else FoldAction()
            self.decisions += 1
            if s.pips[1 - a] - s.pips[a] > 0:
                self.bets_faced += 1
            if s.street == 0:
                return self._preflop(s, a, legal)
            return self._postflop(s, a, legal)
        finally:
            self.budget.end(started)

    def _raise(self, s, a, fraction):
        self.bet_this_hand = True
        low, high = s.raise_bounds()
        cost = s.pips[1 - a] - s.pips[a]
        pot = 2 * STARTING_STACK - sum(s.stacks)
        target = s.pips[a] + cost + round(fraction * (pot + cost))
        return RaiseAction(max(low, min(high, target)))

    def _preflop(self, s, a, legal):
        p = self.p
        score = chen(s.hands[a])
        cost = s.pips[1 - a] - s.pips[a]
        if a == 0:
            if RaiseAction in legal:
                if score >= p["open_tight"]:
                    return self._raise(s, a, 1.5)
                if score >= p["open_loose"]:
                    return self._raise(s, a, 1.25)
                if score >= p["open_weak"]:
                    return self._raise(s, a, 1.0)
            return FoldAction() if FoldAction in legal else CheckAction()
        if cost <= 0:
            if score >= p["iso"] and RaiseAction in legal:
                return self._raise(s, a, 1.5)
            return CheckAction() if CheckAction in legal else CallAction()
        if score >= p["threebet"] and RaiseAction in legal and self.rng.random() < p["threebet_freq"]:
            return self._raise(s, a, 2.5)
        if score >= p["call_score"] or (score >= p["cheap_call"] and cost <= 4):
            return CallAction() if CallAction in legal else CheckAction()
        return FoldAction() if FoldAction in legal else CheckAction()

    def _equity(self, cards, board, budget):
        known = set(cards + board)
        deck = [
            eval7.Card(r + s)
            for r in RANKS
            for s in SUITS
            if r + s not in known
        ]
        hole = [eval7.Card(c) for c in cards]
        shared = [eval7.Card(c) for c in board]
        need = 5 - len(board)
        deadline = time.perf_counter() + budget
        total = 0.0
        n = 0
        while n < 400 and time.perf_counter() < deadline:
            draw = self.rng.sample(deck, 2 + need)
            full = shared + draw[2:]
            mine = eval7.evaluate(hole + full)
            theirs = eval7.evaluate(draw[:2] + full)
            total += 1 if mine > theirs else 0.5 if mine == theirs else 0
            n += 1
        return total / n if n else 0.5

    def _postflop(self, s, a, legal):
        p = self.p
        cost = s.pips[1 - a] - s.pips[a]
        pot = 2 * STARTING_STACK - sum(s.stacks)
        eq = self._equity(s.hands[a], s.deck[: s.street], min(0.003, max(0.0002, self.budget.remaining() - 0.0005)))
        size = p["river_size"] if s.street >= 5 else p["size"]
        fold_rate = (self.fold_seen + 1.0) / (self.bet_opps + 3.0)
        opp_aggr = self.bets_faced / max(1, self.decisions)
        bluff = min(0.7, max(0.01, p["bluff"] + p.get("bluff_adapt", 0.0) * (fold_rate - 0.35)))
        margin = max(0.0, p["call_margin"] - p.get("call_adapt", 0.0) * opp_aggr)

        if cost <= 0:
            if RaiseAction not in legal:
                return CheckAction()
            if self.rng.random() < p["maniac"]:
                return self._raise(s, a, size)
            if eq >= p["value"] and self.rng.random() < p["aggression"]:
                if self.rng.random() < p["trap"]:
                    return CheckAction()
                return self._raise(s, a, size)
            if s.street >= 5 and eq >= p.get("river_value_eq", 2.0):
                if self.rng.random() < p.get("river_value_freq", 0.0):
                    return self._raise(s, a, size)
            if eq < p["bluff_max"] and self.rng.random() < bluff:
                return self._raise(s, a, size)
            return CheckAction()

        # Facing a bet.
        if self.rng.random() < p["maniac"] and RaiseAction in legal:
            return self._raise(s, a, size)
        if eq >= p["raise_threshold"] and RaiseAction in legal:
            if s.street >= 5 and eq >= p.get("river_raise_eq", 2.0):
                return self._raise(s, a, size)
            if self.rng.random() < p["trap"]:
                return CallAction() if CallAction in legal else CheckAction()
            return self._raise(s, a, min(2.0, size + 0.5))
        if eq > cost / (pot + cost) + margin:
            return CallAction() if CallAction in legal else CheckAction()
        return FoldAction() if FoldAction in legal else CheckAction()


if __name__ == "__main__":
    run_bot(Player(), parse_args())
