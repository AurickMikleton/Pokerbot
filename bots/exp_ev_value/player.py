"""EV-first heads-up policy: Monte Carlo equity against an estimated range.

The bot estimates its showdown equity by simulating run-outs against a range
that narrows as the opponent shows aggression, then picks the action with the
highest expected value (fold = 0, call, or a raise size) using pot odds,
fold-equity statistics and the remaining stack.
"""

import os

# Set before numerical-library imports. One thread, no background work.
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
DECK = [rank + suit for rank in RANKS for suit in SUITS]
CARD = {name: eval7.Card(name) for name in DECK}

# Tuning constants.
MAX_SAMPLES = 4000
MIN_SAMPLES = 40
CALL_RANGE_FACTOR = 0.35
BET_FRACTIONS = (0.4, 0.7, 1.0, 1.2)

# Preflop (Chen score -> raise-to chips). 2 bb = 4 chips, 3 bb = 6 chips.
SB_OPEN = ((9.0, 6), (6.0, 5), (4.0, 4))
BB_3BET_SCORE = 12.0
BB_CALL_SCORE = 7.0
BB_CHEAP_CALL_SCORE = 5.0

CHEN = {
    "A": 10.0,
    "K": 8.0,
    "Q": 7.0,
    "J": 6.0,
    "T": 5.0,
    "9": 4.5,
    "8": 4.0,
    "7": 3.5,
    "6": 3.0,
    "5": 2.5,
    "4": 2.0,
    "3": 1.5,
    "2": 1.0,
}


def chen_score(cards):
    """Bill Chen's preflop hand score, adapted for heads-up play."""
    (rank_a, suit_a), (rank_b, suit_b) = cards
    score = max(CHEN[rank_a], CHEN[rank_b])
    if rank_a == rank_b:
        return max(5.0, CHEN[rank_a] * 2)
    if suit_a == suit_b:
        score += 2.0
    gap = abs(RANKS.index(rank_a) - RANKS.index(rank_b)) - 1
    score -= {0: 0.0, 1: 1.0, 2: 2.0, 3: 3.0}.get(gap, 4.0)
    high = max(RANKS.index(rank_a), RANKS.index(rank_b))
    if gap <= 1 and high < RANKS.index("Q"):
        score += 1.0
    return score


class Player(Bot):
    def __init__(self):
        self.budget = ClockBudget()
        self.rng = random.Random(int.from_bytes(os.urandom(8), "little"))
        self.combos = []
        for i, first in enumerate(DECK):
            for second in DECK[i + 1 :]:
                self.combos.append((chen_score((first, second)), first, second))
        self.combos.sort(key=lambda combo: -combo[0])
        # Opponent model: observed fold rate by (street, size bucket, facing bet).
        self.fold_stats = {}
        self.reset_hand()

    def reset_hand(self):
        self.width = 0.75
        self.last_street = None
        self.bet_on_last_street = False
        self.acted_preflop = False
        self.bets = []

    def handle_new_round(self, g, s, a):
        self.reset_hand()

    def handle_round_over(self, g, t, a):
        previous = t.previous_state
        shown = bool(previous.hands[1 - a])
        for bet in self.bets:
            stats = self.fold_stats.setdefault(bet, [0, 0])
            stats[1] += 1
        if t.deltas[a] > 0 and not shown and self.bets and self.bets[-1][0] == previous.street:
            self.fold_stats.setdefault(self.bets[-1], [0, 0])[0] += 1

    def get_action(self, g, s, a):
        started = self.budget.begin(g)
        try:
            return self._get_action(g, s, a)
        finally:
            self.budget.end(started)

    def _get_action(self, g, s, a):
        legal = s.legal_actions()
        if self.budget.available <= ClockBudget.RESERVE or self.budget.remaining() < 0.0003:
            return self._fallback(legal)
        if s.street == 0:
            return self._preflop(s, a, legal)
        return self._postflop(s, a, legal)

    @staticmethod
    def _fallback(legal):
        return CheckAction() if CheckAction in legal else FoldAction()

    # ---------------------------------------------------------------- preflop
    def _preflop(self, s, a, legal):
        cards = s.hands[a]
        score = chen_score(cards)
        to_call = s.pips[1 - a] - s.pips[a]
        if to_call > 2 or (a == 1 and to_call > 0):
            self.width = 0.24 if to_call <= 6 else 0.12
        elif a == 1:
            self.width = 0.80  # small blind limped

        if not self.acted_preflop:
            self.acted_preflop = True
            if a == 0:  # small blind opens
                for threshold, raise_to in SB_OPEN:
                    if score >= threshold:
                        return self._preflop_raise(s, a, legal, raise_to)
                return FoldAction() if FoldAction in legal else CheckAction()
            if to_call <= 0:  # small blind limped: attack or check
                if score >= 6.0:
                    return self._preflop_raise(s, a, legal, 6)
                return CheckAction() if CheckAction in legal else CallAction()
            if score >= BB_3BET_SCORE:
                return self._preflop_raise(s, a, legal, max(8, 3 * to_call))
            if score >= BB_CALL_SCORE or (score >= BB_CHEAP_CALL_SCORE and to_call <= 4):
                return CallAction() if CallAction in legal else CheckAction()
            return FoldAction() if FoldAction in legal else CheckAction()

        # Facing a re-raise after we already put money in: no more bluffing.
        if score >= 15.0 and RaiseAction in legal:
            return self._preflop_raise(s, a, legal, max(8, 3 * to_call))
        if score >= 9.0:
            return CallAction() if CallAction in legal else CheckAction()
        return FoldAction() if FoldAction in legal else CheckAction()

    # --------------------------------------------------------------- postflop
    def _postflop(self, s, a, legal):
        pot = 2 * STARTING_STACK - sum(s.stacks)
        to_call = max(0, s.pips[1 - a] - s.pips[a])
        if s.street != self.last_street:
            # The hand only reaches a new street if our previous bet was called,
            # which narrows the opponent's range.
            if self.last_street is not None and self.bet_on_last_street:
                self.width *= 0.60
            elif self.last_street is None and any(bet[0] == 0 for bet in self.bets):
                self.width = min(self.width, 0.55)
            self.last_street = s.street
            self.bet_on_last_street = False
        fraction = self._range_fraction(s, a, pot, to_call)
        equity, equity_called = self._equity(
            s.hands[a],
            s.deck[: s.street],
            fraction,
            max(0.03, fraction * CALL_RANGE_FACTOR),
        )
        return self._choose(s, a, legal, pot, to_call, equity, equity_called)

    def _range_fraction(self, s, a, pot, to_call):
        """Opponent range width implied by the betting so far."""
        width = self.width
        if to_call <= 0:
            return min(0.95, width)
        if s.pips[a] > 0:  # they raised our bet
            return max(0.05, width * 0.20)
        size = to_call / max(1.0, pot - to_call)
        if size <= 0.4:
            return max(0.05, width * 0.50)
        if size <= 1.0:
            return max(0.05, width * 0.35)
        return max(0.05, width * 0.25)

    def _candidates(self, known, fraction):
        limit = max(20, int(len(self.combos) * fraction))
        return [
            (first, second)
            for _, first, second in self.combos[:limit]
            if first not in known and second not in known
        ]

    @staticmethod
    def _connected(candidates, board_cards):
        """Keep hands that made at least a pair on this board (a calling range)."""
        connected = []
        for first, second in candidates:
            score = eval7.evaluate([CARD[first], CARD[second]] + board_cards)
            if eval7.handtype(score) != "High Card":
                connected.append((first, second))
        return connected

    def _equity(self, hole, board, fraction, called_fraction):
        """Equity against the current range and against a tighter calling range."""
        known = set(hole) | set(board)
        base = [card for card in DECK if card not in known]
        current = self._candidates(known, fraction) or self._candidates(known, 1.0)
        called = self._candidates(known, called_fraction) or current
        mine = [CARD[card] for card in hole]
        shared = [CARD[card] for card in board]
        if len(shared) >= 3:
            called = self._connected(called, shared) or called
        draw = 5 - len(board)
        deadline = time.perf_counter() + max(0.0004, self.budget.remaining() - 0.0006)
        total = called_total = 0.0
        samples = 0
        while samples < MAX_SAMPLES:
            if samples >= MIN_SAMPLES and time.perf_counter() >= deadline:
                break
            runout = self.rng.sample(base, draw) if draw else []
            opponent = current[self.rng.randrange(len(current))]
            caller = called[self.rng.randrange(len(called))]
            if draw and (
                opponent[0] in runout
                or opponent[1] in runout
                or caller[0] in runout
                or caller[1] in runout
            ):
                continue
            full = shared + [CARD[card] for card in runout]
            ours = eval7.evaluate(mine + full)
            theirs = eval7.evaluate([CARD[opponent[0]], CARD[opponent[1]]] + full)
            calls = eval7.evaluate([CARD[caller[0]], CARD[caller[1]]] + full)
            total += 1 if ours > theirs else 0.5 if ours == theirs else 0
            called_total += 1 if ours > calls else 0.5 if ours == calls else 0
            samples += 1
        if not samples:
            return 0.5, 0.5
        return total / samples, called_total / samples

    def _choose(self, s, a, legal, pot, to_call, equity, equity_called):
        stack = s.stacks[a]
        if to_call <= 0:
            best_ev, best = equity * pot, ("check", 0)
        else:
            call = min(to_call, stack)
            call_ev = equity * pot - (1.0 - equity) * call
            best_ev, best = (call_ev, ("call", 0))
            if call_ev <= 0:
                best_ev, best = (0.0, ("fold", 0))
        if RaiseAction in legal and (equity_called > 0.55 or equity > 0.60):
            low, high = s.raise_bounds()
            base = s.pips[a] + to_call
            sizes = set()
            for fraction in BET_FRACTIONS:
                sizes.add(max(low, min(high, base + round(fraction * (pot + to_call)))))
            # Shoving is only a sensible size when the effective stack is short.
            if high <= base + round(2.5 * (pot + to_call)):
                sizes.add(high)
            for target in sizes:
                added = target - s.pips[a]
                if added <= 0.25 * pot:
                    continue
                fold = self._fold_probability(s.street, added, pot, to_call > 0)
                ev = self._raise_ev(pot, to_call, added, equity_called, fold)
                if ev > best_ev + 1e-9:
                    best_ev, best = ev, ("raise", target)
        kind, amount = best
        if kind == "raise":
            self.bets.append((s.street, self._size_bucket(amount - s.pips[a], pot), to_call > 0))
            self.bet_on_last_street = True
        if kind == "fold":
            return FoldAction() if FoldAction in legal else CheckAction()
        if kind == "check":
            return CheckAction() if CheckAction in legal else CallAction()
        if kind == "call":
            return CallAction() if CallAction in legal else CheckAction()
        return RaiseAction(amount)

    @staticmethod
    def _raise_ev(pot, to_call, added, equity_called, fold):
        called_pot = pot + 2 * added - to_call
        return fold * pot + (1.0 - fold) * (equity_called * called_pot - added)

    # Fold-to-bet rates measured against the house bots, by size bucket.
    FOLD_PRIOR = {
        False: (0.12, 0.32, 0.52, 0.55, 0.45),
        True: (0.02, 0.04, 0.05, 0.05, 0.15),
    }
    PRIOR_WEIGHT = 12.0

    @staticmethod
    def _size_bucket(added, pot):
        size = added / max(1.0, pot)
        if size < 0.35:
            return 0
        if size < 0.60:
            return 1
        if size < 0.85:
            return 2
        if size < 1.20:
            return 3
        return 4

    def _fold_probability(self, street, added, pot, facing_bet):
        key = (street, self._size_bucket(added, pot), bool(facing_bet))
        folds, seen = self.fold_stats.get(key, (0, 0))
        prior = self.FOLD_PRIOR[bool(facing_bet)][key[1]]
        return (folds + prior * self.PRIOR_WEIGHT) / (seen + self.PRIOR_WEIGHT)

    def _preflop_raise(self, s, a, legal, target):
        if RaiseAction not in legal:  # opponent is all-in
            return CallAction() if CallAction in legal else CheckAction()
        low, high = s.raise_bounds()
        target = max(low, min(high, int(target)))
        pot = 2 * STARTING_STACK - sum(s.stacks)
        self.bets.append((0, self._size_bucket(target - s.pips[a], pot), False))
        return RaiseAction(target)


if __name__ == "__main__":
    run_bot(Player(), parse_args())
