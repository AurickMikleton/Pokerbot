"""Parameterized Monte Carlo opponent used to stress-test `frontier`."""

import os

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

import random
import time

import eval7

from skeleton.actions import CallAction, CheckAction, FoldAction, RaiseAction
from skeleton.bot import Bot
from skeleton.runner import parse_args, run_bot
from skeleton.states import BIG_BLIND, NUM_ROUNDS, STARTING_STACK

FULL_DECK = [str(card) for card in eval7.Deck().cards]
MAX_SIMULATIONS = 600
MIN_SIMULATIONS = 60
PARAMS = {'high': 0.8, 'mid': 0.65, 'high_size': 1.0, 'mid_size': 0.5, 'fold_margin': 0.05, 'pre_weight': 0.5, 'post_weight': 1.0, 'bluff_fold_rate': 0.55, 'bluff_size': 0.75, 'threebet': True, 'threebet_eq': 0.68}


def estimate_equity(my_cards, board, time_budget):
    known = set(my_cards) | set(board)
    deck = [eval7.Card(c) for c in FULL_DECK if c not in known]
    hole = [eval7.Card(c) for c in my_cards]
    shared = [eval7.Card(c) for c in board]
    to_deal = 5 - len(shared)
    deadline = time.perf_counter() + time_budget
    score, trials = 0.0, 0
    while trials < MAX_SIMULATIONS and (
        trials < MIN_SIMULATIONS or time.perf_counter() < deadline
    ):
        sample = random.sample(deck, 2 + to_deal)
        full_board = shared + sample[2:]
        mine = eval7.evaluate(hole + full_board)
        theirs = eval7.evaluate(sample[:2] + full_board)
        score += 1.0 if mine > theirs else 0.5 if mine == theirs else 0.0
        trials += 1
    return score / trials


class Player(Bot):
    def __init__(self):
        self.p = PARAMS
        self.bets_made = 0
        self.folds_to_our_bets = 0
        self.bet_this_hand = False

    def handle_new_round(self, game_state, round_state, active):
        self.bet_this_hand = False

    def handle_round_over(self, game_state, terminal_state, active):
        if self.bet_this_hand:
            self.bets_made += 1
            opp_cards = terminal_state.previous_state.hands[1 - active]
            if terminal_state.deltas[active] > 0 and not opp_cards:
                self.folds_to_our_bets += 1

    def opponent_fold_rate(self):
        return (self.folds_to_our_bets + 3) / (self.bets_made + 10)

    def time_budget(self, game_state):
        hands_left = max(1, NUM_ROUNDS - game_state.round_num + 1)
        return 0.6 * game_state.game_clock / (hands_left * 3)

    def bet(self, round_state, active, fraction):
        self.bet_this_hand = True
        legal = round_state.legal_actions()
        if RaiseAction not in legal:
            return CallAction() if CallAction in legal else CheckAction()
        min_raise, max_raise = round_state.raise_bounds()
        my_pip = round_state.pips[active]
        continue_cost = round_state.pips[1 - active] - my_pip
        pot = sum(STARTING_STACK - stack for stack in round_state.stacks)
        target = my_pip + continue_cost + int(fraction * (pot + continue_cost))
        return RaiseAction(max(min_raise, min(max_raise, target)))

    def get_action(self, game_state, round_state, active):
        p = self.p
        legal = round_state.legal_actions()
        street = round_state.street
        my_cards = round_state.hands[active]
        board = round_state.deck[:street]
        continue_cost = round_state.pips[1 - active] - round_state.pips[active]
        pot = sum(STARTING_STACK - stack for stack in round_state.stacks)

        equity = estimate_equity(my_cards, board, self.time_budget(game_state))
        if continue_cost > BIG_BLIND:
            bet_size = continue_cost / max(1, pot - continue_cost)
            weight = p["pre_weight"] if street == 0 else p["post_weight"]
            equity = equity ** (1 + weight * min(1.5, bet_size))
        pot_odds = continue_cost / (pot + continue_cost) if continue_cost > 0 else 0.0

        if (
            p.get("threebet")
            and street == 0
            and continue_cost > 0
            and equity >= p["threebet_eq"]
            and RaiseAction in legal
        ):
            return self.bet(round_state, active, 1.0)

        if p.get("trap") and equity >= p["trap_eq"] and street < 5:
            if CheckAction in legal:
                return CheckAction()
            return CallAction() if CallAction in legal else FoldAction()

        high, mid = p["high"], p["mid"]
        if p.get("adapt"):
            fold_rate = self.opponent_fold_rate()
            high -= 0.15 * (fold_rate - 0.4)
            mid -= 0.15 * (fold_rate - 0.4)

        if equity > high:
            return self.bet(round_state, active, p["high_size"])
        if equity > mid and continue_cost <= pot:
            return self.bet(round_state, active, p["mid_size"])
        if continue_cost > 0 and equity > pot_odds + p["fold_margin"]:
            return CallAction() if CallAction in legal else CheckAction()
        if CheckAction in legal:
            bluff_rate = p["bluff_fold_rate"]
            if p.get("adapt"):
                bluff_rate -= 0.3 * (self.opponent_fold_rate() - 0.4)
            if street == 5 and self.opponent_fold_rate() > bluff_rate and RaiseAction in legal:
                return self.bet(round_state, active, p["bluff_size"])
            return CheckAction()
        return FoldAction()


if __name__ == "__main__":
    run_bot(Player(), parse_args())
