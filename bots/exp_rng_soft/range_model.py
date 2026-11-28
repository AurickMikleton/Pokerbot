"""Preflop hand-strength table and opponent range filtering for range-aware equity."""

import json
from pathlib import Path

import eval7

RANKS = "23456789TJQKA"
DECK = [rank + suit for rank in RANKS for suit in "cdhs"]
CATEGORY = {
    "High Card": 0,
    "Pair": 1,
    "Two Pair": 2,
    "Trips": 3,
    "Straight": 4,
    "Flush": 5,
    "Full House": 6,
    "Quads": 7,
    "Straight Flush": 8,
}


def class_name(first, second):
    """169-class name for two cards, e.g. AA, AKs, AKo."""
    if first[0] == second[0]:
        return first[0] + second[0]
    high, low = sorted((first[0], second[0]), key=RANKS.index, reverse=True)
    return high + low + ("s" if first[1] == second[1] else "o")


class RangeModel:
    """All 1,326 starting combos ranked by preflop equity vs a random hand."""

    def __init__(self, table_path):
        self.strength = json.loads(Path(table_path).read_text())
        self.cards = {name: eval7.Card(name) for name in DECK}
        self.combos = []
        for i, first in enumerate(DECK):
            for second in DECK[i + 1 :]:
                self.combos.append((first, second, self.strength[class_name(first, second)]))
        self.combos.sort(key=lambda combo: combo[2], reverse=True)

    @staticmethod
    def _flush_draw(cards):
        suits = [card[1] for card in cards]
        return any(suits.count(suit) == 4 for suit in "cdhs")

    @staticmethod
    def _straight_draw(cards):
        ranks = {RANKS.index(card[0]) for card in cards}
        windows = [{low + offset for offset in range(5)} for low in range(9)]
        windows.append({0, 1, 2, 3, 12})  # A-2-3-4-5
        return any(len(ranks & window) == 4 for window in windows)

    def candidates(self, known, top_fraction, board=(), aggressive=False):
        """Top-fraction combos (by preflop strength) that do not collide with known cards.

        With `aggressive`, postflop ranges keep made hands and, before the river,
        flush/straight draws. Returns a list of (card1, card2) strings.
        """
        limit = max(20, int(len(self.combos) * top_fraction))
        board_cards = [self.cards[card] for card in board]
        out = []
        for first, second, _strength in self.combos[:limit]:
            if first in known or second in known:
                continue
            if aggressive and board_cards:
                full = [self.cards[first], self.cards[second]] + board_cards
                category = CATEGORY[eval7.handtype(eval7.evaluate(full))]
                if category < CATEGORY["Pair"]:
                    draw = (
                        len(board) < 5
                        and (
                            self._flush_draw([first, second] + list(board))
                            or self._straight_draw([first, second] + list(board))
                        )
                    )
                    top_board = max(RANKS.index(card[0]) for card in board)
                    overcards = (
                        RANKS.index(first[0]) > top_board and RANKS.index(second[0]) > top_board
                    )
                    if not (draw or overcards):
                        continue
            out.append((first, second))
        return out
