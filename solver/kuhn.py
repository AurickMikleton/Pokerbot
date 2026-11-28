"""Kuhn poker, used to validate the CFR solver against its known value."""

CARDS = ("J", "Q", "K")
TERMINALS = {"kk", "bc", "bf", "kbc", "kbf"}


class KuhnGame:
    """Kuhn poker with a 1-chip ante and a 1-chip bet."""

    def root(self):
        return ("root",)

    def is_terminal(self, state):
        return state[0] == "deal" and state[3] in TERMINALS

    def chance(self, state):
        if state == ("root",):
            return [
                (1.0 / 6.0, ("deal", first, second, ""))
                for first in CARDS
                for second in CARDS
                if first != second
            ]
        return None

    def player(self, state):
        history = state[3]
        return 0 if history in ("", "kb") else 1

    def actions(self, state):
        history = state[3]
        return ("check", "bet") if history in ("", "k") else ("fold", "call")

    def child(self, state, action):
        _, first, second, history = state
        code = {"check": "k", "bet": "b", "fold": "f", "call": "c"}[action]
        return ("deal", first, second, history + code)

    def infoset(self, state):
        _, first, second, history = state
        player = self.player(state)
        card = first if player == 0 else second
        return (player, card, history)

    def payoff(self, state):
        """Payoff to player 0."""
        _, first, second, history = state
        if history == "bf":
            return 1.0
        if history == "kbf":
            return -1.0
        stake = 1.0 if history == "kk" else 2.0
        return stake if CARDS.index(first) > CARDS.index(second) else -stake
