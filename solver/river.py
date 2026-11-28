"""Toy river subgame: three abstract hand classes, one bet size.

The board is fixed by abstraction; a showdown compares class strength. Pot = 2,
bet = 2. Used to exercise CFR on a poker-like single-street game with private
information and chance.
"""

CLASSES = (0, 1, 2)
TERMINALS = {"kk", "bc", "bf", "kbc", "kbf"}


class RiverToyGame:
    def root(self):
        return ("root",)

    def is_terminal(self, state):
        return state[0] == "deal" and state[3] in TERMINALS

    def chance(self, state):
        if state == ("root",):
            return [
                (1.0 / 9.0, ("deal", mine, theirs, "")) for mine in CLASSES for theirs in CLASSES
            ]
        return None

    def player(self, state):
        history = state[3]
        return 0 if history in ("", "kb") else 1

    def actions(self, state):
        history = state[3]
        return ("check", "bet") if history in ("", "k") else ("fold", "call")

    def child(self, state, action):
        _, mine, theirs, history = state
        code = {"check": "k", "bet": "b", "fold": "f", "call": "c"}[action]
        return ("deal", mine, theirs, history + code)

    def infoset(self, state):
        _, mine, theirs, history = state
        player = self.player(state)
        hand = mine if player == 0 else theirs
        return (player, hand, history)

    def payoff(self, state):
        """Payoff to player 0, net of the current street's pot contribution."""
        _, mine, theirs, history = state
        if history == "bf":
            return 1.0
        if history == "kbf":
            return -1.0
        showdown = (mine > theirs) - (mine < theirs)
        if history == "kk":
            return float(showdown)
        # A called bet: the pot becomes 6, so the winner nets +3.
        return 3.0 * showdown
