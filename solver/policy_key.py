"""Shared lookup keys for the street blueprint and the runtime bot."""

RANKS = "23456789TJQKA"
SUITS = "cdhs"

LABELS = ("f", "c", "x", "b33", "b75", "b125", "r", "j")
CONTEXTS = (
    "root",
    "after_check",
    "open",
    "facing_small",
    "facing_medium",
    "facing_large",
    "facing_raise",
)


def classify_texture(board):
    """Six coarse board textures; the first matching class wins."""
    ranks = [RANKS.index(card[0]) for card in board]
    suits = [card[1] for card in board]
    counts = [ranks.count(rank) for rank in set(ranks)]
    if max(counts, default=0) >= 2:
        return "paired"
    if max(suits.count(suit) for suit in SUITS) >= 3:
        return "monotone"
    if max(suits.count(suit) for suit in SUITS) == 2:
        return "two_tone"
    unique = sorted(set(ranks))
    windows = [{low + offset for offset in range(5)} for low in range(9)]
    windows.append({0, 1, 2, 3, 12})
    if any(len(set(unique) & window) >= 3 for window in windows):
        return "connected"
    if max(ranks, default=-1) >= RANKS.index("Q"):
        return "high"
    return "low"


def classify_context(to_call, pot, raises, checked, history=""):
    if to_call <= 0:
        if not history:
            return "root"
        if checked:
            return "after_check"
        return "open"
    if raises > 0:
        return "facing_raise"
    ratio = to_call / max(1.0, pot)
    if ratio <= 0.5:
        return "facing_small"
    if ratio <= 1.0:
        return "facing_medium"
    return "facing_large"


def nearest_pot(pot, pots):
    return min(pots, key=lambda value: abs(value - pot))
