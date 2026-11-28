import sys
from pathlib import Path

import eval7

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bots/exp_rng_vpip"))

from range_model import CATEGORY, RangeModel, class_name


def test_table_and_combos():
    model = RangeModel(ROOT / "bots/exp_rng_vpip/preflop_strength.json")
    assert len(model.strength) == 169
    assert len(model.combos) == 1326
    assert model.strength["AA"] > model.strength["KK"] > model.strength["72o"]
    assert all(a[2] >= b[2] for a, b in zip(model.combos, model.combos[1:]))
    assert class_name("As", "Ah") == "AA"
    assert class_name("As", "Ks") == "AKs"
    assert class_name("As", "Kd") == "AKo"


def test_candidates_filter_known_cards_and_top_fraction():
    model = RangeModel(ROOT / "bots/exp_rng_vpip/preflop_strength.json")
    known = {"As", "Kd"}
    candidates = model.candidates(known, 0.10)
    assert 0 < len(candidates) <= 132
    assert all(first not in known and second not in known for first, second in candidates)
    assert len(candidates) < len(model.candidates(known, 1.0))


def test_aggressive_ranges_keep_made_hands_and_draws():
    model = RangeModel(ROOT / "bots/exp_rng_vpip/preflop_strength.json")
    flop = ["2c", "7h", "Qs"]
    candidates = model.candidates({"As", "Kd"}, 0.5, board=flop, aggressive=True)
    assert candidates
    for first, second in candidates:
        full = [model.cards[first], model.cards[second]] + [model.cards[card] for card in flop]
        category = CATEGORY[eval7.handtype(eval7.evaluate(full))]
        draw = model._flush_draw([first, second] + flop) or model._straight_draw(
            [first, second] + flop
        )
        assert category >= CATEGORY["Pair"] or draw

    river = ["2c", "7h", "Qs", "9d", "3c"]
    for first, second in model.candidates({"As", "Kd"}, 0.5, board=river, aggressive=True):
        full = [model.cards[first], model.cards[second]] + [model.cards[card] for card in river]
        assert CATEGORY[eval7.handtype(eval7.evaluate(full))] >= CATEGORY["Pair"]


def test_experiment_copies_are_identical():
    first = ROOT / "bots/exp_rng_vpip"
    second = ROOT / "bots/exp_rng_vpip3"
    assert (first / "range_model.py").read_bytes() == (second / "range_model.py").read_bytes()
    assert (first / "preflop_strength.json").read_bytes() == (
        second / "preflop_strength.json"
    ).read_bytes()
