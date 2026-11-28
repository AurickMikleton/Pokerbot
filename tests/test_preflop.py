import numpy as np
import pytest

from solver.preflop import (
    ALLIN,
    CHART_PATH,
    CLASS_COMBOS,
    CLASSES,
    CONTINUATION,
    NODES,
    PreflopGame,
    chart_lookup,
    class_index,
    class_weights,
    classify_preflop,
    hand_class,
    load_chart,
    solve_preflop,
)


def test_169_classes_and_weights():
    assert len(CLASSES) == 169
    assert sum(len(v) for v in CLASS_COMBOS.values()) == 1326
    weights = class_weights()
    assert abs(weights.sum() - 1.0) < 1e-12
    assert abs(weights[class_index(("As", "Ah"))] - 6 / 1326) < 1e-12
    assert hand_class("As", "Kd") == "AKo"
    assert hand_class("As", "Ks") == "AKs"


def test_classifier_covers_every_abstract_decision_node():
    for state, (player, pips, _actions) in NODES.items():
        assert classify_preflop(pips, player) == (player, pips), state


def test_continuation_and_allin_matrices_are_finite_and_zero_sum():
    equity = np.full((169, 169), 0.5, dtype=np.float32)
    game = PreflopGame(equity)
    for state in ALLIN | set(CONTINUATION):
        matrix = game.showdown_matrix(state)
        assert matrix.shape == (169, 169)
        assert np.isfinite(matrix).all()
    # With equal equity, all-in is exactly zero and folds are antisymmetric.
    assert np.allclose(game.showdown_matrix("r5r18jc"), 0.0)
    assert game.fold_payoff("f") == -1.0
    assert game.fold_payoff("cr6r18f") == 6.0


def test_chart_lookup_returns_a_distribution():
    if not CHART_PATH.is_file():
        pytest.skip("chart not built")
    chart = load_chart()
    found = chart_lookup(chart, (1, 2), 0)
    assert found is not None
    actions, strategy = found
    assert strategy.shape[0] == 169
    for row in strategy:
        assert abs(row.sum() - 1.0) < 1e-5
    assert chart_lookup(chart, (400, 2), 1) is None  # uncovered open-jam line


def test_small_solve_is_finite():
    solver, _game, _weights = solve_preflop(iterations=40, samples=20)
    assert np.isfinite(solver.average_value())
    assert solver.average_value() <= 0.0  # SB can always fold for -1
    assert solver.exploitability() < 0.5
