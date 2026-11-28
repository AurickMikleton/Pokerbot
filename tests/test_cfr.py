import numpy as np

from solver.cfr import CFRSolver
from solver.kuhn import KuhnGame
from solver.river import RiverToyGame
from solver.tree import build_tree


def solve(game, iterations):
    root, infosets = build_tree(game)
    solver = CFRSolver(root, infosets)
    solver.run(iterations)
    return solver


def test_kuhn_value_and_exploitability():
    solver = solve(KuhnGame(), 20000)
    value = solver.average_value()
    assert abs(value + 1.0 / 18.0) < 0.01, value
    assert solver.exploitability() < 0.01


def test_river_toy_converges_below_uniform():
    root, infosets = build_tree(RiverToyGame())
    uniform = CFRSolver(root, infosets).exploitability()
    solver = CFRSolver(root, infosets)
    solver.run(5000)
    assert solver.exploitability() < uniform
    assert solver.exploitability() < 0.02


def test_best_response_dominates_average_value():
    solver = solve(KuhnGame(), 2000)
    value0 = solver.average_value()
    assert solver.best_response(0) >= value0 - 1e-9
    assert solver.best_response(1) >= -value0 - 1e-9


def test_average_strategies_are_distributions():
    solver = solve(RiverToyGame(), 100)
    for key in solver.infosets:
        strategy = solver.average_strategy(key)
        assert np.isclose(strategy.sum(), 1.0)
        assert (strategy >= 0).all()
