import numpy as np
import pytest
import torch

from solver.cfr import CFRSolver
from solver.gpu_cfr import GPUCFR
from solver.public_games import RiverBoard, SyntheticTree, ToyRiver
from solver.public_tree import build_public_tree
from solver.river import RiverToyGame
from solver.tree import build_tree


def solve_public(game, n0, n1, device, iterations):
    solver = GPUCFR(build_public_tree(game), n0, n1, device=device)
    solver.run(iterations)
    return solver


def test_public_toy_matches_explicit_tree():
    cpu = CFRSolver(*build_tree(RiverToyGame()))
    cpu.run(2000)
    public = solve_public(ToyRiver(), 3, 3, "cpu", 2000)
    assert abs(public.average_value() - cpu.average_value()) < 0.01
    assert public.exploitability() < 0.02
    assert cpu.exploitability() < 0.02


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_cuda_cpu_parity():
    cpu = solve_public(ToyRiver(), 3, 3, "cpu", 200)
    gpu = solve_public(ToyRiver(), 3, 3, "cuda", 200)
    for key in cpu.regrets:
        torch.testing.assert_close(
            cpu.average_strategy(key).cpu(), gpu.average_strategy(key).cpu(), atol=1e-3, rtol=1e-3
        )
    assert abs(cpu.average_value() - gpu.average_value()) < 0.005


def test_average_strategies_are_distributions():
    solver = solve_public(ToyRiver(), 3, 3, "cpu", 100)
    for key in solver.regrets:
        strategy = solver.average_strategy(key)
        np.testing.assert_allclose(strategy.sum(1).detach().numpy(), 1.0, atol=1e-6)


def test_synthetic_tree_smoke():
    solver = solve_public(SyntheticTree(3, 5), 5, 5, "cpu", 5)
    assert np.isfinite(solver.average_value())
    assert solver.stats()["decision_infosets"] == 7


def test_river_board_smoke():
    game = RiverBoard()
    solver = solve_public(game, game.classes, game.classes, "cpu", 3)
    assert np.isfinite(solver.average_value())
    assert solver.memory_bytes() > 0
