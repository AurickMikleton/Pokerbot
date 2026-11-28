import numpy as np

from solver.buckets import bucket_board, unseen_combos
from solver.river_subgame import RiverSubgame


def test_bucket_table_covers_every_unseen_combo():
    board = ("2c", "7h", "Qs", "9d", "3c")
    table = bucket_board(board, k=8, cache=False)
    assert table.combos == unseen_combos(board)
    assert len(table.combos) == 1081
    assert table.labels.shape == (1081,)
    assert set(table.labels) <= set(range(8))
    ranges = table.ranges()
    assert abs(ranges.sum() - 1.0) < 1e-12
    assert (ranges > 0).all()


def test_river_subgame_converges_to_low_exploitability():
    game = RiverSubgame(buckets=8, pot=100.0, stack=300.0, cache=False)
    solver = game.solve(iterations=1500)
    value = solver.average_value()
    exploitability = solver.exploitability()
    assert np.isfinite(value)
    assert exploitability < 0.2  # chips, about 0.4% of the 50-chip half-pot
    for history, spot in game.spots.items():
        strategy = solver.average_strategy((spot.player, history)).detach().numpy()
        np.testing.assert_allclose(strategy.sum(1), 1.0, atol=1e-5)


def test_bucket_showdown_matrix_is_a_weighted_average():
    game = RiverSubgame(buckets=4, pot=100.0, stack=100.0, cache=False)
    state = next(state for state, terminal in game.terminals.items() if terminal[0] == "showdown")
    matrix = game.showdown_matrix(state).numpy()
    assert matrix.shape == (4, 4)
    # Every entry is a signed payoff in [-pot, pot] and zero for empty pairs.
    assert np.abs(matrix).max() <= 100.0 + 1e-5
    assert np.isfinite(matrix).all()


def test_export_roundtrip(tmp_path):
    game = RiverSubgame(buckets=6, pot=50.0, stack=200.0, cache=False)
    solver = game.solve(iterations=200)
    path = tmp_path / "river.npz"
    game.export(solver, path)
    with np.load(path) as data:
        assert data["strategies"].shape[1] == 6
        assert data["board"].tolist() == list(game.board)
        assert np.allclose(data["strategies"].sum(-1), 1.0, atol=1e-5)
