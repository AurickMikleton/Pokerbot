import numpy as np
import pytest

from solver.blueprint import BLUEPRINT_PATH
from solver.policy_key import CONTEXTS, LABELS, classify_context, classify_texture, nearest_pot
from solver.street_game import StreetGame


def test_texture_classifier_is_stable():
    assert classify_texture(("Ah", "Ad", "7c")) == "paired"
    assert classify_texture(("Kh", "Qh", "Jh")) == "monotone"
    assert classify_texture(("Kh", "Qh", "7c")) == "two_tone"
    assert classify_texture(("9h", "8c", "7d")) == "connected"
    assert classify_texture(("Ah", "Kd", "4c")) == "high"
    assert classify_texture(("7h", "5c", "2d")) == "low"


def test_context_classifier():
    assert classify_context(0, 20, 0, False, "") == "root"
    assert classify_context(0, 20, 0, True, "/x") == "after_check"
    assert classify_context(0, 20, 0, False, "/x") == "open"
    assert classify_context(5, 100, 0, False, "/x/b5") == "facing_small"
    assert classify_context(75, 100, 0, False, "/x/b75") == "facing_medium"
    assert classify_context(150, 100, 0, False, "/x/b150") == "facing_large"
    assert classify_context(100, 100, 1, False, "/x/b33/r") == "facing_raise"
    assert nearest_pot(90, (20, 50, 100, 200)) == 100


def test_street_game_continuation_solves():
    game = StreetGame(
        board=("Kh", "Qh", "7c"),
        pot=50.0,
        stack=400.0,
        buckets=4,
        terminal="continuation",
        cache=False,
    )
    solver = game.solve(iterations=200)
    assert np.isfinite(solver.average_value())
    assert solver.exploitability() < 1.0
    strategy = solver.average_strategy((0, "/x")).detach().numpy()
    np.testing.assert_allclose(strategy.sum(1), 1.0, atol=1e-5)


def test_blueprint_file_shape():
    if not BLUEPRINT_PATH.is_file():
        pytest.skip("blueprint not built")
    with np.load(BLUEPRINT_PATH) as data:
        keys = [str(key) for key in data["keys"]]
        assert len(set(keys)) == len(keys)
        assert len(keys) == len(data["strategies"])
        assert data["strategies"].shape[0] == len(keys)
        assert data["strategies"].shape[2] == len(LABELS)
        np.testing.assert_allclose(data["strategies"].sum(-1), 1.0, atol=2e-5)
        for key in keys:
            street, texture, pot, context, player = key.split("|")
            assert int(street) in (3, 4, 5)
            assert texture in set(map(str, data["labels"])) or texture in {
                "paired",
                "monotone",
                "two_tone",
                "connected",
                "high",
                "low",
            }
            assert int(pot) in set(map(int, data["pots"]))
            assert context in CONTEXTS
            assert player in ("0", "1")
