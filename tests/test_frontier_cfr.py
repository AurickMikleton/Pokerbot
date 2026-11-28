import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BOT = ROOT / "bots/frontier_cfr"
sys.path.insert(0, str(BOT))

from blueprint import Blueprint  # noqa: E402
from policy_key import LABELS  # noqa: E402
from skeleton.actions import CheckAction  # noqa: E402
from skeleton.states import RoundState  # noqa: E402


def river_state():
    return RoundState(
        1, 5, [0, 0], [300, 300], [[], ["Ah", "Ad"]], ["Kh", "Qh", "7c", "2s", "3d"], None
    )


def test_missing_blueprint_falls_back(tmp_path):
    blueprint = Blueprint(tmp_path / "missing.npz", k=8)
    state = river_state()
    assert (
        blueprint.pick(
            ["Ah", "Ad"],
            state.deck[:5],
            5,
            100,
            state.pips,
            1,
            0,
            False,
            True,
            state.legal_actions(),
            state.raise_bounds(),
            __import__("random").Random(1),
        )
        is None
    )


def test_synthetic_blueprint_samples_a_legal_action(tmp_path):
    strategies = np.zeros((1, 8, len(LABELS)), dtype=np.float32)
    strategies[0, :, LABELS.index("x")] = 1.0
    path = tmp_path / "blueprint.npz"
    np.savez_compressed(
        path,
        keys=np.array(["5|two_tone|100|root|1"]),
        strategies=strategies,
        labels=np.array(LABELS),
        pots=np.array([100.0], dtype=np.float32),
        centroids=np.arange(8 * 4, dtype=np.float32).reshape(1, 8, 4),
        feature_mean=np.zeros((1, 4), dtype=np.float32),
        feature_std=np.ones((1, 4), dtype=np.float32),
    )
    blueprint = Blueprint(path, k=8)
    state = river_state()
    action = blueprint.pick(
        ["Ah", "Ad"],
        state.deck[:5],
        5,
        100,
        state.pips,
        1,
        0,
        False,
        True,
        state.legal_actions(),
        state.raise_bounds(),
        __import__("random").Random(1),
    )
    assert isinstance(action, CheckAction)
    assert type(action) in state.legal_actions()


def test_street_info_counts_a_raise_and_a_check():
    import importlib.util

    spec = importlib.util.spec_from_file_location("frontier_cfr_player", BOT / "player.py")
    player = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(player)

    initial = RoundState(
        1, 5, [0, 0], [300, 300], [[], ["Ah", "Ad"]], ["Kh", "Qh", "7c", "2s", "3d"], None
    )
    checked = RoundState(
        2, 5, [0, 0], [300, 300], [[], ["Ah", "Ad"]], ["Kh", "Qh", "7c", "2s", "3d"], initial
    )
    bet = RoundState(
        3, 5, [10, 0], [290, 300], [[], ["Ah", "Ad"]], ["Kh", "Qh", "7c", "2s", "3d"], checked
    )
    raised = RoundState(
        4, 5, [10, 30], [290, 270], [[], ["Ah", "Ad"]], ["Kh", "Qh", "7c", "2s", "3d"], bet
    )
    assert player.Player.street_info(initial) == (0, False, True)
    assert player.Player.street_info(checked) == (0, True, False)
    assert player.Player.street_info(bet) == (0, False, False)
    assert player.Player.street_info(raised) == (1, False, False)
