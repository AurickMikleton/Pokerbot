import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bots/frontier"))

import player
from policy import NumpyPolicy
from skeleton.actions import FoldAction, RaiseAction
from skeleton.states import GameState, RoundState, TerminalState


def test_baseline_parity_and_fresh_start():
    """A fresh residual equals the exported linear baseline in every game."""
    net = player.ResidualPolicy(ROOT / "bots/frontier/initial.npz")
    baseline = NumpyPolicy(ROOT / "bots/frontier/initial.npz")
    x = np.arange(12, dtype=np.float32) / 12
    with torch.no_grad():
        z = net(torch.from_numpy(x)).numpy()
    np.testing.assert_allclose(z, baseline.logits(x), atol=1e-5)

    first, second = player.Player(), player.Player()
    with torch.no_grad():
        a = first.net(torch.from_numpy(x)).numpy()
        b = second.net(torch.from_numpy(x)).numpy()
    np.testing.assert_allclose(a, b, atol=1e-7)


def test_legal_actions_and_bounds():
    bot = player.Player()
    g = GameState(0, 180, 1)
    for seat in [0, 1]:
        for street in [0, 3, 4, 5]:
            for mine, opp in [(0, 0), (1, 2), (20, 100), (399, 400)]:
                for _ in range(4):
                    pips = [mine, opp] if seat == 0 else [opp, mine]
                    stacks = [400 - mine, 400 - opp] if seat == 0 else [400 - opp, 400 - mine]
                    hands = [["As", "Kd"], []] if seat == 0 else [[], ["As", "Kd"]]
                    s = RoundState(
                        seat, street, pips, stacks, hands, ["2c", "3h", "4d", "5s", "9c"], None
                    )
                    bot.handle_new_round(g, s, seat)
                    action = bot.get_action(g, s, seat)
                    assert type(action) in s.legal_actions()
                    if isinstance(action, RaiseAction):
                        assert s.raise_bounds()[0] <= action.amount <= s.raise_bounds()[1]


def test_low_clock_safe_action():
    bot = player.Player()
    s = RoundState(0, 0, [1, 2], [399, 398], [["As", "Ah"], []], [], None)
    assert isinstance(bot.get_action(GameState(0, 1, 2000), s, 0), FoldAction)


def test_numpy_deployment_and_masked_updates():
    spec = importlib.util.spec_from_file_location(
        "numpy_player", ROOT / "bots/frontier_numpy/player.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    bot = module.Player()
    s = RoundState(0, 0, [1, 2], [399, 398], [["As", "Ah"], []], [], None)
    g = GameState(0, 180, 1)
    before = bot.net.w.copy()
    bot.handle_new_round(g, s, 0)
    action = bot.get_action(g, s, 0)
    assert type(action) in s.legal_actions()
    bot.handle_round_over(g, TerminalState([100, -100], s), 0)
    assert not np.array_equal(before, bot.net.w)
    fresh = module.Player()
    np.testing.assert_array_equal(before, fresh.net.w)


def test_standings_matchups_then_chips():
    sys.path.insert(0, str(ROOT))
    from arena import rank

    rows = [
        dict(a="a", b="b", net_a=100),
        dict(a="a", b="c", net_a=-20),
        dict(a="b", b="c", net_a=10),
    ]
    table = rank(["a", "b", "c"], rows)
    assert [r["bot"] for r in table] == ["a", "c", "b"]
    assert sum(r["net"] for r in table) == 0
