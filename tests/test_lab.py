import importlib.util
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bots/frontier"))

import player
from skeleton.actions import FoldAction, RaiseAction
from skeleton.states import GameState, RoundState, TerminalState

NUMPY_DIR = ROOT / "bots/frontier_numpy"


def load_numpy_bot():
    """Load frontier_numpy with its own policy/clock modules, then restore sys.modules."""
    saved = {
        name: sys.modules.pop(name) for name in ("policy", "clock_budget") if name in sys.modules
    }
    sys.path.insert(0, str(NUMPY_DIR))
    try:
        spec = importlib.util.spec_from_file_location("numpy_player", NUMPY_DIR / "player.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(NUMPY_DIR))
        for name in ("policy", "clock_budget"):
            sys.modules.pop(name, None)
        sys.modules.update(saved)


def test_baseline_parity_and_fresh_start():
    """A fresh residual equals the exported linear baseline in every game."""
    numpy_module = load_numpy_bot()
    net = player.ResidualPolicy(ROOT / "bots/frontier/initial.npz")
    baseline = numpy_module.NumpyPolicy(ROOT / "bots/frontier/initial.npz")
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
    module = load_numpy_bot()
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


def test_torch_and_numpy_deployments_agree():
    """The PyTorch and NumPy bots must make the same decisions on the same states."""
    numpy_module = load_numpy_bot()
    torch_bot = player.Player()
    numpy_bot = numpy_module.Player()
    torch_bot.equity = lambda *args: 0.5
    numpy_bot.equity = lambda *args: 0.5
    game = GameState(0, 180.0, 1)
    rng = random.Random(5)
    deck = [rank + suit for rank in "23456789TJQKA" for suit in "cdhs"]
    for i in range(40):
        seat = i % 2
        street = rng.choice([0, 3, 4, 5])
        hole = rng.sample(deck, 2)
        board = rng.sample([card for card in deck if card not in hole], street)
        mine = rng.choice([0, 1, 2, 4, 8, 20])
        opp = rng.choice([mine, mine + 2, mine + 6, mine + 20, 60])
        pips = [mine, opp] if seat == 0 else [opp, mine]
        stacks = [400 - pips[0], 400 - pips[1]]
        hands = [hole, []] if seat == 0 else [[], hole]
        state = RoundState(seat, street, pips, stacks, hands, board, None)
        torch_action = torch_bot.get_action(game, state, seat)
        numpy_action = numpy_bot.get_action(game, state, seat)
        key = (type(torch_action), getattr(torch_action, "amount", None))
        assert key == (type(numpy_action), getattr(numpy_action, "amount", None)), (i, state)

    # Exercise each opponent-regime branch with identical counters.
    facing = RoundState(0, 3, [0, 10], [400, 390], [["As", "Kd"], []], ["2c", "7h", "Qs"], None)
    checked = facing._replace(pips=[0, 0], stacks=[400, 400])
    for counters in [
        dict(fold_count=8.0, bet_count=10.0, aggressive=2.0, observed=100.0),  # ultra-tight
        dict(fold_count=10.0, bet_count=20.0, aggressive=25.0, observed=100.0),  # fit-or-fold
        dict(fold_count=0.0, bet_count=10.0, aggressive=0.0, observed=100.0),  # station
    ]:
        for bot in (torch_bot, numpy_bot):
            for name, value in counters.items():
                setattr(bot, name, value)
        for state in (facing, checked):
            a = torch_bot.get_action(game, state, state.button)
            b = numpy_bot.get_action(game, state, state.button)
            assert (type(a), getattr(a, "amount", None)) == (
                type(b),
                getattr(b, "amount", None),
            ), (counters, state)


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
