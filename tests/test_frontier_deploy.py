"""Deployment behaviour of the frontier player: greedy by default, legal always."""

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bots/frontier"))

import player
import pretraining
from skeleton.actions import CallAction, CheckAction, FoldAction, RaiseAction
from skeleton.states import GameState, RoundState

GAME = GameState(0, 180.0, 1)


class FixedNet(torch.nn.Module):
    def __init__(self, logits):
        super().__init__()
        self.logits = torch.tensor(logits, dtype=torch.float32)

    def forward(self, _x):
        return self.logits


def facing_bet():
    return RoundState(0, 3, [0, 10], [400, 390], [["As", "Kd"], []], ["2c", "7h", "Qs"], None)


def checked_to():
    return RoundState(0, 3, [0, 0], [400, 400], [["As", "Kd"], []], ["2c", "7h", "Qs"], None)


def preflop():
    return RoundState(0, 0, [1, 2], [399, 398], [["As", "Kd"], []], [], None)


def bot_with(logits):
    bot = player.Player()
    bot.net = FixedNet(logits)
    bot.equity = lambda *args: 0.5
    bot.handle_new_round(GAME, facing_bet(), 0)
    return bot


def test_deployment_is_greedy():
    assert player.SAMPLE_ACTIONS is False
    bot = bot_with([-9, 9, -9, -9])
    actions = {type(bot.get_action(GAME, facing_bet(), 0)) for _ in range(25)}
    assert actions == {CallAction}
    bot = bot_with([9, -9, -9, -9])
    assert isinstance(bot.get_action(GAME, facing_bet(), 0), FoldAction)
    bot = bot_with([-9, -9, 9, -9])
    action = bot.get_action(GAME, facing_bet(), 0)
    assert isinstance(action, RaiseAction)
    assert facing_bet().raise_bounds()[0] <= action.amount <= facing_bet().raise_bounds()[1]


def test_postflop_raise_calibration():
    # A marginal raise still fires preflop but becomes a call after the flop.
    bot = bot_with([-9, 0.0, 1.5, -9])
    assert isinstance(bot.get_action(GAME, preflop(), 0), RaiseAction)
    assert isinstance(bot.get_action(GAME, facing_bet(), 0), CallAction)


def test_passive_opponent_relaxes_raise_penalty():
    bot = bot_with([-9, 0.0, 1.5, -9])
    bot.aggressive, bot.observed = 1, 100  # ~0.02: opponent almost never bets
    assert isinstance(bot.get_action(GAME, facing_bet(), 0), RaiseAction)
    bot.aggressive, bot.observed = 40, 100  # ~0.40: aggressive opponent
    assert isinstance(bot.get_action(GAME, facing_bet(), 0), CallAction)


def test_passive_opponent_bets_bigger():
    bot = bot_with([-9, -9, 9, -9])  # half-pot raise class
    bot.aggressive, bot.observed = 1, 100  # passive opponent
    passive = bot.get_action(GAME, facing_bet(), 0)
    bot.aggressive, bot.observed = 40, 100  # aggressive opponent
    normal = bot.get_action(GAME, facing_bet(), 0)
    assert isinstance(passive, RaiseAction) and isinstance(normal, RaiseAction)
    assert passive.amount > normal.amount


def test_tight_folder_is_not_treated_as_a_station():
    # Rarely bets but folds a lot: must not get the passive value-sizing branch.
    bot = bot_with([-9, 0.0, 1.5, -9])
    bot.fold_count, bot.bet_count = 8, 10
    bot.aggressive, bot.observed = 2, 100
    assert isinstance(bot.get_action(GAME, facing_bet(), 0), CallAction)


def test_ultra_tight_opponent_gets_attacked():
    # Rarely bets and folds almost everything: bluff/steal when checked to.
    bot = bot_with([-9, 2.0, 1.0, -9])
    bot.fold_count, bot.bet_count = 8, 10
    bot.aggressive, bot.observed = 2, 100
    assert isinstance(bot.get_action(GAME, checked_to(), 0), RaiseAction)
    fresh = bot_with([-9, 2.0, 1.0, -9])
    assert isinstance(fresh.get_action(GAME, checked_to(), 0), CheckAction)


def test_midrange_opponent_gets_more_aggression():
    bot = bot_with([-9, 0.0, 1.0, -9])
    bot.fold_count, bot.bet_count = 10, 20  # folds ~50%
    bot.aggressive, bot.observed = 25, 100  # bets ~25%
    assert isinstance(bot.get_action(GAME, checked_to(), 0), RaiseAction)
    fresh = bot_with([-9, 0.0, 1.0, -9])
    assert isinstance(fresh.get_action(GAME, checked_to(), 0), CheckAction)


def test_illegal_branches_fall_back_to_legal_actions():
    bot = bot_with([9, -9, -9, -9])  # wants to fold while checked to
    assert isinstance(bot.get_action(GAME, checked_to(), 0), CheckAction)
    bot = bot_with([-9, 9, -9, -9])  # wants to call while checked to
    assert isinstance(bot.get_action(GAME, checked_to(), 0), CheckAction)


def test_sampling_mode_is_used_by_the_training_collector(monkeypatch):
    monkeypatch.setattr(player, "SAMPLE_ACTIONS", True)
    bot = bot_with([0, 0, 0, 0])
    actions = {type(bot.get_action(GAME, facing_bet(), 0)) for _ in range(80)}
    assert len(actions) > 1
    assert "base.SAMPLE_ACTIONS = True" in pretraining.COLLECTOR


def test_missing_checkpoint_falls_back_to_baseline():
    net = player.ResidualPolicy(ROOT / "bots/frontier/initial.npz")
    x = torch.zeros(1, 12)
    with torch.no_grad():
        assert torch.equal(net(x), net.baseline(x))
