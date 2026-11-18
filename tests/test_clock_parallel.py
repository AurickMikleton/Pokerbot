import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bots/frontier"))
import player
from clock_budget import ClockBudget
from skeleton.actions import CheckAction, FoldAction
from skeleton.states import GameState, RoundState, TerminalState


def test_local_time_never_replenished_by_stale_clock():
    now = [0.0]
    budget = ClockBudget(lambda: now[0])
    game = SimpleNamespace(game_clock=180.0, round_num=1)
    started = budget.begin(game)
    assert 0 < budget.remaining() <= 0.025
    now[0] += 0.01
    budget.end(started)
    expected = budget.available
    budget.begin(game)
    assert budget.available == expected
    assert budget.remaining() <= 0.025
    assert budget.remaining() > 0


def test_reserve_and_expired_deadline_disable_work():
    now = [0.0]
    budget = ClockBudget(lambda: now[0])
    budget.begin(SimpleNamespace(game_clock=10.0, round_num=1))
    assert budget.remaining() == 0
    fresh = ClockBudget(lambda: now[0])
    fresh.begin(SimpleNamespace(game_clock=180.0, round_num=3000))
    now[0] += 0.03
    assert fresh.remaining() == 0


def test_reserve_skips_expensive_work_and_weight_updates():
    bot = player.Player()
    bot.equity = lambda *args: (_ for _ in ()).throw(AssertionError("equity called at reserve"))
    state = RoundState(0, 0, [1, 2], [399, 398], [["As", "Kd"], []], [], None)
    game = GameState(0, 9.0, 1)
    bot.handle_new_round(game, state, 0)
    before = [v.detach().clone() for v in bot.net.parameters()]
    assert isinstance(bot.get_action(game, state, 0), FoldAction)
    bot.handle_round_over(game, TerminalState([-1, 1], state), 0)
    assert all(torch.equal(v, b) for v, b in zip(bot.net.parameters(), before))
    free = state._replace(pips=[2, 2])
    assert isinstance(bot.get_action(game, free, 0), CheckAction)


def test_expired_equity_deadline_has_no_forced_minimum(monkeypatch):
    bot = player.Player()
    monkeypatch.setattr(player.time, "perf_counter", lambda: 1.0)

    def no_samples(*args):
        raise AssertionError("sampled past deadline")

    monkeypatch.setattr(bot.rng, "sample", no_samples)
    assert bot.equity(["As", "Kd"], [], 0.0) == 0.5


def run_arena(out, workers):
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "arena.py"),
            "--bots",
            "fold",
            "calling_station",
            "rule_book",
            "--hands",
            "10",
            "--repeats",
            "2",
            "--workers",
            str(workers),
            "--out",
            str(out),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    return json.loads((out / "summary.json").read_text()), json.loads(
        (out / "matchups.json").read_text()
    )


def test_parallel_matches_preserve_seeds_scores_logs_and_clocks(tmp_path):
    serial, sr = run_arena(tmp_path / "serial", 1)
    parallel, pr = run_arena(tmp_path / "parallel", 3)
    assert serial["all_valid"] and parallel["all_valid"]
    assert serial["standings"] == parallel["standings"]
    assert sr == pr  # These three deterministic bots ignore wall-clock sampling.
    assert len(pr) == 6
    logs = list((tmp_path / "parallel").rglob("*.timing.json"))
    assert len(logs) == 24
    assert all(json.loads(p.read_text())["responses"] > 0 for p in logs)
    assert not (tmp_path / "parallel/.arena.lock").exists()
    assert set(parallel["clock_stats"]) == {"fold", "calling_station", "rule_book"}
