import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pretraining as pt


def test_real_return_batch_preserves_legal_support_and_hand_weights():
    decision = dict(x=[0.5] * 12, action=1, mask=[False, True, True, True])
    records = [
        dict(opponent="a", delta=100, decisions=[decision, decision]),
        dict(opponent="b", delta=-40, decisions=[decision]),
    ]
    baselines = {}
    x, a, mask, adv, w = pt.training_batch(records, baselines, "cpu")
    assert x.shape == (3, 12) and mask.dtype == torch.bool
    np.testing.assert_allclose(w.numpy(), [0.5, 0.5, 1.0])
    np.testing.assert_allclose(adv.numpy(), [0.25, 0.25, -0.1])
    assert set(baselines) == {"a", "b"}


def test_ppo_changes_only_residual_and_saves_cpu_checkpoint(tmp_path):
    torch.manual_seed(17)
    model = pt.ResidualPolicy(pt.FRONTIER / "initial.npz")
    anchor = copy.deepcopy(model)
    anchor.requires_grad_(False)
    old_base = {k: v.clone() for k, v in model.baseline.state_dict().items()}
    old_correction = {k: v.clone() for k, v in model.correction.state_dict().items()}
    opt = torch.optim.Adam(model.correction.parameters(), lr=0.01)
    decision = dict(x=[0.5] * 12, action=1, mask=[False, True, True, True])
    batch = pt.training_batch([dict(opponent="a", delta=200, decisions=[decision])], {}, "cpu")
    args = SimpleNamespace(epochs=2, batch_size=16, clip=0.2, entropy=0.005, anchor_kl=0.02)
    stats = pt.optimize(model, anchor, opt, batch, args)
    assert all(np.isfinite(v) for v in stats.values())
    assert all(torch.equal(v, old_base[k]) for k, v in model.baseline.state_dict().items())
    assert any(
        not torch.equal(v, old_correction[k]) for k, v in model.correction.state_dict().items()
    )
    checkpoint = tmp_path / "residual.pt"
    pt.save_correction(model, checkpoint)
    saved = torch.load(checkpoint, weights_only=True)
    assert all(v.device.type == "cpu" for v in saved.values())
    fresh = pt.ResidualPolicy(pt.FRONTIER / "initial.npz")
    fresh.correction.load_state_dict(saved)
    torch.testing.assert_close(fresh(batch[0]), model(batch[0]))
    illegal = list(batch)
    illegal[1] = torch.tensor([0])
    with pytest.raises(ValueError, match="illegal"):
        pt.optimize(model, anchor, opt, tuple(illegal), args)


def test_export_is_standalone_and_has_no_collector(tmp_path):
    model = pt.ResidualPolicy(pt.FRONTIER / "initial.npz")
    checkpoint = tmp_path / "model.pt"
    pt.save_correction(model, checkpoint)
    target = pt.export_bot(tmp_path, checkpoint, pt.FRONTIER / "initial.npz", dict(iteration=0))
    assert (target / "pretrained.pt").read_bytes() == checkpoint.read_bytes()
    assert (target / "player.py").read_bytes() == (pt.FRONTIER / "player.py").read_bytes()
    assert not (target / "collector.json").exists() and not (target / "trajectory.jsonl").exists()
    for f in (pt.FRONTIER / "skeleton").glob("*.py"):
        assert f.read_bytes() == (target / "skeleton" / f.name).read_bytes()


def test_disjoint_train_validation_seeds_and_fixed_eval_seeds(tmp_path, monkeypatch):
    seen = []

    def fake(job):
        seen.append((job["deck_seed"], job["action_seed"]))
        return dict(
            opponent=job["opponent"],
            block=job["block"],
            hands=2,
            valid=True,
            net_chips=0,
            bb_per_100=0,
        ), []

    monkeypatch.setattr(pt, "rollout", fake)
    args = SimpleNamespace(seed=17, out=tmp_path, workers=2, log_every_hands=1)
    pt.collect(args, tmp_path / "p.pt", "train", 1, ["fold"], 1, 1)
    train = seen[-1]
    pt.collect(args, tmp_path / "p.pt", "validation", 0, ["fold"], 1, 1)
    initial = seen[-1]
    pt.collect(args, tmp_path / "p.pt", "validation", 1, ["fold"], 1, 1)
    later = seen[-1]
    assert train != initial and initial == later


def test_invalid_rollout_fails_before_optimization(tmp_path, monkeypatch):
    def invalid(job):
        return dict(valid=False, opponent="fold", block=0, net_chips=0, bb_per_100=0, hands=2), []

    monkeypatch.setattr(pt, "rollout", invalid)
    args = SimpleNamespace(seed=17, out=tmp_path, workers=1, log_every_hands=1)
    with pytest.raises(RuntimeError, match="Invalid rollout"):
        pt.collect(args, tmp_path / "p.pt", "train", 1, ["fold"], 1, 1)
    assert (tmp_path / "invalid.json").is_file()


def test_telemetry_reports_json_csv_and_html(tmp_path):
    row = dict(iteration=0, decisions=0, hands=0, validation_bb_per_100=-12.5, best_iteration=0)
    pt.write_telemetry(tmp_path, [row])
    assert json.loads((tmp_path / "metrics.jsonl").read_text())["iteration"] == 0
    assert "validation_bb_per_100" in (tmp_path / "metrics.csv").read_text()
    assert "<svg" in (tmp_path / "report.html").read_text()


def test_deployed_checkpoint_loads_and_resets_between_games(tmp_path):
    import importlib.util

    model = pt.ResidualPolicy(pt.FRONTIER / "initial.npz")
    with torch.no_grad():
        model.correction[-1].bias.fill_(0.125)
    checkpoint = tmp_path / "learned.pt"
    pt.save_correction(model, checkpoint)
    target = pt.export_bot(tmp_path, checkpoint, pt.FRONTIER / "initial.npz", dict(iteration=1))
    spec = importlib.util.spec_from_file_location("exported_frontier", target / "player.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    first = module.Player()
    with torch.no_grad():
        first.net.correction[-1].bias.add_(1.0)
    second = module.Player()
    torch.testing.assert_close(second.net.correction[-1].bias, model.correction[-1].bias)
    assert not torch.equal(first.net.correction[-1].bias, second.net.correction[-1].bias)


def test_wider_policy_exports_a_loadable_architecture(tmp_path):
    import importlib.util

    model = pt.WiderResidualPolicy(pt.FRONTIER / "initial.npz", hidden=64, depth=2)
    with torch.no_grad():
        model.correction[-1].bias.fill_(0.05)
    checkpoint = tmp_path / "wide.pt"
    pt.save_correction(model, checkpoint)
    target = pt.export_bot(
        tmp_path,
        checkpoint,
        pt.FRONTIER / "initial.npz",
        dict(iteration=1),
        model_config=dict(hidden=64, depth=2),
    )
    assert (target / "model.json").is_file()
    spec = importlib.util.spec_from_file_location("exported_wide", target / "player.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    bot = module.Player()
    assert bot.net.correction[0].out_features == 64
    torch.testing.assert_close(bot.net.correction[-1].bias, model.correction[-1].bias)
