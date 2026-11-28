"""Offline rollouts use the official engine and unchanged bot protocol.

Only a temporary local collector writes trajectories. Exported tournament bots
never log trajectories, read opponent cards, or retain weights across games.
"""

import argparse
import copy
import csv
import hashlib
import html
import json
import math
import os
import shutil
import sys
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
FRONTIER = ROOT / "bots/frontier"
sys.path.insert(0, str(FRONTIER))
import arena  # Adds harness-only turnaround timing to the unmodified engine.
from player import ResidualPolicy


class WiderResidualPolicy(ResidualPolicy):
    """The same linear baseline with a configurable 12 -> hidden -> ... -> 4 MLP."""

    def __init__(self, initial_path, hidden=64, depth=2):
        super().__init__(initial_path)
        layers = []
        width = 12
        for _ in range(depth):
            layers += [torch.nn.Linear(width, hidden), torch.nn.ReLU()]
            width = hidden
        layers += [torch.nn.Linear(width, 4)]
        self.correction = torch.nn.Sequential(*layers)
        with torch.no_grad():
            self.correction[-1].weight.zero_()
            self.correction[-1].bias.zero_()


MODEL_PATCH = """
        # Larger PPO correction selected by pretraining.py.
        if (root / "model.json").is_file():
            import json as _json
            _config = _json.loads((root / "model.json").read_text())
            _hidden = int(_config.get("hidden", 64))
            _depth = int(_config.get("depth", 2))
            _layers = []
            _width = 12
            for _ in range(_depth):
                _layers += [torch.nn.Linear(_width, _hidden), torch.nn.ReLU()]
                _width = _hidden
            _layers += [torch.nn.Linear(_width, 4)]
            self.net.correction = torch.nn.Sequential(*_layers)
            with torch.no_grad():
                self.net.correction[-1].weight.zero_()
                self.net.correction[-1].bias.zero_()
"""

COLLECTOR = """import json
from pathlib import Path
import player_base as base
base.SAMPLE_ACTIONS = True  # collect stochastic trajectories for PPO
from skeleton.runner import run_bot, parse_args

class Player(base.Player):
    def __init__(self):
        super().__init__()
        self.config = json.loads(Path('collector.json').read_text())
        self.rng.seed(self.config['action_seed'])
        self.output = open('trajectory.jsonl', 'w', buffering=1)
        self.hands = 0
        self.chips = 0
        self.trace = []

    def record(self, x, action, mask):
        self.trace.append((x, action, mask))

    def handle_new_round(self, g, s, a):
        self.fallbacks = 0
        self.trace = []
        super().handle_new_round(g,s,a)

    def get_action(self, g, s, a):
        before = len(self.trace)
        action = super().get_action(g,s,a)
        self.fallbacks += len(self.trace) == before
        return action

    def handle_round_over(self, g, t, a):
        # Only our observed features, chosen actions and own terminal return.
        samples = [{'x':x.tolist(), 'action':int(action), 'mask':mask.tolist()}
                   for x,action,mask in self.trace]
        self.output.write(json.dumps({'hand':g.round_num, 'delta':int(t.deltas[a]),
                                      'decisions':samples, 'fallback_decisions':int(self.fallbacks)})+'\\n')
        self.hands += 1
        self.chips += t.deltas[a]
        if self.hands % self.config['log_every_hands'] == 0:
            path = Path('progress.json')
            temp = path.with_suffix('.tmp')
            temp.write_text(json.dumps({'hands':self.hands, 'chips':self.chips,
                                        'clock_remaining':g.game_clock}))
            temp.replace(path)
        super().handle_round_over(g,t,a)

if __name__ == '__main__':
    run_bot(Player(), parse_args())
"""


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False))
    temp.replace(path)


def save_correction(model, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    torch.save(
        {k: v.detach().cpu().clone() for k, v in model.correction.state_dict().items()}, temp
    )
    temp.replace(path)


def snapshot_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stage_bot(
    folder, checkpoint, baseline, action_seed, log_every_hands, collect, hidden=0, depth=2
):
    """Copy the frontier bot; training copies also install the trajectory collector."""
    shutil.copytree(
        FRONTIER, folder, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "pretrained.pt")
    )
    shutil.copy2(baseline, folder / "initial.npz")
    shutil.copy2(checkpoint, folder / "pretrained.pt")
    if hidden:
        save_json(folder / "model.json", dict(hidden=int(hidden), depth=int(depth)))
        player_path = folder / "player.py"
        text = player_path.read_text()
        marker = 'self.net = ResidualPolicy(root / "initial.npz")'
        if marker in text:
            player_path.write_text(text.replace(marker, marker + MODEL_PATCH, 1))
    if not collect:
        return  # validation runs the exact greedy deployment policy
    (folder / "player.py").rename(folder / "player_base.py")
    (folder / "player.py").write_text(COLLECTOR)
    save_json(
        folder / "collector.json", dict(action_seed=action_seed, log_every_hands=log_every_hands)
    )


def rollout(job):
    """One duplicate block; independent fresh processes for the seat orders."""
    games, records, total, valid, errors = [], [], 0, True, []
    for seat in range(2):
        folder = job["folder"] / str(seat)
        folder.mkdir(parents=True)
        bot = folder / "learner"
        stage_bot(
            bot,
            job["checkpoint"],
            job["baseline"],
            job["action_seed"] + seat,
            job["log_every_hands"],
            job["collect"],
            job.get("hidden", 0),
            job.get("depth", 2),
        )
        players = [("learner", str(bot)), (job["opponent"], str(ROOT / "bots" / job["opponent"]))]
        if seat:
            players.reverse()
        try:
            game = arena.engine.Game(
                *players,
                num_rounds=job["hands"],
                seed=job["deck_seed"],
                official=True,
                launcher=arena.HostLauncher(),
                log_dir=str(folder / "logs"),
                quiet=True,
            ).run()
            for player in game["players"]:
                ev = player["events"]
                valid &= bool(ev["connected"]) and not any(
                    ev.get(k)
                    for k in ("disconnected", "ran_out_of_time", "illegal", "misformatted")
                )
                player["timing"] = json.loads(
                    (folder / "logs" / (player["name"] + ".timing.json")).read_text()
                )
                if player["name"] == "learner":
                    total += player["bankroll"]
            games.append(game)
            if job["collect"]:
                trajectory = [
                    json.loads(line) for line in (bot / "trajectory.jsonl").read_text().splitlines()
                ]
                valid &= len(trajectory) == job["hands"]
                for hand in trajectory:
                    hand["opponent"] = job["opponent"]
                records.extend(trajectory)
        except Exception as exc:
            valid = False
            errors.append(f"{type(exc).__name__}: {exc}")
    result = dict(
        opponent=job["opponent"],
        block=job["block"],
        seed=job["deck_seed"],
        net_chips=total,
        hands=job["hands"] * 2,
        bb_per_100=total / (job["hands"] * 2) * 50,
        valid=bool(valid),
        games=games,
        errors=errors,
    )
    # Trajectories stay on disk for audit/replay; only used for this iteration.
    save_json(job["folder"] / "result.json", result)
    return result, records


def collect(args, checkpoint, phase, iteration, opponents, hands, blocks):
    jobs = []
    for opponent in opponents:
        for block in range(blocks):
            namespace = f"{args.seed}:{phase}:{iteration if phase == 'train' else 'fixed'}:{block}"
            deck_seed = hashlib.sha256(namespace.encode()).hexdigest()
            # Action RNG is distinct from deck RNG; never gives a bot deck seeds.
            action_seed = int(
                hashlib.sha256((namespace + opponent + ":actions").encode()).hexdigest()[:12], 16
            )
            jobs.append(
                dict(
                    opponent=opponent,
                    block=block,
                    deck_seed=deck_seed,
                    action_seed=action_seed,
                    collect=phase == "train",
                    checkpoint=checkpoint,
                    baseline=args.out / "baseline.npz",
                    hands=hands,
                    log_every_hands=args.log_every_hands,
                    folder=args.out
                    / "rollouts"
                    / phase
                    / f"{iteration:04d}"
                    / opponent
                    / str(block),
                    hidden=getattr(args, "hidden", 0),
                    depth=getattr(args, "depth", 2),
                )
            )
    outcomes, records = [], []
    last_print = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(rollout, job): job for job in jobs}
        pending = set(futures)
        while pending:
            completed, pending = wait(pending, timeout=1, return_when=FIRST_COMPLETED)
            for future in completed:
                result, trajectory = future.result()
                outcomes.append(result)
                records.extend(trajectory)
                print(
                    f"[{phase} {iteration}] {result['opponent']} block={result['block']} "
                    f"{result['net_chips']:+} chips ({result['bb_per_100']:+.2f} bb/100) valid={result['valid']}",
                    flush=True,
                )
                if not result["valid"]:
                    save_json(args.out / "invalid.json", result)
                    raise RuntimeError(
                        "Invalid rollout; no gradient update or promotion. See invalid.json and rollout logs."
                    )
            if time.monotonic() - last_print >= 5:
                hands_done = sum(r["hands"] for r in outcomes)
                for future in pending:
                    for progress in futures[future]["folder"].glob("*/learner/progress.json"):
                        try:
                            hands_done += json.loads(progress.read_text())["hands"]
                        except (OSError, ValueError):
                            pass
                status = dict(
                    phase=phase,
                    iteration=iteration,
                    completed_blocks=len(outcomes),
                    total_blocks=len(jobs),
                    observed_hands=hands_done,
                    total_hands=len(jobs) * hands * 2,
                )
                save_json(args.out / "progress.json", status)
                history_path = args.out / "metrics.json"
                render_report(
                    args.out,
                    json.loads(history_path.read_text()) if history_path.is_file() else [],
                    status,
                )
                print(
                    f"[{phase} {iteration}] blocks {len(outcomes)}/{len(jobs)}; hands observed {hands_done}/{len(jobs) * hands * 2}",
                    flush=True,
                )
                last_print = time.monotonic()
    outcomes.sort(key=lambda r: (r["opponent"], r["block"]))
    # Completion order does not alter the optimization batch order.
    records.sort(key=lambda r: (r["opponent"], r["hand"], r["delta"], len(r["decisions"])))
    return outcomes, records


def summarize(outcomes):
    opponents = {}
    for name in sorted({r["opponent"] for r in outcomes}):
        rows = [r for r in outcomes if r["opponent"] == name]
        values = [r["bb_per_100"] for r in rows]
        mean = float(np.mean(values))
        se = float(np.std(values, ddof=1) / math.sqrt(len(values))) if len(values) > 1 else None
        opponents[name] = dict(
            net_chips=sum(r["net_chips"] for r in rows),
            hands=sum(r["hands"] for r in rows),
            mean_bb_per_100=mean,
            seed_standard_error=se,
        )
    learner = [
        p for r in outcomes for g in r["games"] for p in g["players"] if p["name"] == "learner"
    ]
    return dict(
        mean_bb_per_100=float(np.mean([p["mean_bb_per_100"] for p in opponents.values()])),
        opponents=opponents,
        all_valid=all(r["valid"] for r in outcomes),
        max_clock_used=max(p["clock_used"] for p in learner),
        max_response_seconds=max(p["timing"]["max_response_seconds"] for p in learner),
        max_startup_seconds=max(p["timing"]["startup_seconds"] for p in learner),
    )


def training_batch(records, baselines, device):
    x, actions, masks, advantages, weights = [], [], [], [], []
    grouped = {}
    for hand in records:
        grouped.setdefault(hand["opponent"], []).append(hand["delta"] / 400.0)
        n = len(hand["decisions"])
        if not n:
            continue
        advantage = float(
            np.clip(hand["delta"] / 400.0 - baselines.get(hand["opponent"], 0.0), -2.0, 2.0)
        )
        for decision in hand["decisions"]:
            x.append(decision["x"])
            actions.append(decision["action"])
            masks.append(decision["mask"])
            advantages.append(advantage)
            weights.append(1.0 / n)
    for opponent, rewards in grouped.items():
        baselines[opponent] = 0.9 * baselines.get(opponent, 0.0) + 0.1 * float(np.mean(rewards))
    if not x:
        raise RuntimeError("No policy decisions collected; check time budgets and rollout logs")
    return tuple(
        torch.tensor(v, device=device, dtype=dtype)
        for v, dtype in (
            (x, torch.float32),
            (actions, torch.long),
            (masks, torch.bool),
            (advantages, torch.float32),
            (weights, torch.float32),
        )
    )


def optimize(model, anchor, optimizer, batch, args):
    x, actions, masks, advantages, weights = batch
    if not masks.gather(1, actions[:, None]).all():
        raise ValueError("Trajectory contains an illegal sampled action")
    with torch.no_grad():
        old = model(x).masked_fill(~masks, -1e9).log_softmax(-1)
        old_actions = old.gather(1, actions[:, None]).squeeze(1)
        reference = anchor(x).masked_fill(~masks, -1e9).log_softmax(-1)
    stats = Counter()
    count = 0
    for _ in range(args.epochs):
        # One synchronized policy snapshot per iteration; clipped PPO updates.
        for indices in torch.randperm(len(x), device=x.device).split(args.batch_size):
            logits = model(x[indices]).masked_fill(~masks[indices], -1e9)
            logp = logits.log_softmax(-1)
            probs = logp.exp()
            chosen = logp.gather(1, actions[indices, None]).squeeze(1)
            ratio = (chosen - old_actions[indices]).exp()
            adv = advantages[indices]
            w = weights[indices]
            norm = w.sum().clamp_min(1e-8)
            surrogate = torch.minimum(ratio * adv, ratio.clamp(1 - args.clip, 1 + args.clip) * adv)
            policy_loss = -(surrogate * w).sum() / norm
            entropy = (-(probs * logp).sum(-1) * w).sum() / norm
            kl = ((probs * (logp - reference[indices])).sum(-1) * w).sum() / norm
            loss = policy_loss - args.entropy * entropy + args.anchor_kl * kl
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            optimizer.zero_grad()
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.correction.parameters(), 1.0)
            if not torch.isfinite(grad_norm):
                raise FloatingPointError("Nonfinite training gradient")
            optimizer.step()
            for name, value in [
                ("loss", loss),
                ("policy_loss", policy_loss),
                ("entropy", entropy),
                ("anchor_kl", kl),
                ("grad_norm", grad_norm),
                ("clip_fraction", ((ratio - 1).abs() > args.clip).float().mean()),
            ]:
                stats[name] += float(value.detach().cpu())
            count += 1
    if not all(torch.isfinite(p).all() for p in model.correction.parameters()):
        raise FloatingPointError("Nonfinite trained parameters")
    return {k: v / count for k, v in stats.items()}


def write_telemetry(out, history):
    save_json(out / "metrics.json", history)
    with (out / "metrics.jsonl").open("a") as stream:
        stream.write(json.dumps(history[-1], allow_nan=False) + "\n")
    fields = [
        "iteration",
        "training_bb_per_100",
        "validation_bb_per_100",
        "best_iteration",
        "decisions",
        "hands",
        "loss",
        "entropy",
        "anchor_kl",
        "grad_norm",
        "wall_seconds",
    ]
    with (out / "metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(history)
    render_report(out, history)


def render_report(out, history, progress=None):
    values = [r for r in history if r.get("validation_bb_per_100") is not None]
    points = ""
    if values:
        lo = min(r["validation_bb_per_100"] for r in values)
        hi = max(r["validation_bb_per_100"] for r in values)
        points = " ".join(
            f"{30 + 640 * i / max(1, len(values) - 1):.1f},{180 - 140 * (r['validation_bb_per_100'] - lo) / max(1.0, hi - lo):.1f}"
            for i, r in enumerate(values)
        )
    label = (
        f"{lo:.2f} to {hi:.2f} bb/100 across {len(values)} validation checkpoints"
        if values
        else "Awaiting first validation checkpoint"
    )
    live = (
        html.escape(json.dumps(progress)) if progress else "Latest completed iteration shown below."
    )
    fields = [
        "iteration",
        "training_bb_per_100",
        "validation_bb_per_100",
        "best_iteration",
        "decisions",
        "hands",
        "loss",
        "entropy",
        "anchor_kl",
        "grad_norm",
        "wall_seconds",
    ]
    rows = "".join(
        "<tr>"
        + "".join("<td>" + html.escape(str(r.get(k, ""))) + "</td>" for k in fields)
        + "</tr>"
        for r in history
    )
    headers = "".join("<th>" + html.escape(k) + "</th>" for k in fields)
    document = f'''<!doctype html><html><meta charset="utf-8"><meta http-equiv="refresh" content="5">
<title>Frontier pretraining telemetry</title><style>body{{font:14px system-ui;margin:24px;background:#101828;color:#e4e7ec}}td,th{{padding:8px;border-bottom:1px solid #475467}}svg{{background:#1d2939;max-width:100%}}table{{border-collapse:collapse}}.scroll{{overflow:auto}}</style>
<h1>Frontier pretraining</h1><p>{live}</p><p>{label}</p><p>Validation bb/100 across iterations (higher is better). Page refreshes every 5 seconds.</p>
<svg viewBox="0 0 700 210" width="700" role="img" aria-label="Validation reward history"><polyline fill="none" stroke="#53b1fd" stroke-width="3" points="{points}"/></svg>
<div class="scroll"><table><tr>{headers}</tr>{rows}</table></div>
<p>Full opponent breakdowns, action counts and clock measurements: metrics.json. Live rollout progress: progress.json.</p></html>'''
    (out / "report.html").write_text(document)


def export_bot(out, checkpoint, source_baseline, chosen, model_config=None):
    target = out / "export/frontier"
    shutil.copytree(
        FRONTIER,
        target,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "pretrained.pt"),
    )
    shutil.copy2(checkpoint, target / "pretrained.pt")
    shutil.copy2(source_baseline, target / "initial.npz")
    if model_config:
        save_json(target / "model.json", model_config)
        player_path = target / "player.py"
        text = player_path.read_text()
        marker = 'self.net = ResidualPolicy(root / "initial.npz")'
        if marker in text:
            player_path.write_text(text.replace(marker, marker + MODEL_PATCH, 1))
    save_json(target / "pretraining.json", chosen)
    with (target / "README.md").open("a") as f:
        f.write(
            "\nOffline pretrained residual checkpoint: pretrained.pt. See pretraining.json for selection metadata.\nPyTorch organizer approval is still required. No training collector is included.\n"
        )
    return target


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--opponents", nargs="+", required=True, help="Bot folder names to train against"
    )
    parser.add_argument(
        "--eval-opponents", nargs="+", help="Validation opponents; defaults to training opponents"
    )
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--hands", type=int, default=300)
    parser.add_argument(
        "--blocks-per-opponent",
        type=int,
        default=1,
        help="Duplicate blocks per opponent per iteration (two games per block)",
    )
    parser.add_argument("--eval-hands", type=int, default=None)
    parser.add_argument("--eval-blocks", type=int, default=2)
    parser.add_argument("--eval-every", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=2, help="Offline PPO epochs per iteration")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--entropy", type=float, default=0.005)
    parser.add_argument("--anchor-kl", type=float, default=0.02)
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument(
        "--hidden",
        type=int,
        default=0,
        help="Use a larger residual MLP (e.g. 64); 0 keeps the shipped 6-unit correction",
    )
    parser.add_argument(
        "--depth", type=int, default=2, help="Hidden layers in the larger residual MLP"
    )
    parser.add_argument(
        "--initial-checkpoint", type=Path, help="Optional correction-only .pt warm start"
    )
    parser.add_argument("--out", type=Path, default=ROOT / "runs/pretraining")
    parser.add_argument("--log-every-hands", type=int, default=100)
    args = parser.parse_args(argv)
    args.eval_opponents = args.eval_opponents or args.opponents
    args.eval_hands = args.hands if args.eval_hands is None else args.eval_hands
    for name in (
        "iterations",
        "hands",
        "blocks_per_opponent",
        "eval_hands",
        "eval_blocks",
        "eval_every",
        "workers",
        "epochs",
        "batch_size",
        "log_every_hands",
    ):
        if getattr(args, name) < 1:
            parser.error(name + " must be positive")
    if (
        not 0 < args.clip < 1
        or not math.isfinite(args.lr)
        or args.lr <= 0
        or any(not math.isfinite(v) or v < 0 for v in (args.entropy, args.anchor_kl))
    ):
        parser.error("Invalid optimizer settings")
    for names in (args.opponents, args.eval_opponents):
        if len(set(names)) != len(names):
            parser.error("Duplicate opponent names")
        for name in names:
            if (
                Path(name).name != name
                or name == "learner"
                or not (ROOT / "bots" / name / "player.py").is_file()
            ):
                parser.error("Unknown/invalid opponent: " + name)
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but not available")
    args.device = (
        "cuda"
        if args.device == "auto" and torch.cuda.is_available()
        else "cpu"
        if args.device == "auto"
        else args.device
    )
    args.out = args.out.resolve()
    if args.out.is_relative_to(ROOT / "bots"):
        parser.error(
            "--out must be outside bots/ to keep training artifacts out of submission folders"
        )
    try:
        args.out.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error(
            "--out must be a new directory to preserve checkpoints and isolate simultaneous runs"
        )
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    if args.device == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    baseline = args.out / "baseline.npz"
    shutil.copy2(FRONTIER / "initial.npz", baseline)
    model = (
        WiderResidualPolicy(baseline, hidden=args.hidden, depth=args.depth).to(args.device)
        if args.hidden > 0
        else ResidualPolicy(baseline).to(args.device)
    )
    # Start from the currently deployed correction if one exists, or an explicit input.
    initial = args.initial_checkpoint or (
        FRONTIER / "pretrained.pt" if (FRONTIER / "pretrained.pt").is_file() else None
    )
    if initial:
        model.correction.load_state_dict(
            torch.load(initial, map_location=args.device, weights_only=True)
        )
    anchor = copy.deepcopy(model).eval()
    anchor.requires_grad_(False)
    optimizer = torch.optim.Adam(model.correction.parameters(), lr=args.lr)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(
        method="opponent-selected clipped PPO on real engine rollouts",
        baseline_sha256=snapshot_hash(baseline),
        source_sha256={f.name: snapshot_hash(f) for f in FRONTIER.glob("*.py")},
        validation="fixed disjoint deal seeds, adaptation disabled; validation used for checkpoint selection",
    )
    save_json(args.out / "config.json", config)
    latest = args.out / "checkpoints/iteration-0000.pt"
    save_correction(model, latest)
    save_correction(model, args.out / "latest.pt")
    history = []
    baselines = {}
    best_score = -float("inf")
    best_iteration = 0
    best_checkpoint = latest
    started = time.monotonic()
    try:
        for iteration in range(args.iterations + 1):
            metrics = dict(iteration=iteration, decisions=0, hands=0)
            if iteration:
                rollout_started = time.monotonic()
                outcomes, records = collect(
                    args,
                    latest,
                    "train",
                    iteration,
                    args.opponents,
                    args.hands,
                    args.blocks_per_opponent,
                )
                rollout_seconds = time.monotonic() - rollout_started
                batch = training_batch(records, baselines, args.device)
                metrics.update(optimize(model, anchor, optimizer, batch, args))
                latest = args.out / f"checkpoints/iteration-{iteration:04d}.pt"
                save_correction(model, latest)
                save_correction(model, args.out / "latest.pt")
                actions = Counter(d["action"] for hand in records for d in hand["decisions"])
                metrics.update(
                    training=summarize(outcomes),
                    decisions=len(batch[0]),
                    hands=len(records),
                    rollout_seconds=rollout_seconds,
                    hands_per_second=len(records) / max(0.001, rollout_seconds),
                    fallback_decisions=sum(r.get("fallback_decisions", 0) for r in records),
                    action_counts={
                        name: actions[i]
                        for i, name in enumerate(("fold", "check_call", "half_pot", "pot"))
                    },
                )
                metrics["training_bb_per_100"] = metrics["training"]["mean_bb_per_100"]
            if iteration == 0 or iteration % args.eval_every == 0 or iteration == args.iterations:
                outcomes, _ = collect(
                    args,
                    latest,
                    "validation",
                    iteration,
                    args.eval_opponents,
                    args.eval_hands,
                    args.eval_blocks,
                )
                metrics["validation"] = summarize(outcomes)
                metrics["validation_bb_per_100"] = metrics["validation"]["mean_bb_per_100"]
                if metrics["validation_bb_per_100"] > best_score:
                    best_score = metrics["validation_bb_per_100"]
                    best_iteration = iteration
                    best_checkpoint = latest
                    shutil.copy2(latest, args.out / "best.pt")
            metrics.update(best_iteration=best_iteration, wall_seconds=time.monotonic() - started)
            history.append(metrics)
            write_telemetry(args.out, history)
            save_json(
                args.out / "progress.json",
                dict(
                    phase="iteration_complete",
                    iteration=iteration,
                    total_iterations=args.iterations,
                ),
            )
            print(
                f"[iteration {iteration}] train={metrics.get('training_bb_per_100')} validation={metrics.get('validation_bb_per_100')} "
                f"loss={metrics.get('loss')} decisions={metrics['decisions']} best={best_iteration}",
                flush=True,
            )
        chosen = dict(
            iteration=best_iteration,
            validation_bb_per_100=best_score,
            checkpoint_sha256=snapshot_hash(best_checkpoint),
            opponents=args.opponents,
            validation_opponents=args.eval_opponents,
            adaptation_during_validation=False,
        )
        target = export_bot(
            args.out,
            best_checkpoint,
            baseline,
            chosen,
            model_config=dict(hidden=args.hidden, depth=args.depth) if args.hidden > 0 else None,
        )
        save_json(
            args.out / "summary.json",
            dict(
                status="complete",
                best=chosen,
                export=str(target),
                iterations=args.iterations,
                wall_seconds=time.monotonic() - started,
                training_hands=args.iterations
                * len(args.opponents)
                * args.blocks_per_opponent
                * args.hands
                * 2,
            ),
        )
        save_json(args.out / "progress.json", dict(phase="complete", iteration=args.iterations))
        print(
            f"Exported selected checkpoint to {target}\nTelemetry: {args.out / 'report.html'}",
            flush=True,
        )
    except BaseException as exc:
        save_json(
            args.out / "failure.json",
            dict(error=f"{type(exc).__name__}: {exc}", completed_iterations=len(history) - 1),
        )
        raise


if __name__ == "__main__":
    main()
