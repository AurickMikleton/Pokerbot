"""Offline PyTorch behavioral warm start; no claim of equilibrium or RL pretraining."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent


def teacher(x):
    """Hand-written labeler used to build initial.npz; not used at runtime."""
    e, street, seat, pot, cost, stack, odds, fold, agg, _, _, facing = x
    # Conservative equity discount is a heuristic, not a solved poker strategy.
    adjusted = (
        e ** (1 + min(1.5, cost / max(0.001, pot - cost)) * (0.5 if street == 0 else 1))
        if facing
        else e
    )
    if adjusted > 0.80:
        return 3
    if adjusted > 0.65 and cost <= pot:
        return 2
    if cost > 0:
        return 1 if adjusted > odds + 0.05 else 0
    return 1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--samples", type=int, default=60000)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--seed", type=int, default=17)
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    x = rng.random((a.samples, 12), dtype=np.float32)
    x[:, 1] = rng.choice([0, 0.6, 0.8, 1], a.samples)
    x[:, 2] = rng.integers(2, size=a.samples)
    x[:, 4] *= x[:, 3]
    x[:, 6] = x[:, 4] / np.maximum(0.001, x[:, 3] + x[:, 4])
    x[:, 9] = x[:, 0] ** 2
    x[:, 10] = 1
    x[:, 11] = x[:, 4] > 0.005
    y = np.array([teacher(row) for row in x])
    net = torch.nn.Linear(12, 4)
    opt = torch.optim.Adam(net.parameters(), lr=0.04)
    tx = torch.from_numpy(x)
    ty = torch.from_numpy(y)
    for _ in range(a.epochs):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(net(tx), ty)
        loss.backward()
        opt.step()
    # Same immutable initialization for each game and backend.
    for name in ["frontier", "frontier_frozen", "frontier_numpy"]:
        np.savez(
            ROOT / "bots" / name / "initial.npz",
            weight=net.weight.detach().numpy(),
            bias=net.bias.detach().numpy(),
        )
    report = {
        "seed": a.seed,
        "samples": a.samples,
        "epochs": a.epochs,
        "training_accuracy": float((net(tx).argmax(1) == ty).float().mean()),
        "method": "synthetic heuristic imitation, not solved strategy",
    }
    (ROOT / "training.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    main()
