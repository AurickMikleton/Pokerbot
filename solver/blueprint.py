"""Build a street-wise full blueprint from the bucketed CFR solvers.

For each street, board texture and pot size, solve a ``StreetGame`` and
average its bucket strategies into a small context table.  The table is the
artifact consumed by ``bots/frontier_cfr``; it is not a full four-street
simultaneous tree, but every street has a solver-generated strategy.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from solver.policy_key import CONTEXTS, LABELS, classify_context
from solver.street_game import StreetGame

DATA = Path(__file__).resolve().parent / "data"
BLUEPRINT_PATH = DATA / "blueprint.npz"


def _pad_vector(values, width):
    values = np.asarray(values, dtype=np.float32).reshape(-1)
    return np.pad(values, (0, max(0, width - len(values))))[:width]


def _pad_matrix(values, k, width):
    values = np.asarray(values, dtype=np.float32)
    if values.ndim == 1:
        values = values[:, None]
    out = np.zeros((k, width), dtype=np.float32)
    out[:, : values.shape[1]] = values[:, :width]
    return out


# Representative boards per texture.  The runtime maps any board to a texture
# and the hand to the same strength-quantile bucket, so the strategy transfers.
BOARDS = {
    3: {
        "paired": ("Ah", "Ad", "7c"),
        "monotone": ("Kh", "Qh", "Jh"),
        "two_tone": ("Kh", "Qh", "7c"),
        "connected": ("9h", "8c", "7d"),
        "high": ("Ah", "Kd", "4c"),
        "low": ("7h", "5c", "2d"),
    },
    4: {
        "paired": ("Ah", "Ad", "7c", "2s"),
        "monotone": ("Kh", "Qh", "Jh", "2s"),
        "two_tone": ("Kh", "Qh", "7c", "2s"),
        "connected": ("9h", "8c", "7d", "2s"),
        "high": ("Ah", "Kd", "4c", "2s"),
        "low": ("7h", "5c", "2d", "9s"),
    },
    5: {
        "paired": ("Ah", "Ad", "7c", "2s", "3d"),
        "monotone": ("Kh", "Qh", "Jh", "2s", "3d"),
        "two_tone": ("Kh", "Qh", "7c", "2s", "3d"),
        "connected": ("9h", "8c", "7d", "2s", "3c"),
        "high": ("Ah", "Kd", "4c", "2s", "3d"),
        "low": ("7h", "5c", "2d", "9s", "3c"),
    },
}

POTS = (20.0, 50.0, 100.0, 200.0, 350.0)
ITERATIONS = {3: 3000, 4: 3000, 5: 5000}


def context_strategy(game, solver, context, k, player):
    spots = [
        spot
        for spot in game.spots.values()
        if spot.player == player
        and classify_context(spot.to_call, game.pot, spot.raises, spot.checked, spot.history)
        == context
    ]
    if not spots:
        return None
    acc = np.zeros((k, len(LABELS)), dtype=np.float64)
    for spot in spots:
        labels = game._actions_for(spot)
        strategy = solver.average_strategy((spot.player, spot.history)).detach().cpu().numpy()
        for index, label in enumerate(labels):
            acc[:, LABELS.index(label)] += strategy[:, index]
    acc /= len(spots)
    total = acc.sum(axis=1, keepdims=True)
    return acc / np.where(total > 0, total, 1.0)


def build_blueprint(quick=False, device="cpu"):
    streets = (5,) if quick else (3, 4, 5)
    textures = ("high",) if quick else None
    pots = (100.0,) if quick else POTS
    k = 8
    keys, strategies, centroids, means, stds = [], [], [], [], []
    started = time.perf_counter()
    report = []
    for street in streets:
        boards = BOARDS[street]
        for texture, board in boards.items():
            if textures and texture not in textures:
                continue
            for pot in pots:
                game = StreetGame(
                    board=board,
                    pot=pot,
                    stack=400.0,
                    buckets=k,
                    terminal="showdown" if street == 5 else "continuation",
                    cache=True,
                )
                solver = game.solve(iterations=ITERATIONS[street], device=device)
                exploitability = solver.exploitability()
                report.append(
                    dict(
                        street=street,
                        texture=texture,
                        pot=pot,
                        value=solver.average_value(),
                        exploitability=exploitability,
                        nodes=solver.stats()["public_nodes"],
                    )
                )
                for context in CONTEXTS:
                    for player in (0, 1):
                        strategy = context_strategy(game, solver, context, k, player)
                        if strategy is None:
                            continue
                        keys.append(f"{street}|{texture}|{int(pot)}|{context}|{player}")
                        strategies.append(strategy.astype(np.float32))
                        width = 4
                        centroids.append(_pad_matrix(game.table.centroids, k, width))
                        means.append(_pad_vector(game.table.mean, width))
                        stds.append(_pad_vector(game.table.std, width))
                print(
                    f"street {street} {texture:9s} pot {pot:3.0f}: "
                    f"value {solver.average_value():+.2f} exp {exploitability:.3f} "
                    f"({time.perf_counter() - started:.1f}s)",
                    flush=True,
                )
    data = dict(
        keys=np.array(keys),
        strategies=np.stack(strategies).astype(np.float32),
        centroids=np.stack(centroids).astype(np.float32),
        feature_mean=np.stack(means).astype(np.float32),
        feature_std=np.stack(stds).astype(np.float32),
        labels=np.array(LABELS),
        contexts=np.array(CONTEXTS),
        pots=np.array(pots, dtype=np.float32),
        streets=np.array([int(key.split("|")[0]) for key in keys], dtype=np.int16),
        report=np.array(json.dumps(report)),
        metadata=np.array(
            json.dumps(
                dict(
                    version=1,
                    streets=list(streets),
                    buckets=k,
                    pots=list(pots),
                    iterations=ITERATIONS,
                    solver="solver/street_game.py public-tree CFR+",
                    continuation="hand-quality-weighted zero-sum next-street value",
                    note="street-wise continuation blueprint, not a simultaneous four-street tree",
                )
            )
        ),
    )
    BLUEPRINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(BLUEPRINT_PATH, **data)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = parser.parse_args()
    data = build_blueprint(quick=args.quick, device=args.device)
    print(
        json.dumps(
            dict(
                entries=len(data["keys"]),
                table_bytes=int(sum(value.nbytes for value in data.values())),
                out=str(BLUEPRINT_PATH),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
