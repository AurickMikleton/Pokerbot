"""Benchmark the vectorized public-tree CFR engine on CPU and CUDA."""

import argparse
import time

import torch

from solver.gpu_cfr import GPUCFR
from solver.public_games import RiverBoard, SyntheticTree, ToyRiver
from solver.public_tree import build_public_tree


def run(game, n0, n1, device, iterations):
    solver = GPUCFR(build_public_tree(game), n0, n1, device=device)
    started = time.perf_counter()
    solver.run(iterations)
    elapsed = time.perf_counter() - started
    return solver, elapsed


def line(name, device, solver, iterations, elapsed):
    print(
        f"{name:18s} {device:5s} iters={iterations:5d} "
        f"{iterations / elapsed:8.1f} it/s  {elapsed:7.2f}s  "
        f"nodes={solver.stats()['public_nodes']:5d}  "
        f"mem={solver.memory_bytes() / 1e6:8.2f} MB  "
        f"value={solver.average_value():+.4f}  exp={solver.exploitability():.4f}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--toy-iters", type=int, default=2000)
    args = parser.parse_args()
    print("torch", torch.__version__, "cuda", torch.cuda.is_available())
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(
            f"GPU {props.name} {props.total_memory / 1e9:.1f} GB {props.multi_processor_count} SMs"
        )

    for device in (
        ("cpu", "cuda") if args.device == "cuda" and torch.cuda.is_available() else ("cpu",)
    ):
        solver, elapsed = run(ToyRiver(), 3, 3, device, args.toy_iters)
        line("toy-river(3)", device, solver, args.toy_iters, elapsed)

    for device in (
        ("cpu", "cuda") if args.device == "cuda" and torch.cuda.is_available() else ("cpu",)
    ):
        for depth, classes, iterations in ((10, 169, 100), (12, 50, 10), (8, 1326, 20)):
            solver, elapsed = run(
                SyntheticTree(depth, classes), classes, classes, device, iterations
            )
            line(f"tree d{depth} b{classes}", device, solver, iterations, elapsed)

    for device in (
        ("cpu", "cuda") if args.device == "cuda" and torch.cuda.is_available() else ("cpu",)
    ):
        game = RiverBoard()
        solver, elapsed = run(game, game.classes, game.classes, device, 300)
        line("river-board b1081", device, solver, 300, elapsed)

    print("\nProjected table memory (avg strategy + regrets as fp32, 2 tensors):")
    for infosets in (1e5, 1e6, 1e7):
        for buckets in (20, 50, 169):
            mb = infosets * buckets * 6 * 2 * 4 / 1e6
            print(f"  {infosets:>9.0f} infosets x {buckets:3d} buckets: {mb:10.1f} MB")


if __name__ == "__main__":
    main()
