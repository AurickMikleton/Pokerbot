"""Head-to-head strength benchmark for a bot folder.

Runs duplicate matches (same deals, seats swapped) against the house bots and
reports bb/100 with a seed-level standard error. This plays real games through
the upstream engine, so it takes minutes and is not part of pytest.

    python bench.py                        # frontier vs all house bots
    python bench.py --bot exp_v2 --hands 500 --repeats 5
"""

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bot", default="frontier")
    parser.add_argument(
        "--opponents",
        nargs="+",
        default=["monte_carlo", "rule_book", "calling_station"],
    )
    parser.add_argument("--hands", type=int, default=1000)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", default="bench")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--keep", action="store_true", help="keep per-game logs")
    args = parser.parse_args()
    out = args.out or ROOT / "runs" / f"bench-{args.bot}"
    if out.exists() and not args.keep:
        import shutil

        shutil.rmtree(out)

    command = [
        sys.executable,
        str(ROOT / "arena.py"),
        "--bots",
        args.bot,
        *args.opponents,
        "--hands",
        str(args.hands),
        "--repeats",
        str(args.repeats),
        "--workers",
        str(args.workers),
        "--seed",
        args.seed,
        "--out",
        str(out),
    ]
    subprocess.run(command, check=True, cwd=ROOT)
    statistics_path = out / "statistics.json"
    summary = json.loads((out / "summary.json").read_text())
    rows = json.loads(statistics_path.read_text())

    print(f"\n{args.bot}: {args.hands} hands x {args.repeats} duplicate seeds")
    print(f"{'opponent':16s} {'bb/100':>9s} {'std err':>8s}")
    means = []
    for row in rows:
        if row["a"] == args.bot:
            opponent, mean = row["b"], row["mean_bb_per_100"]
        elif row["b"] == args.bot:
            opponent, mean = row["a"], -row["mean_bb_per_100"]
        else:
            continue
        se = row["seed_standard_error"]
        means.append(mean)
        print(f"{opponent:16s} {mean:9.1f} {('%.1f' % se) if se else 'n/a':>8s}")
    print(f"{'equal-weight mean':16s} {statistics.mean(means):9.1f}")
    print(f"all valid: {summary['all_valid']}")
    if not summary["all_valid"]:
        raise SystemExit("INVALID RUN: inspect the logs before trusting these numbers")


if __name__ == "__main__":
    main()
