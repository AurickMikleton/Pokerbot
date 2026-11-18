"""Concurrent duplicate games; each bot remains an independent single-thread process."""

import argparse
import csv
import hashlib
import itertools
import json
import os
import shutil
import statistics
import sys
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "upstream"))
import engine
from launchers import ContainerLauncher, HostLauncher


class MeasuredPlayer(engine.Player):
    """Harness-only timing around the original engine methods; rules unchanged."""

    def run(self):
        self.response_times = []
        started = time.perf_counter()
        try:
            return super().run()
        finally:
            self.startup_seconds = time.perf_counter() - started

    def query(self, *args):
        started = time.perf_counter()
        try:
            return super().query(*args)
        finally:
            self.response_times.append(time.perf_counter() - started)

    def stop(self):
        try:
            return super().stop()
        finally:
            values = sorted(getattr(self, "response_times", []))
            timing = dict(
                startup_seconds=getattr(self, "startup_seconds", None),
                responses=len(values),
                max_response_seconds=max(values, default=0),
                p95_response_seconds=values[min(len(values) - 1, int(0.95 * len(values)))]
                if values
                else 0,
            )
            Path(self.log_dir, self.name + ".timing.json").write_text(json.dumps(timing, indent=2))


engine.Player = MeasuredPlayer


def rank(names, rows):
    table = {n: dict(bot=n, wins=0, losses=0, ties=0, net=0) for n in names}
    for a, b in itertools.combinations(names, 2):
        score = sum(r["net_a"] for r in rows if r["a"] == a and r["b"] == b)
        table[a]["net"] += score
        table[b]["net"] -= score
        table[a]["wins" if score > 0 else "losses" if score < 0 else "ties"] += 1
        table[b]["wins" if score < 0 else "losses" if score > 0 else "ties"] += 1
    return sorted(table.values(), key=lambda r: (-r["wins"], -r["net"]))


def play_duplicate(left, right, repeat, options):
    seed = hashlib.sha256(f"{options.seed}:{repeat}".encode()).hexdigest()
    games, errors = [], []
    score, valid = 0, True
    for swap in range(2):
        names = [left, right] if not swap else [right, left]
        folder = options.out / f"{left}_vs_{right}" / str(repeat) / str(swap)
        # A unique ID avoids collisions across pairs, workers, and concurrent runs.
        launcher = (
            ContainerLauncher(
                runtime=options.sandbox, image=options.image, game_id="lab-" + uuid.uuid4().hex[:16]
            )
            if options.sandbox
            else HostLauncher()
        )
        socket_dir = tempfile.mkdtemp(prefix="pb-") if options.sandbox else None
        if socket_dir:
            os.chmod(socket_dir, 0o755)
        try:
            game = engine.Game(
                *[(n, str(ROOT / "bots" / n)) for n in names],
                num_rounds=options.hands,
                seed=seed,
                official=True,
                launcher=launcher,
                socket_dir=socket_dir,
                log_dir=str(folder),
                quiet=True,
                clocks=options.clock,
                read_timeouts=options.decision_timeout,
            ).run()
            for player in game["players"]:
                events = player["events"]
                valid &= bool(events["connected"]) and not any(
                    events.get(k)
                    for k in ["disconnected", "ran_out_of_time", "illegal", "misformatted"]
                )
                timing_path = folder / (player["name"] + ".timing.json")
                player["timing"] = json.loads(timing_path.read_text())
                player["clock_remaining"] = max(0.0, round(options.clock - player["clock_used"], 3))
                if player["name"] == left:
                    score += player["bankroll"]
            games.append(game)
        except Exception as exc:
            valid = False
            errors.append(dict(swap=swap, error=f"{type(exc).__name__}: {exc}"))
        finally:
            if socket_dir:
                shutil.rmtree(socket_dir, ignore_errors=True)
    row = dict(
        a=left,
        b=right,
        repeat=repeat,
        seed=seed,
        net_a=score,
        bb_per_100=score / (2 * options.hands) * 50,
        valid=bool(valid),
        errors=errors,
    )
    return row, games


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bots",
        nargs="+",
        default=[
            "fold",
            "calling_station",
            "rule_book",
            "monte_carlo",
            "frontier",
            "frontier_frozen",
            "frontier_numpy",
        ],
    )
    parser.add_argument("--hands", type=int, default=3000)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Concurrent duplicate matches; two bot processes per worker",
    )
    parser.add_argument("--seed", default="evaluation-2026")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--sandbox", choices=["docker", "podman"])
    parser.add_argument("--image", default="pokerlab")
    parser.add_argument(
        "--clock", type=float, default=180.0, help="Game clock (seconds), reduce for stress testing"
    )
    parser.add_argument(
        "--decision-timeout",
        type=float,
        default=10.0,
        help="Maximum response wait, reduce for stress testing",
    )
    options = parser.parse_args()
    if (
        min(options.hands, options.repeats, options.workers) < 1
        or len(options.bots) < 2
        or len(set(options.bots)) != len(options.bots)
    ):
        parser.error("Require positive hands/repeats/workers and at least two unique bots")
    if not 0 < options.clock <= 180 or not 0 < options.decision_timeout <= 10:
        parser.error("Clock must be in (0,180], decision timeout in (0,10]")
    for name in options.bots:
        if Path(name).name != name or not (ROOT / "bots" / name / "player.py").is_file():
            parser.error("Unknown bot: " + name)
    options.out = options.out.resolve()
    options.out.mkdir(parents=True, exist_ok=True)
    # Avoid silent overwrites by two arena invocations using the same directory.
    lock_path = options.out / ".arena.lock"
    try:
        lock_fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        parser.error(
            "Output directory is in use (.arena.lock); choose a different --out. Remove a stale lock only after its process has exited."
        )
    os.close(lock_fd)
    started = time.perf_counter()
    try:
        rows, games = [], []
        tasks = [
            (left, right, repeat)
            for left, right in itertools.combinations(options.bots, 2)
            for repeat in range(options.repeats)
        ]
        print(
            f"{len(tasks)} duplicate matches, {options.workers} worker(s), clock={options.clock:g}s, response limit={options.decision_timeout:g}s",
            flush=True,
        )
        with ThreadPoolExecutor(max_workers=options.workers) as pool:
            futures = [pool.submit(play_duplicate, *task, options) for task in tasks]
            for future in as_completed(futures):
                row, completed_games = future.result()
                rows.append(row)
                games.extend(completed_games)
                rows.sort(
                    key=lambda r: (
                        options.bots.index(r["a"]),
                        options.bots.index(r["b"]),
                        r["repeat"],
                    )
                )
                save_json(options.out / "games.json", games)
                save_json(options.out / "matchups.json", rows)
                print(
                    f"{row['a']} vs {row['b']} seed {row['repeat']}: {row['net_a']:+} chips; valid={row['valid']}",
                    flush=True,
                )
        pairs = []
        for left, right in itertools.combinations(options.bots, 2):
            values = [
                r["bb_per_100"] for r in rows if r["a"] == left and r["b"] == right and r["valid"]
            ]
            mean = statistics.mean(values) if values else None
            se = statistics.stdev(values) / len(values) ** 0.5 if len(values) > 1 else None
            pairs.append(
                dict(
                    a=left,
                    b=right,
                    valid_seeds=len(values),
                    mean_bb_per_100=mean,
                    seed_standard_error=se,
                )
            )
            print(f"{left} vs {right}: mean bb/100={mean}, seed SE={se}", flush=True)
        save_json(options.out / "statistics.json", pairs)
        standings = rank(options.bots, rows)
        with (options.out / "standings.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["bot", "wins", "losses", "ties", "net"])
            writer.writeheader()
            writer.writerows(standings)
        clocks = {}
        for game in games:
            for player in game["players"]:
                stats = clocks.setdefault(
                    player["name"],
                    dict(
                        max_clock_used=0.0,
                        min_clock_remaining=options.clock,
                        max_response_seconds=0.0,
                        max_startup_seconds=0.0,
                    ),
                )
                stats["max_clock_used"] = max(stats["max_clock_used"], player["clock_used"])
                stats["min_clock_remaining"] = min(
                    stats["min_clock_remaining"], player["clock_remaining"]
                )
                stats["max_response_seconds"] = max(
                    stats["max_response_seconds"], player["timing"]["max_response_seconds"]
                )
                stats["max_startup_seconds"] = max(
                    stats["max_startup_seconds"], player["timing"]["startup_seconds"] or 0.0
                )
        save_json(
            options.out / "summary.json",
            dict(
                hands=options.hands,
                repeats=options.repeats,
                seed=options.seed,
                workers=options.workers,
                clock_limit=options.clock,
                decision_timeout=options.decision_timeout,
                wall_seconds=time.perf_counter() - started,
                all_valid=all(r["valid"] for r in rows),
                clock_stats=clocks,
                standings=standings,
            ),
        )
        print(json.dumps(standings, indent=2))
        print("Clock stats:", json.dumps(clocks, indent=2))
        if not all(r["valid"] for r in rows):
            raise SystemExit(
                "INVALID RUN: inspect games.json/matchups.json and bot logs; standings are diagnostic only"
            )
    finally:
        lock_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
