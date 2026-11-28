"""Summarise the exported blueprint: size, coverage and solver convergence."""

import json

import numpy as np

from solver.blueprint import BLUEPRINT_PATH


def main():
    with np.load(BLUEPRINT_PATH) as data:
        keys = [str(key) for key in data["keys"]]
        report = json.loads(str(data["report"]))
        strategies = data["strategies"]
        streets = sorted({int(key.split("|")[0]) for key in keys})
        textures = sorted({key.split("|")[1] for key in keys})
        pots = sorted({int(key.split("|")[2]) for key in keys})
        contexts = sorted({key.split("|")[3] for key in keys})
        total_bytes = sum(value.nbytes for value in data.values())
        print(
            json.dumps(
                dict(
                    entries=len(keys),
                    table_mb=round(total_bytes / 1e6, 3),
                    streets=streets,
                    textures=textures,
                    pots=pots,
                    contexts=contexts,
                    strategies_shape=list(strategies.shape),
                    distribution_error=float(np.abs(strategies.sum(-1) - 1).max()),
                    exploitability_mean=float(np.mean([row["exploitability"] for row in report])),
                    exploitability_max=float(np.max([row["exploitability"] for row in report])),
                    value_range=[
                        float(min(row["value"] for row in report)),
                        float(max(row["value"] for row in report)),
                    ],
                ),
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
