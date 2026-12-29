#!/usr/bin/env -S python3 -B
# SPDX-License-Identifier: Apache-2.0
"""Compare like workloads using all laps."""
import argparse
import json
import math
import statistics
import sys
from pathlib import Path


def check(name: str, values: list[float]) -> None:
    if not values or not all(0 < x < math.inf for x in values):
        raise ValueError(f"{name}: invalid measurement")
    spread = (max(values) - min(values)) / statistics.mean(values)
    if spread > .30:
        raise ValueError(f"{name}: spread {spread:.1%} exceeds 30%")


def series(run: dict) -> dict[str, list[float]]:
    if run["status"] != "complete":
        raise ValueError("incomplete run")
    data = {}
    plan = run["plan"]
    count = run["options"]["passes"]
    if not plan or count < 2 or len(run["laps"]) != len(plan) * count:
        raise ValueError("missing laps")
    for i, lap in enumerate(run["laps"]):
        turn, offset = divmod(i, len(plan))
        name = lap["name"]
        if lap["pass"] != turn + 1 or name != plan[~offset if turn % 2 else offset]:
            raise ValueError(f"wrong lap {name}")
        data.setdefault(name, []).append(lap["value"])
        if name.startswith("read "):
            data.setdefault("first " + name, []).append(lap["answers"][0]["first_s"])
    for name, values in data.items():
        check(name, values)
    for t in (0, 1):
        for size in [*run["options"]["contexts"], "all"]:
            rows = [v for k, v in data.items() if k.startswith("write ") and k.endswith(f" {t}")
                    and (size == "all" or k.split()[2] == str(size))]
            if rows:
                data[f"mean {size} {t}"] = [statistics.mean(col) for col in zip(*rows)]
    data["room"] = [run["room"]]
    check("room", data["room"])
    return data


def cell(values: list[float]) -> str:
    return f"{statistics.mean(values):.5g} [{min(values):.5g}, {max(values):.5g}]"


def table(run: dict, new: dict | None = None) -> None:
    old = series(run)
    if new:
        right = series(new)
        if any(run[k] != new[k] for k in ("model", "options", "hardware", "plan", "corpus",
                                           "effective_targets")):
            raise ValueError("different model, options, cards, workload or Python text")
    print(f"{'figure':32} {'old' if new else 'mean [min, max]':32}" + ("new" if new else ""))
    for name, left in old.items():
        slow = name.split()[0] in ("first", "turn", "pause")
        unit = "tokens" if name == "room" else "s" if slow else "tok/s"
        line = f"{name + ' ' + unit:32} {cell(left):32}"
        if new:
            other = right[name]
            change = statistics.mean(other) - statistics.mean(left)
            spread = max(max(x) - min(x) for x in (left, other))
            result = "within spread"
            if abs(change) > spread and (max(left) < min(other) or max(other) < min(left)):
                if name == "room":
                    result = "more" if change > 0 else "less"
                else:
                    result = "faster" if (change < 0) == slow else "slower"
            line += f"{cell(other):32} {result}"
        print(line.rstrip())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old", type=Path)
    parser.add_argument("new", type=Path)
    args = parser.parse_args()
    try:
        table(json.loads(args.old.read_text()), json.loads(args.new.read_text()))
    except (OSError, ValueError, TypeError, KeyError, IndexError) as e:
        sys.exit(f"INCONCLUSIVE: {e}")
