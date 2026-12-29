# SPDX-License-Identifier: Apache-2.0
"""One complete run. Times are monotonic seconds relative to each POST."""
from __future__ import annotations

import math
from typing import TypedDict


class Score(TypedDict):
    chosen: str
    logprob: float
    top: dict[str, float]


class Piece(TypedDict):
    s: float
    text: str
    ids: list[int]
    scores: list[Score]


class Row(TypedDict):
    name: str
    digest: str
    prompt_tokens: int
    limit: int
    cached: int | None
    finish: str
    text: str
    ids: list[int]
    pieces: list[Piece]
    start: float
    first_s: float
    end_s: float
    read_per_s: float
    write_per_s: float


class Run(TypedDict):
    url: str
    utc: str
    model: str
    jobs: int
    scores: bool
    text_input: bool
    names: list[str]
    rows: list[Row]


def check(row: Row) -> None:
    name = row["name"]
    pieces = row["pieces"]
    n = row["limit"]
    if not name or not pieces or n < 1 or row["finish"] != "length":
        raise ValueError(f"{name}: incomplete answer")
    ids = [number for p in pieces for number in p["ids"]]
    scores = [s for p in pieces for s in p["scores"]]
    if ids != row["ids"] or (ids and len(ids) != n) or (scores and len(scores) != n):
        raise ValueError(f"{name}: inconsistent ID or score count for {n} tokens")
    if any(type(i) is not int or i < 0 for i in ids):
        raise ValueError(f"{name}: invalid token ID")
    if any(not math.isfinite(x) for s in scores for x in [s["logprob"], *s["top"].values()]):
        raise ValueError(f"{name}: non-finite score")
    if "".join(p["text"] for p in pieces) != row["text"] or not (ids or row["text"]):
        raise ValueError(f"{name}: inconsistent or empty text")
    times = [p["s"] for p in pieces]
    if not all(math.isfinite(t) and t > 0 for t in times) or times != sorted(times):
        raise ValueError(f"{name}: bad stream times")


def summarize(run: Run) -> str:
    rows, jobs = run["rows"], run["jobs"]
    if jobs == 1:
        rate = sum(r["limit"] - 1 for r in rows) / sum(r["end_s"] - r["first_s"] for r in rows)
        return f"write {rate:.2f} tok/s"
    lines: list[str] = []
    for i in range(0, len(rows), jobs):
        group = rows[i:i + jobs]
        first = max(r["start"] + r["first_s"] for r in group)
        last = min(r["start"] + r["end_s"] for r in group)
        wall = max(r["start"] + r["end_s"] for r in group) - min(r["start"] for r in group)
        total = sum(r["limit"] for r in group)
        speed = sum(r["write_per_s"] for r in group)
        shared = f"{speed:.2f}" if last > first else "INCONCLUSIVE (no overlap)"
        lines.append(f'{group[0]["name"]} x{len(group)} sum {shared}, wall {total/wall:.2f} tok/s')
    return "\n".join(lines)
