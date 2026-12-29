# SPDX-License-Identifier: Apache-2.0
"""Check every returned ID and report one-chat pass and write wall time separately."""
from __future__ import annotations

import json
from pathlib import Path
import sys


def read(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if not rows:
        raise ValueError(f"{path}: no rows")
    return rows


def check(questions: list[dict], expected: list[dict], result: Path) -> None:
    replies = read(result)
    tokens = rounds = written = elapsed = 0
    longest = (0, 0)
    for i, (q, ref, a) in enumerate(zip(questions, expected, replies, strict=True)):
        if q["name"] != a["name"] or a["name"] != ref["name"]:
            raise ValueError(f"{result}: wrong question at {i}")
        if len(ref["words"]) != q["most"] or a["end"] != ref["end"] or ref["end"] != "length":
            raise ValueError(f"{result}: stopped early at {i}")
        if a["words"] != ref["words"]:
            j = next((k for k, (u, v) in enumerate(zip(a["words"], ref["words"])) if u != v),
                     min(len(ref["words"]), len(a["words"])))
            raise ValueError(f"{result} question {i} word {j}: {a['words'][j:j+1]} expected {ref['words'][j:j+1]}")
        fresh = len(q["prompt"]) - a["known"]
        duration = a["all_us"] - a["first_us"]
        count = len(a["words"]) - 1
        if not (0 < fresh <= len(q["prompt"]) and duration > 0 and a["first_us"] > 0 and 1 <= a["rounds"] <= count):
            raise ValueError(f"{result}: inconsistent times, round count or read length at {i}")
        if fresh > longest[0]:
            longest = (fresh, a["first_us"])
        elapsed += duration
        tokens += count + 1
        written += count
        rounds += a["rounds"]
        print(f"{result.stem} {i:2} pass {fresh:4} words in {a['first_us']:8} us, "
              f"{a['rounds']:2} rounds at {duration/a['rounds']:.1f} us, {1e6*count/duration:.2f} words/s")
    rows, first = longest
    print(f"{result.stem} {tokens} matching IDs, {rounds} write rounds at {elapsed/rounds:.1f} us, "
          f"{1e6*written/elapsed:.2f} words/s, longest pass {rows} in {first} us = {1e6*rows/first:.2f} words/s")


if __name__ == "__main__":
    files = list(map(Path, sys.argv[1:]))
    if len(files) < 3:
        raise SystemExit("results.py QUESTIONS TP1 TP2 [TP4]")
    prompts, reference = map(read, files[:2])
    if len(prompts) != 24 or sum(q["most"] for q in prompts) != 576:
        raise ValueError("expected the 12 greedy and 12 sampled questions")
    for path in files[2:]:
        check(prompts, reference, path)
