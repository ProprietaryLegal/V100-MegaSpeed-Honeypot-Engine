# SPDX-License-Identifier: Apache-2.0
"""Compare two witness runs. Exit 0 equal, 1 different, 2 inconclusive."""
from __future__ import annotations

import argparse
import json
import sys
from itertools import zip_longest
from pathlib import Path

from record import Row, Run, Score, check, summarize


def read(path: Path) -> Run:
    run: Run = json.loads(path.read_bytes())
    names = [row["name"] for row in run["rows"]]
    if not names or names != run["names"] or len(names) != len(set(names)):
        raise ValueError(f"{path}: missing, duplicate or reordered answers")
    for row in run["rows"]:
        check(row)
    return run


def margin(s: Score, other: str) -> str:
    chosen, score = s["chosen"], s["logprob"]
    top = s["top"]
    if other not in top or other == chosen:
        runners = [v for k, v in top.items() if k != chosen]
        detail = f"runner-up gap {score-max(runners):.8g}" if runners else "no runner-up"
        return f"{score:.8g}, rival unavailable, {detail}"
    gap = score - top[other]
    tie = " TIE" if gap == 0 and score == max(top.values()) else ""
    return f"{score:.8g} vs {top[other]:.8g}, gap {gap:.8g}{tie}"


def scores(row: Row) -> list[Score]:
    return [s for p in row["pieces"] for s in p["scores"]]


def context(row: Row, index: int) -> tuple[str, str]:
    before = ""
    for p in row["pieces"]:
        size = len(p["ids"]) or len(p["scores"])
        if index < size:
            return before[-80:], p["text"]
        index -= size
        before += p["text"]
    raise ValueError("token outside recorded pieces")


def check_text(name: str, a: str, b: str) -> bool:
    if a == b:
        return True
    i = next(i for i, (x, y) in enumerate(zip_longest(a, b)) if x != y)
    print(f"{name} character {i+1}, before {a[max(0,i-80):i]!r}, "
          f"A {a[i:i+30]!r}, B {b[i:i+30]!r}")
    return False


def compare(a: Row, b: Row) -> bool:
    name = a["name"]
    sa, sb = scores(a), scores(b)
    left_tokens = [str(i) for i in a["ids"]]
    right_tokens = [str(i) for i in b["ids"]]
    if not a["ids"] or not b["ids"]:
        if not sa or not sb or any(s["chosen"].startswith("token_id:") for s in sa + sb):
            return check_text(name, a["text"], b["text"])
        left_tokens = [s["chosen"] for s in sa]
        right_tokens = [s["chosen"] for s in sb]
    for i, (x, y) in enumerate(zip(left_tokens, right_tokens, strict=True)):
        if x == y:
            for label, series in (("A", sa), ("B", sb)):
                if series:
                    s = series[i]
                    top = s["top"]
                    if top and s["logprob"] == max(top.values()):
                        tied = [k for k, v in top.items() if v == s["logprob"] and k != s["chosen"]]
                        if tied:
                            print(f"{name} token {i+1} {label} TIE, {x} also {tied}")
            continue
        before, left = context(a, i)
        _, right = context(b, i)
        print(f"{name} token {i+1}, before {before!r} {a['ids'][max(0,i-8):i]}, "
              f"A {x!r} {left!r}, B {y!r} {right!r}")
        for label, own, other, rival in (("A", sa, sb, y), ("B", sb, sa, x)):
            if own:
                target = f"token_id:{rival}"
                if target not in own[i]["top"] and other:
                    target = other[i]["chosen"]
                print(f"  {label} logprob {margin(own[i], target)}")
        return False
    return check_text(name, a["text"], b["text"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("A", type=Path)
    parser.add_argument("B", type=Path)
    args = parser.parse_args()
    a, b = read(args.A), read(args.B)
    if a["names"] != b["names"]:
        raise ValueError("different question lists")
    pairs = list(zip(a["rows"], b["rows"], strict=True))
    for left, right in pairs:
        if any(left[k] != right[k] for k in ("digest", "limit", "prompt_tokens")):
            raise ValueError(f'{left["name"]}: different prompts or limits')
    count = sum(not compare(left, right) for left, right in pairs)
    print("A", summarize(a))
    print("B", summarize(b))
    if any(a[k] != b[k] for k in ("jobs", "scores", "text_input")):
        print("Speed INCONCLUSIVE: different request settings")
    for x, y in pairs:
        if x["prompt_tokens"] >= 300:
            status = "cold" if x["cached"] == y["cached"] == 0 else "cache hit or unknown"
            print(f'{x["name"]} read {x["read_per_s"]:.1f} / {y["read_per_s"]:.1f} ({status}), '
                  f'write {x["write_per_s"]:.1f} / {y["write_per_s"]:.1f} tok/s')
    # Which script words a server shows as text is its own choice; the words themselves are not.
    alike = sum(bool(x["ids"]) and x["ids"] == y["ids"] for x, y in pairs)
    print(f"{alike} of {len(pairs)} answers have the same words, whatever their text shows")
    unit = "TEXT ONLY" if any(not x["ids"] or not y["ids"] for x, y in pairs) else "IDs and text"
    if count:
        print(f"DIFFERENT {count}/{len(pairs)} ({unit})")
        return 1
    print(f"EQUAL {len(pairs)} ({unit})")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, TypeError, IndexError, ArithmeticError) as exc:
        print(f"INCONCLUSIVE: {exc}", file=sys.stderr)
        sys.exit(2)
