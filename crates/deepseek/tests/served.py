# SPDX-License-Identifier: Apache-2.0
"""served.py SERVED.ANSWERS OUTPUT [--short-pair]

Feed served.jsonl twice to one 'honeypot words' process. The second pass
starts with the placement left by the first. Include seeded draws. The
twelve-card reference has one pass. Compare timings only after equality.
With --short-pair, run the first 15 prompts twice, then the last five
twice. A partial run in either order is inconclusive.
"""

import argparse
import json
from pathlib import Path


def check(reference: Path, output: Path, *, short_pair: bool = False) -> None:
    expected = [json.loads(row) for row in reference.read_text().splitlines()]
    count = len(expected)
    if count != 20 or len({row["name"] for row in expected}) != count:
        raise SystemExit("inconclusive, need the 20 distinct served.answers references")
    groups = [expected[:15], expected[15:]] if short_pair else [expected]
    schedule = [(run, row) for group in groups for run in ("cold", "warm") for row in group]
    seen = 0
    tokens = 0
    with output.open() as answers:
        for line in answers:
            if seen >= len(schedule):
                raise SystemExit(f"extra answer at row {seen + 1}")
            run, want = schedule[seen]
            got = json.loads(line)
            label = run + " " + want["name"]
            if want["name"] != got["name"]:
                raise SystemExit(f"{label} received {got['name']}")
            words, other = want["words"], got["words"]
            if words != other:
                pos = next((i for i, (x, y) in enumerate(zip(words, other)) if x != y),
                           min(len(words), len(other)))
                raise SystemExit(f"{label} token {pos} expected {words[pos:pos + 4]} got {other[pos:pos + 4]}")
            if want["end"] != got["end"]:
                raise SystemExit(f"{label} expected {want['end']} got {got['end']}")
            seen += 1
            tokens += len(words)
            print(label, len(words), "tokens", got["known"], "known",
                  got["first_us"], "first us", got["all_us"], "total us")
    if seen != 2 * count:
        raise SystemExit(f"inconclusive, matched {seen} of {2 * count} answers")
    print(f"{seen} answers and stops equal across both passes, {tokens} tokens")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--short-pair", action="store_true")
    args = parser.parse_args()
    check(args.reference, args.output, short_pair=args.short_pair)
