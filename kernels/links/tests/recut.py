# SPDX-License-Identifier: Apache-2.0
"""Compare the same long questions through honeypot words with different pass limits."""
import sys
from pathlib import Path

from results import read


def answers(questions, path):
    choices = []
    for i, (q, a) in enumerate(zip(questions, read(path), strict=True)):
        if q["name"] != a["name"] or a["end"] != "length" or len(a["words"]) != q["most"]:
            raise ValueError(f"{path} question {i} missing or incomplete")
        choices.append(a["words"])
    return choices


if __name__ == "__main__":
    prompts, *runs = map(Path, sys.argv[1:])
    questions = read(prompts)
    if len(runs) < 2 or max(len(q["prompt"]) for q in questions) < 4096:
        raise ValueError("need two runs and at least one long prompt")
    reference = answers(questions, runs[0])
    for run in runs[1:]:
        got = answers(questions, run)
        for i, (a, b) in enumerate(zip(reference, got, strict=True)):
            if a != b:
                at = next(j for j, (x, y) in enumerate(zip(a, b, strict=True)) if x != y)
                raise ValueError(f"{run} question {i} first difference at word {at} from {runs[0]}")
        print(f"{run} matched {runs[0]} on {len(questions)} questions, {sum(map(len, got))} words")
