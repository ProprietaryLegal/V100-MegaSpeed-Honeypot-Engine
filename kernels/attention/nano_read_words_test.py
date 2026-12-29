# SPDX-License-Identifier: Apache-2.0
"""Check greedy 32-token copying of the public benchmark text across a pass boundary."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

# Nano saves at the last complete page before the final query word.
PROMPT_ROWS = 4096 + 1
LENGTH = PROMPT_ROWS + 32
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "crates/nano/tests"))
from serve import ANSWER, PROMPT, verify


def prepare(pack: Path) -> None:
    sys.path[:0] = [str(ROOT / "crates/text/tests/witness"), str(ROOT / "tools/bench")]
    from prompts import PASSAGE
    from words import nano
    encode, _, _, _, _ = nano(pack / "tekken.json")
    ids = encode(PASSAGE + "\n\n")
    assert len(ids) > 32 and len(ids) < 1024
    # The expectation is part of the passage itself, independent of both engines.
    stream = (ids * (LENGTH // len(ids) + 1))[:LENGTH]
    print(json.dumps(stream))


def run(path: Path, program: str, options: list[str]) -> None:
    stream = json.loads(path.read_text())
    assert len(stream) == LENGTH
    cases = [("France", PROMPT, ANSWER), ("Ferry", stream[:PROMPT_ROWS], stream[PROMPT_ROWS:])]
    questions = "".join(json.dumps(dict(name=name, prompt=ids, most=32, ends=[])) + "\n"
                        for name, ids, _ in cases)
    answers = subprocess.run([program, "words", *options], input=questions, text=True,
                             stdout=subprocess.PIPE, check=True).stdout.splitlines()
    for (name, ids, expected), line in zip(cases, answers, strict=True):
        answer = json.loads(line)
        assert answer["name"] == name and answer["end"] == "length" and answer["known"] == 0, answer
        verify(answer["words"], expected)
        print(f"{name} {len(ids)} cold tokens, 32 correct, first {answer['first_us']} us", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action", required=True)
    commands.add_parser("prepare").add_argument("pack", type=Path)
    trial = commands.add_parser("run")
    trial.add_argument("passage", type=Path)
    trial.add_argument("program")
    trial.add_argument("options", nargs=argparse.REMAINDER)
    args = cli.parse_args()
    if args.action == "prepare":
        prepare(args.pack)
    else:
        run(args.passage, args.program, args.options)
