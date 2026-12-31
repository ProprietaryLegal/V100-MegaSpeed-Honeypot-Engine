# SPDX-License-Identifier: Apache-2.0
"""Exercise the two-card host store with public tokens from muse_words.py.

Use --plan first. The trial asks each chat for 16 greedy words from cold,
ends it and asks it again after enough other starts to force evictions.
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

MOST = 16
LENGTHS = (200_000, 400_000, 600_000, 800_000, 1_000_000, 1_000_000)


def prompts(path: Path, lengths: tuple[int, ...]) -> list[list[int]]:
    tokens = max((json.loads(line)["prompt"] for line in path.read_text().splitlines()), key=len)
    if len(tokens) < 4096:
        raise ValueError("supply at least one 4096-token public prompt")
    first = {}
    for i, token in enumerate(tokens):
        first.setdefault(token, i)
    if len(first) < len(lengths):
        raise ValueError("need a distinct first word for each cold chat")
    chats = []
    for i, size in zip(first.values(), lengths):
        cycle = tokens[i:] + tokens[:i]
        chats.append(cycle * (size // len(cycle)) + cycle[:size % len(cycle)])
    return chats


def trial(args: argparse.Namespace) -> None:
    if args.short:
        lengths, order = (32768, 49152, 65536), [1, 0, 2]
        target, host = 147456, 4_000_000_000
    elif args.pair:
        lengths, order = (200000, 200003), [1, 0]
        target, host = 400003, 12_000_000_000
    elif args.lengths:
        lengths, last = args.lengths, len(args.lengths) - 1
        target, host = sum(lengths), args.host
        order = [*range(last, -1, -2), *range(last - 1, -1, -2)]
    else:
        lengths = LENGTHS * (args.million // 4)
        target, host = args.million * 1_000_000, 115_000_000_000 * (args.million // 4)
        order = [i + j for i in reversed(range(0, len(lengths), 6)) for j in (3, 1, 5, 2, 0, 4)]
    chats = prompts(args.questions, lengths)
    if sorted(order) != list(range(len(chats))) or sum(map(len, chats)) != target:
        raise ValueError("incomplete resume workload")
    options = [str(args.pack), "--windows", "16", "--room", str(args.room), "--host-room", str(host), "--cache", str(args.cache)]
    if args.chats is not None:
        options += ["--chats", str(args.chats)]
    result = subprocess.run([args.program, "check", *options], text=True, stdout=subprocess.PIPE, check=True)
    print(result.stdout, end="", flush=True)
    layout = re.search(r"host store (\d+) bytes across 2 cards, 1 teams with (\d+) common", result.stdout)
    live = re.search(r"(\d+) tokens per chat, \d+ slots and (\d+) shared pages", result.stdout)
    if not layout or not live:
        raise ValueError("need the two-card plan with common and host pages")
    pinned, saved = map(int, layout.groups())
    longest, common = map(int, live.groups())
    if not max(map(len, chats)) + MOST <= longest:
        raise ValueError("the longest active chat cannot fit")
    if not common * 16 < sum(map(len, chats)) <= saved * 16 or not 0 < pinned <= host:
        raise ValueError("need room for all starts on the host and forced eviction on the cards")
    print("tokens", list(map(len, chats)), "resume order", order, "planned cache bytes", pinned, flush=True)
    if args.plan:
        return
    if len(args.card) != 2 or len(set(args.card)) != 2 or not args.kernels:
        raise ValueError("supply --kernels DIR and two different --card BUS arguments")
    program = [args.program, "words", *options, "--kernels", args.kernels]
    for card in args.card:
        program += ["--card", card]
    cases = [(state, i) for state, ids in [("cold", range(len(chats))), ("resume", order)] for i in ids]
    # Send the same input as ordinary words clients, one question per line, without --together.
    requests = "".join(json.dumps(dict(name=f"{state}-{i}", prompt=chats[i], most=MOST),
                                  separators=(",", ":")) + "\n" for state, i in cases)
    job = subprocess.run(program, input=requests, text=True, capture_output=True)
    print(job.stderr, file=sys.stderr, flush=True)
    job.check_returncode()
    report = re.search(r"host pages (\d+) common, \d+ window, (\d+) bytes total", job.stderr)
    if not report or tuple(map(int, report.groups())) != (saved, pinned):
        raise ValueError("inconclusive host allocation, plan and run must agree")
    cold = {}
    for (state, i), line in zip(cases, job.stdout.splitlines(), strict=True):
        r = json.loads(line)
        name, words = r["name"], r["words"]
        if name != f"{state}-{i}" or len(words) != MOST or r["end"] != "length" or not 0 < r["first_us"] <= r["all_us"]:
            raise ValueError(f"incomplete reply {r}")
        if state == "cold":
            if r["known"] != 0:
                raise ValueError(f"{name} shared a prefix")
            cold[i] = words
        else:
            if r["known"] != len(chats[i]) - 1:
                raise ValueError(f"{name} reused {r['known']} of {len(chats[i]) - 1} expected tokens")
            if words != cold[i]:
                raise ValueError(f"{name} changed {cold[i]} to {words}")
        print(name, "known", r["known"], "first_us", r["first_us"], "words", words)
    fetched = re.search(r"rank 0: \d+ saves, (\d+) loads", job.stderr)
    if not fetched or int(fetched[1]) == 0:
        raise ValueError("inconclusive: no chat had to come back from main memory")
    print(len(chats), "resumes matched, pinned cache bytes", pinned)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program", type=Path)
    parser.add_argument("pack", type=Path)
    parser.add_argument("questions", type=Path)
    parser.add_argument("--room", type=int, default=33_552_334_848)
    parser.add_argument("--cache", type=int, choices=(8, 16), default=16)
    parser.add_argument("--chats", type=int)
    parser.add_argument("--host", type=int, default=115_000_000_000, help="bytes of main memory for finished chats, with --lengths")
    workload = parser.add_mutually_exclusive_group()
    workload.add_argument("--million", type=int, choices=(4, 8), default=4)
    workload.add_argument("--short", action="store_true", help="32K through 64K. Limit --room to force an eviction")
    workload.add_argument("--pair", action="store_true", help="two chats just over 200K together with their replies")
    workload.add_argument("--lengths", type=lambda words: [int(n) for n in words.split(",")], help="the chats' tokens, with commas. The last one read comes back first, then every other")
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--kernels", type=Path)
    parser.add_argument("--card", action="append", default=[])
    args = parser.parse_args()
    args.program = args.program.resolve(strict=True)
    trial(args)
