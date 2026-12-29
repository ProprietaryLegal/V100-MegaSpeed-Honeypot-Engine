#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""For tuning, not for the page: how fast several chats write side by side, with answers of full length.

  several.py http://127.0.0.1:PORT [--chats 2,4,8,16] [--laps 2] [--context 1000] [--answer 400] [--temperature 1] [--rounds]

The four tasks of the bench by turns behind so much text, each chat read before the clock starts. For each number of chats: the sum of the chats' own speeds
(as on the page) and all words over the time from the first word to the last, the middle of all laps. One server for each setting that is compared, one after the other.
--rounds: also how many words a chat gets at a time, and how long after the ones before."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from statistics import median

from prompts import ASK, Text
from stream import Server
from workloads import user


def turns(arrivals: list[float]) -> int:
    """How often words came: what comes within three milliseconds came together."""
    return 1 + sum(b - a > 0.003 for a, b in zip(arrivals, arrivals[1:]))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("url")
    p.add_argument("--model", default="")
    p.add_argument("--chats", type=lambda s: [int(n) for n in s.split(",")], default=[2, 4, 8, 16])
    p.add_argument("--temperature", type=float, default=1)
    p.add_argument("--rounds", action="store_true")
    for name, default in [("laps", 2), ("context", 1000), ("answer", 400)]:
        p.add_argument("--" + name, type=int, default=default)
    a = p.parse_args()
    server = Server(a.url, a.model)
    text, tasks = Text(server), list(ASK)
    for n in a.chats:
        own, wall, each = [], [], []
        for lap in range(a.laps):
            chats = [user(text.piece(a.context, task, a.answer) + "\n\n---\n\n" + ASK[task]) for task in (tasks[i % len(tasks)] for i in range(n))]
            with ThreadPoolExecutor(n) as pool:
                list(pool.map(lambda c: server.ask(c, 1, effort="low"), chats))
                replies = list(pool.map(lambda x: server.ask(x[1], a.answer, a.temperature, "low", 100 * lap + x[0], full=True), enumerate(chats)))
            own.append(sum(r.speed for r in replies))
            wall.append(n * (a.answer - 1) / (max(r.arrivals[-1] for r in replies) - min(r.arrivals[0] for r in replies)))
            each += [((r.tokens - 1) / (turns(r.arrivals) - 1), 1e3 * (r.arrivals[-1] - r.arrivals[0]) / (turns(r.arrivals) - 1)) for r in replies]
        print(f"{n:3} chats  {median(own):7.1f}  {median(wall):7.1f} words a second   laps " + " ".join(f"{x:.1f}" for x in own), flush=True)
        if a.rounds:
            words, times = zip(*each)
            print(f"           {sum(words) / len(words):.2f} words every {sum(times) / len(times):.2f} ms for each chat ({min(words):.2f} to {max(words):.2f} words)", flush=True)


if __name__ == "__main__":
    main()
