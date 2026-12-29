# SPDX-License-Identifier: Apache-2.0
"""Run one slice of the Nano table on a fresh, local server."""
from __future__ import annotations

import argparse
import hashlib
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools/bench"))
from prompts import ASK, Text
from stream import Answer, Chat, Server
from workloads import cold, unfit, user

READ = (984, 3718, 15040, 56020, 115808, 224470, 584851)
WRITE = {"prose": (955, 60048, 121676), "law": (948, 56654, 119510),
         "code": (958, 56868, 123734), "reasoning": (1048, 56073, 111236)}
TURN = ((1200, 174526), (4240, 170580))


def check_length(answer: Answer, size: int) -> Answer:
    if answer.prompt != size:
        raise ValueError(f"wrong prompt length {answer.prompt}, expected {size}")
    return answer


def full(answer: Answer, length: int, chat: Chat) -> Answer:
    if why := unfit(answer, length, chat):
        raise ValueError(why)
    return answer


def together(server: Server, chats: list[Chat], limit: int, temperature: int, cached: bool) -> None:
    for chat in chats:
        # A template control word alone gives an empty SSE text interval.
        check_length(cold(server.ask(chat, 8)), 8000)
    gate = Barrier(len(chats))

    def run(i: int) -> Answer:
        chat = chats[i]
        gate.wait()
        return check_length(full(server.ask(chat, limit, temperature, seed=i + 1), limit, chat), 8000)

    with ThreadPoolExecutor(len(chats)) as pool:
        replies = list(pool.map(run, range(len(chats))))
    hits = [r.cached for r in replies]
    print(f"{len(chats)} chats cached {hits}, temperature {temperature}, answer {limit}")
    if cached and min(hits) < 7984:
        raise ValueError("at least one preloaded chat replayed more than the final page")
    if max(r.arrivals[0] for r in replies) >= min(r.arrivals[-1] for r in replies):
        raise ValueError("the writing intervals did not overlap")
    rates = [r.speed for r in replies]
    print(f"{len(chats)} chats sum {sum(rates):.2f} slowest {min(rates):.2f} tokens/s")


class Questions:
    def __init__(self, server: Server) -> None:
        self.server = server
        self.source = Text(server).all

    def make(self, name: str, size: int, task: str, prior: Chat | None = None) -> Chat:
        s = self.server
        start = int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], "little") % (len(self.source) // 2)
        prefix = f"# {name}\n" + self.source[start:start + size * 8]  # a word seldom has more letters
        end = "\n\n---\n\n" + task
        history = prior or []

        def count(text: str) -> int:
            return s.request("/tokenize", dict(model=s.model, messages=history + user(text)))["count"]

        # Both servers count a chat. Only the new one also decodes IDs.
        # A character boundary can skip a token count, e.g. identifiers split
        # into several pieces. Finish the last line with single-token words.
        lo, hi = 0, len(prefix)
        while lo < hi:
            middle = (lo + hi) // 2
            if count(prefix[:middle] + "\n# a" + end) <= size:
                lo = middle + 1
            else:
                hi = middle
        # Keep the comment nonempty. Tekken merges a bare '#' with following
        # newlines, but splits " a" into a separate word after another letter.
        piece = prefix[:lo-1] + "\n# a"
        gap = size - count(piece + end)
        if gap < 0 or lo == len(prefix):
            raise ValueError(f"{name} could not bracket {size} tokens")
        content = piece + " a" * gap + end
        actual = count(content)
        if actual != size:
            raise ValueError(f"{name} assembled to {actual} tokens, expected {size}")
        digest = hashlib.sha256(content.encode()).hexdigest()[:16]
        print(f"{name} {size} digest {digest}", flush=True)
        return history + user(content)


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("port", type=int)
    cli.add_argument("work", choices=["read", "write", "chats", "repeat", "turn"])
    cli.add_argument("cases", type=int, nargs="+", help="one-based size columns or chat counts")
    cli.add_argument("--answer", type=int, default=800)
    cli.add_argument("--temperature", type=int, choices=(0, 1), default=0)
    a = cli.parse_args()
    if a.work not in ("chats", "repeat") and a.temperature:
        cli.error("--temperature applies only to chats or repeat")
    s = Server(f"http://127.0.0.1:{a.port}", "")
    q = Questions(s)
    warm = user("The capital of France is")
    s.ask(warm, 8)
    s.ask(warm, 8)
    for case in a.cases:
        i = case - 1
        if i < 0:
            cli.error("case numbers start at 1")
        if a.work in ("chats", "repeat"):
            tasks = list(ASK.values())
            chats = [q.make(f"chat {case}.{k}", 8000, tasks[k % len(tasks)]) for k in range(case)]
            together(s, chats, a.answer, a.temperature, a.work == "chats")
        elif a.work == "read":
            chat = q.make(f"read {case}", READ[i], "In one sentence: what does this text do?")
            r = check_length(cold(s.ask(chat, 8)), READ[i])
            print(f"read {r.prompt} in {r.first:.4f} s, {r.prompt/r.first:.2f} tokens/s")
        elif a.work == "write":
            for kind, sizes in WRITE.items():
                chat = q.make(f"{kind} {case}", sizes[i], ASK[kind])
                r = check_length(full(cold(s.ask(chat, a.answer)), a.answer, chat), sizes[i])
                print(f"{kind} {r.prompt} {r.speed:.2f} tokens/s")
        else:
            added, total = TURN[i]
            chat = q.make(f"start {case}", total - added, "What is this text about?")
            first = check_length(cold(s.ask(chat, 64)), total - added)
            chat.append({"role": "assistant", "content": first.text})
            more = q.make(f"turn {case}", total, "In one sentence: how does this part fit?", chat)
            r = check_length(s.ask(more, 32), total)
            if not r.cached or total - r.cached > 2 * added + 600:
                raise ValueError(f"history reread, only {r.cached} cached")
            print(f"turn {added} of {total} in {r.first*1000:.1f} ms")


if __name__ == "__main__":
    main()
