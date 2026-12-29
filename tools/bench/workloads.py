# SPDX-License-Identifier: Apache-2.0
import time
from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor
from itertools import count
from threading import Event

from prompts import ASK, PASSAGE, Text
from stream import Answer, Chat, Server


def user(text: str) -> Chat:
    return [{"role": "user", "content": text}]


def cold(a: Answer) -> Answer:
    if a.cached > max(256, .01 * a.prompt) or a.cached >= .9 * a.prompt:
        raise ValueError(f"cached {a.cached} of {a.prompt} tokens on a fresh request")
    return a


def unfit(a: Answer, length: int, chat: Chat) -> str:
    """Why this answer says nothing about writing, or nothing."""
    if a.tokens != length:
        return f"short answer {a.tokens}/{length}"
    # A long verbatim run from the document measures copying, even at low effort.
    document = chat[0]["content"].split("\n\n---\n\n")[0]
    if any(a.text[i:i + 256] in document for i in range(len(a.text) - 255)):
        return "answer copied a passage from the document"
    return ""


def plan(a: Namespace) -> list[str]:
    names = [f"read {n}" for n in a.reads] + [f"turn {n}" for n in a.turns]
    names += [f"write {k} {n} {t}" for n in a.contexts for k in a.kinds for t in (0, 1)]
    names += [f"quote {n}" for n in a.quotes] + [f"together {n}" for n in a.chats]
    names += [f"first {n} {size}" for n in a.feel for size in a.sizes]
    return names + [f"pause {n}" for n in a.feel]


class Bench:
    def __init__(self, servers: list[Server], options: Namespace):
        self.servers, self.a = servers, options
        self.s = servers[0]
        self.text = Text(self.s)

    def document(self, n: int, task: str, after: int) -> Chat:
        return user(self.text.piece(n, task, after) + "\n\n---\n\n" + task)

    def warm(self) -> list[Answer]:
        chat = self.document(60000, "One word: which language is this?", 32)
        first = cold(self.s.ask(chat, 32))
        second = self.s.ask(chat, 32)
        if second.cached == 0:
            raise ValueError("no cached tokens on repeated warm-up")
        return [first, second]

    def measure(self, name: str) -> tuple[float, list[Answer]]:
        kind, *args = name.split()
        a = self.a
        if kind == "write":
            task, size, temp = args
            chat = self.document(int(size), ASK[task], a.answer)
            r = cold(self.s.ask(chat, a.answer, int(temp), a.effort))
            # At temperature 1 a model may end before the limit or quote its text: then the same chat writes again with other dice. It is in store by then, which
            # the speed of writing does not feel.
            for seed in count(2):
                if not (why := unfit(r, a.answer, chat)):
                    return r.speed, [r]
                if temp == "0":
                    raise ValueError(why)
                r = self.s.ask(chat, a.answer, 1, a.effort, seed)
        n = int(args[0])
        if kind == "read":
            r = cold(self.s.ask(self.document(n, "In one sentence: what does this text do?", 8), 8))
            return r.prompt / r.first, [r]
        if kind == "turn":
            chat = self.document(a.turn_context, "In two sentences: what is this text about?", n + 400)
            first = cold(self.s.ask(chat, 64))
            chat.append({"role": "assistant", "content": first.text})
            chat += user(self.text.piece(n) + "\n\nIn one sentence: how does this part fit?")
            r = self.s.ask(chat, 32)
            added = r.prompt - first.prompt
            if added <= 0 or not r.cached or r.prompt - r.cached > 2 * added + 600:
                raise ValueError(f"turn reread history, {r.cached} cached, {added} new")
            return r.first, [first, r]
        if kind == "quote":
            # The passage is the same in every lap: a first line of its own keeps it from being in store already.
            before = f"# {time.time_ns()}\nKeep the marked passage for the question at the end.\n\nBEGIN PASSAGE\n{PASSAGE}\nEND PASSAGE\n\n"
            after = "\n\n---\n\nRepeat the text between BEGIN PASSAGE and END PASSAGE word for word. No marks, no explanation."
            chat = user(before + self.text.piece(n, before + after, 900) + after)
            r = cold(self.s.ask(chat, 900, effort=a.effort))
            if PASSAGE not in r.text or r.finish != "stop":
                raise ValueError("passage missing, changed or truncated")
            return r.speed, [r]
        return self.concurrent(kind, n, int(args[1]) if kind == "first" else a.chat_context)

    def concurrent(self, kind: str, n: int, size: int) -> tuple[float, list[Answer]]:
        a = self.a
        limit = 8 if kind == "first" else a.answer
        chats = [self.document(size, task, limit)
                 for task in (list(ASK)[i % len(ASK)] for i in range(n))]
        servers = [self.servers[i % len(self.servers)] for i in range(n)]
        primes = []
        if kind == "together":
            primes = [cold(s.ask(c, 1, effort=a.effort)) for s, c in zip(servers, chats)]
        if kind == "pause":
            reader = self.document(a.long, "In one sentence: what does this text do?", 8)
        dice, others = list(range(1, n + 1)), count(n + 1)
        while True:
            started = [Event() for _ in chats]
            with ThreadPoolExecutor(n) as pool:
                jobs = [pool.submit(s.ask, c, limit, 1, a.effort, dice[i], started[i])
                        for i, (s, c) in enumerate(zip(servers, chats))]
                if kind == "pause":
                    for event, job in zip(started, jobs):
                        event.wait()
                        if job.done():
                            job.result()
                            raise ValueError("writer ended before long read")
                    other = cold(self.s.ask(reader, 8))
                replies = [j.result() for j in jobs]
            # What they write together counts only while all of them write. With one that is unfit they all write again: that one with other dice, the rest with the same.
            unfits = [i for i, (r, chat) in enumerate(zip(replies, chats)) if kind == "together" and unfit(r, limit, chat)]
            if not unfits:
                break
            for i in unfits:
                dice[i] = next(others)
        if kind != "together":
            for r in replies:
                cold(r)
        if kind == "first":
            if max(r.start for r in replies) >= min(r.arrivals[-1] for r in replies):
                raise ValueError("first-word requests did not overlap")
            return max(r.first for r in replies), replies
        if max(r.arrivals[0] for r in replies) >= min(r.arrivals[-1] for r in replies):
            raise ValueError("writers did not overlap")
        if kind == "together":
            if any(not r.cached for r in replies):
                raise ValueError("pre-read chat was not cached")
            return sum(r.speed for r in replies), replies + primes
        if any(r.arrivals[-1] <= other.arrivals[0] for r in replies):
            raise ValueError("a writer stopped before the long prompt was read")
        gaps = [end - start for r in replies for start, end in zip(r.arrivals, r.arrivals[1:])
                if start < other.arrivals[0] and end > other.start]
        return max(gaps), replies + [other]
