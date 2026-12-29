# SPDX-License-Identifier: Apache-2.0
"""A crowd of callers in one thread. Each asks a server on this machine over HTTP, as a program does, and notes when what came.

A person is a generator: it yields an Ask and is given the Answer, or yields a Rest and is woken after it. One loop serves them all, so the callers take little of the
processors that the server is measured on, and `away` says how long the loop itself was busy at most: no shorter pause of the server can be trusted."""
from __future__ import annotations

import heapq
import json
import selectors
import socket
import time
from collections.abc import Generator, Iterable
from dataclasses import dataclass, field

now = time.perf_counter


@dataclass(frozen=True)
class Ask:
    body: dict
    path: str = "/v1/chat/completions"
    leaves_after: int | None = None  # hangs up at so many pieces of text
    deaf: float = 0.0  # reads nothing for so many seconds, from its first piece of text on
    keeps: bool = False  # the text of the answer is wanted


@dataclass(frozen=True)
class Rest:
    seconds: float


@dataclass
class Answer:
    began: float  # the first byte of the question goes out
    sent: float = 0.0  # the last one is with the system
    head: float = 0.0  # the answer's head is there
    arrivals: list[float] = field(default_factory=list)  # each time text came
    pieces: int = 0
    text: str = ""
    finish: str = ""
    usage: dict = field(default_factory=dict)
    ended: float = 0.0
    left: bool = False  # hung up itself

    @property
    def first(self) -> float:
        """From the last byte of the question to the first text, or to the end of an answer whose words show none."""
        return (self.arrivals[0] if self.arrivals else self.ended) - self.sent

    @property
    def words(self) -> int:
        return self.usage["completion_tokens"]

    def pauses(self) -> list[float]:
        return [b - a for a, b in zip(self.arrivals, self.arrivals[1:])]


Person = Generator["Ask | Rest", "Answer | None", None]


class Broken(Exception):
    """An answer that did not come as it should."""


class Line:
    """One question on its way and its answer."""

    def __init__(self, ask: Ask, port: int, person: Person) -> None:
        self.ask, self.person = ask, person
        body = json.dumps(ask.body).encode()
        head = f"POST {ask.path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {len(body)}\r\nConnection: close\r\n\r\n"
        self.out = memoryview(head.encode() + body)
        self.answer = Answer(now())
        self.socket = socket.create_connection(("127.0.0.1", port))
        self.socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.socket.setblocking(False)
        self.raw = b""
        self.chunked = False
        self.length = -1
        self.events = b""
        self.whole = False

    def send(self) -> bool:
        """True: all of the question is with the system."""
        self.out = self.out[self.socket.send(self.out):]
        if self.out:
            return False
        self.answer.sent = now()
        return True

    def hear(self) -> bool:
        """Takes what is there. True: nothing more comes."""
        data = self.socket.recv(1 << 20)
        at = now()
        if not data:
            raise Broken(f"the answer broke off after {self.answer.pieces} pieces")
        self.raw += data
        if not self.answer.head and not self.begins(at):
            return False
        if self.chunked:
            self.unwrap()
            *events, self.events = self.events.split(b"\n\n")
            if sum(self.event(event) for event in events):
                self.answer.arrivals.append(at)
        elif len(self.raw) >= self.length:
            self.one(json.loads(self.raw))
            self.answer.arrivals.append(at)
            self.whole = True
        self.answer.ended = at
        return self.whole

    def begins(self, at: float) -> bool:
        head, behind, rest = self.raw.partition(b"\r\n\r\n")
        if not behind:
            return False
        first, *lines = head.decode("latin-1").split("\r\n")
        fields = {name.lower(): value.strip() for name, _, value in (line.partition(":") for line in lines)}
        if first.split()[1] != "200":
            raise Broken(f"{first}: {rest[:300].decode(errors='replace')}")
        self.answer.head, self.raw = at, rest
        self.chunked = fields.get("transfer-encoding", "") == "chunked"
        self.length = -1 if self.chunked else int(fields["content-length"])
        return True

    def unwrap(self) -> None:
        """Takes the whole chunks out of `raw`."""
        at = 0
        while (line := self.raw.find(b"\r\n", at)) >= 0:
            size = int(self.raw[at:line].split(b";")[0], 16)
            if len(self.raw) < line + 2 + size + 2:
                break
            self.events += self.raw[line + 2:line + 2 + size]
            at = line + 2 + size + 2
            if size == 0:
                self.whole = True
                break
        self.raw = self.raw[at:]

    def event(self, event: bytes) -> int:
        """1 if it brought text."""
        data = b"".join(line[5:].strip() for line in event.split(b"\n") if line.startswith(b"data:"))
        return 0 if data in (b"", b"[DONE]") else self.one(json.loads(data))

    def one(self, said: dict) -> int:
        if "error" in said:
            raise Broken(f"the server says {said['error']}")
        answer = self.answer
        answer.usage = said.get("usage") or answer.usage
        came = 0
        for choice in said.get("choices", []):
            piece = choice.get("delta") or choice.get("message") or choice
            text = (piece.get("reasoning_content") or piece.get("reasoning") or "") + (piece.get("content") or piece.get("text") or "")
            answer.finish = choice.get("finish_reason") or answer.finish
            if text or piece.get("tool_calls"):
                came = 1
                answer.text += text if self.ask.keeps else ""
        answer.pieces += came
        return came


class Crowd:
    def __init__(self, port: int) -> None:
        self.port = port
        self.away = 0.0
        self.lines = selectors.DefaultSelector()
        self.wakes: list[tuple[float, int, Person | Line]] = []
        self.count = 0

    def later(self, seconds: float, who: Person | Line) -> None:
        self.count += 1
        heapq.heappush(self.wakes, (now() + seconds, self.count, who))

    def step(self, person: Person, answer: Answer | None) -> None:
        try:
            wish = person.send(answer)
        except StopIteration:
            return
        if isinstance(wish, Rest):
            self.later(wish.seconds, person)
        else:
            line = Line(wish, self.port, person)
            self.lines.register(line.socket, selectors.EVENT_READ if line.send() else selectors.EVENT_WRITE, line)

    def over(self, line: Line) -> None:
        self.lines.unregister(line.socket)
        line.socket.close()
        self.step(line.person, line.answer)

    def run(self, people: Iterable[Person]) -> None:
        """Returns when everybody has what it wanted. An answer that breaks off is a fault of the whole run."""
        for person in people:
            self.step(person, None)
        try:
            while self.wakes or self.lines.get_map():
                wait = max(0.0, self.wakes[0][0] - now()) if self.wakes else None
                ready = self.lines.select(wait)
                began = now()
                for key, _ in ready:
                    self.serve(key.data)
                while self.wakes and self.wakes[0][0] <= now():
                    who = heapq.heappop(self.wakes)[2]
                    if isinstance(who, Line):
                        self.lines.register(who.socket, selectors.EVENT_READ, who)
                    else:
                        self.step(who, None)
                self.away = max(self.away, now() - began)
        finally:
            for key in list(self.lines.get_map().values()):
                key.fileobj.close()
            self.lines.close()

    def serve(self, line: Line) -> None:
        if line.out:
            if line.send():
                self.lines.modify(line.socket, selectors.EVENT_READ, line)
            return
        before = line.answer.pieces
        if line.hear():
            self.over(line)
        elif line.ask.leaves_after is not None and line.answer.pieces >= line.ask.leaves_after:
            line.answer.left = True
            self.over(line)
        elif line.ask.deaf and before == 0 < line.answer.pieces:
            self.lines.unregister(line.socket)
            self.later(line.ask.deaf, line)
