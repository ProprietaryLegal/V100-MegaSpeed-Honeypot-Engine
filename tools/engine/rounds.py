#!/usr/bin/env -S python3 -B
# SPDX-License-Identifier: Apache-2.0
"""How long the cards stand still between two rounds of writing, and what a question costs before they hear of it. Looks at the server from outside: its calls to the driver
(bpftrace, needs root) and, for a server started with cards.so, the cards' own clocks.

  rounds.py URL --out FILE [--only 1,1@0,4,16,read,question,long,leaver] [--seen PATTERN] [--cards FILE] [--extra JSON]

4      so many chats that write at temperature 1; 4@0: at temperature 0, where every engine writes about the same text
--seen   the function a server enters when it knows that a card is through, for one that looks into memory instead of waiting in the driver
--cards  the file named by CARDS_OUT when the server was started"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import timeline
from callers import Answer
from driver import Moment, Watched, Watcher
from measure import LONG, Case, middle, part

Window = tuple[int, int]


@dataclass(frozen=True)
class Turn:
    """The end of one round and the begin of the next, as the server's threads saw them."""
    seen: int  # the first thread knew that its card was through
    put: int  # the first thing in line for a card after that
    first: int  # the first launch
    last: int  # the last thread's first launch


def turns(moments: list[Moment], window: Window) -> list[Turn]:
    """A round ends with the first `seen` behind a launch. Every thread that launches afterwards counts, up to the next such end."""
    begin, end = window
    out: list[Turn] = []
    seen, put, launches = 0, 0, []
    for m in sorted(moments, key=lambda m: m.at):
        if not begin <= m.at < end:
            continue
        if m.what == "seen" and (launches or not seen):
            if launches:
                out.append(Turn(seen, put or launches[0], launches[0], launches[-1]))
            seen, put, launches = m.at, 0, []
        elif m.what == "put" and seen and not put:
            put = m.at
        elif m.what == "go" and seen:
            launches.append(m.at)
    return out


def nanos(seconds: float) -> int:
    return round(1e9 * seconds)


def steady(answers: list[Answer]) -> Window:
    """While all of them were writing."""
    return nanos(max(a.arrivals[0] for a in answers)), nanos(min(a.arrivals[-1] for a in answers))


def said(answer: Answer, window: Window) -> float:
    """So many words of it came in this time, if every piece of text brings equally many."""
    return answer.words * sum(window[0] < nanos(at) <= window[1] for at in answer.arrivals) / len(answer.arrivals)


def still(work: dict[int, list[timeline.Span]], ends: list[int]) -> list[float]:
    """For each end of a round: how long the card that waited longest stood still around it, in microseconds. A card that had more in line did not wait."""
    out = []
    for at in ends:
        gaps = [gap for spans in work.values() if (gap := timeline.around(spans, at)) is not None]
        if gaps:
            out.append(max(gaps) / 1000)
    return out


class Look:
    def __init__(self, case: Case, seen: str, cards: str) -> None:
        self.case, self.seen, self.cards = case, seen, Path(cards) if cards else None

    def watch(self, does: Callable[[], None]) -> Watched:
        with Watcher(self.case.pid, self.seen) as watched:
            does()
            time.sleep(.2)
        return watched

    def work(self, window: Window) -> dict[int, list[timeline.Span]]:
        """The library writes twice a second."""
        time.sleep(1.5)
        return timeline.read(self.cards, *window)

    def write(self, count: int, temperature: float) -> None:
        case = self.case
        chats = [case.chat(1000) for _ in range(count)]
        case.all([case.ask(chat, 1) for chat in chats])
        answers: list[Answer] = []
        watched = self.watch(lambda: answers.extend(case.all([case.ask(chat, 800, seed=k, temperature=temperature) for k, chat in enumerate(chats)])))
        window = steady(answers)
        seconds = (window[1] - window[0]) / 1e9
        found = turns(watched.moments, window)
        if len(found) < 20:
            raise RuntimeError(f"only {len(found)} rounds were seen: what does the server call when a card is through?")
        name, rounds = f"rounds {count}{'' if temperature else ' at temperature 0'}: ", len(found)
        put, first, last = ([(getattr(t, which) - t.seen) / 1000 for t in found] for which in ("put", "first", "last"))
        case.tell(name + "last card launched behind the end of the last", middle(last), "us", "less", one_in_ten=round(part(last, .9), 1), longest=round(max(last), 1), first_put=round(middle(put), 1), first_launch=round(middle(first), 1), rounds=rounds)
        lengths = [(b.seen - a.seen) / 1000 for a, b in zip(found, found[1:])]
        words = sum(said(a, window) for a in answers)
        case.tell(name + "words a round", words / rounds, "", "more", words_a_second=round(words / seconds, 1))
        case.tell(name + "length of a round", 1e6 * seconds / rounds, "us", "less", middle=round(middle(lengths)), one_in_ten=round(part(lengths, .9)), longest=round(max(lengths)))
        case.tell(name + "calls of the driver a round", sum(watched.calls.values()) / rounds, "", "less", most=sorted(((n, f"{t} {c}") for (t, c), n in watched.calls.items()), reverse=True)[:6])
        case.tell(name + "time in those calls a round", sum(watched.inside.values()) / 1000 / rounds, "us", "less",
                  each={f"{t} {c}": round(ns / 1000 / watched.calls[t, c], 1) for (t, c), ns in sorted(watched.inside.items(), key=lambda one: -one[1])[:6]})
        if self.cards:
            work = self.work(window)
            waits = still(work, [t.seen for t in found])
            case.tell(name + "cards stand still at the end of a round", middle(waits), "us", "less", one_in_ten=round(part(waits, .9), 1))
            shares = [timeline.idle(card, spans, *window).share for card, spans in work.items()]
            case.tell(name + "share of the time in which a card does nothing", 100 * max(shares), "%", "less", cards=[round(100 * s, 2) for s in shares])

    def read(self) -> None:
        """One prompt of 60,000 words, or as many as go: pass behind pass."""
        case = self.case
        if not self.cards:
            raise RuntimeError("only the cards' own clocks tell what lies between two passes: start the server with cards.so")
        answer = case.one(case.ask(case.chat(min(60_000, case.longest - 5000)), 1))
        work = self.work((nanos(answer.sent), nanos(answer.ended)))
        begin, end = max(spans[0][0] for spans in work.values()), min(spans[-1][1] for spans in work.values())
        idles = [timeline.idle(card, [(max(a, begin), min(b, end)) for a, b in spans if b > begin and a < end], begin, end) for card, spans in work.items()]
        case.tell("read: share of the time in which a card does nothing", 100 * max(i.share for i in idles), "%", "less", cards=[round(100 * i.share, 2) for i in idles],
                  longest_us=round(max(max(i.above(0), default=0) for i in idles)), seconds=round((end - begin) / 1e9, 3), words=answer.usage["prompt_tokens"])

    def leaver(self, times: int = 5) -> None:
        """A caller hangs up in the middle of its answer. For how long do the cards still get work for it?"""
        case = self.case
        chat = case.chat(300)
        case.one(case.ask(chat, 1))
        hung: list[int] = []

        def laps() -> None:
            for lap in range(times):
                answer = case.one(case.ask(chat, 2000, seed=lap, leaves_after=60))
                hung.append(time.perf_counter_ns())
                assert answer.left
                time.sleep(1)
        watched = self.watch(laps)
        work = [m.at for m in watched.moments if m.what in ("put", "go")]
        still_ = [max((at - left for at in work if left <= at < left + 1_000_000_000), default=0) / 1e6 for left in hung]
        case.tell("leaver: the cards get work for it for", middle(still_), "ms", "less", all=[round(ms, 1) for ms in still_])

    def question(self, words: int, times: int = 9) -> None:
        """The next turn of a known conversation: from its last byte to the first launch, and from the cards' end to the last byte of the answer."""
        case = self.case
        chat = case.chat(min(words, case.longest - 5000))
        answers: list[Answer] = []

        def turn() -> None:
            time.sleep(.1)
            answers.append(case.one(case.ask(chat, 1)))
            chat.extend([{"role": "assistant", "content": "Yes."}, {"role": "user", "content": f"Go on, part {len(answers)}."}])

        def laps() -> None:
            for _ in range(times):
                turn()
        turn()  # nobody has read it before
        turn()
        answers.clear()
        watched = self.watch(laps)
        puts, goes, after = [], [], []
        for a in answers:
            mine = [m for m in watched.moments if nanos(a.sent) <= m.at <= nanos(a.ended) + 5_000_000]
            # from the caller's own last byte: a server also hears itself, and files, at its descriptors
            goes.append((min(m.at for m in mine if m.what == "go") - nanos(a.sent)) / 1000)
            puts.append((min(m.at for m in mine if m.what in ("put", "go")) - nanos(a.sent)) / 1000)
            after.append((max(m.at for m in mine if m.what == "told") - max(m.at for m in mine if m.what == "seen")) / 1000)
        name = f"question of {words}: "
        case.tell(name + "from its last byte to the first launch", middle(goes), "us", "less", words=answers[-1].usage["prompt_tokens"], first_put=round(middle(puts), 1), all=[round(b) for b in goes])
        case.tell(name + "from the cards' end to its last byte", middle(after), "us", "less", all=[round(a) for a in after])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("url")
    parser.add_argument("--out", required=True)
    parser.add_argument("--only", default="1,1@0,4,16,read,question,long,leaver")
    parser.add_argument("--seen", default="")
    parser.add_argument("--cards", default="")
    parser.add_argument("--extra", default="{}", help="more fields of every question, as JSON")
    parser.add_argument("--texts", type=int, default=1, help="0 to 3: another number asks about other texts, for a server that knows these already (measure.py has 0)")
    parser.add_argument("--words", default="", help="the conditions, for whoever reads the record")
    arguments = parser.parse_args()
    case = Case(arguments.url, json.loads(arguments.extra), arguments.texts)
    look = Look(case, arguments.seen, arguments.cards)
    record = dict(begun=time.strftime("%FT%TZ", time.gmtime()), url=arguments.url, model=case.model, longest=case.longest, words=arguments.words, figures=case.figures, failed={})
    for name in arguments.only.split(","):
        print(name, flush=True)
        try:
            if name[0].isdigit():
                count, _, temperature = name.partition("@")
                look.write(int(count), float(temperature or 1))
            else:
                {"read": look.read, "leaver": look.leaver, "question": lambda: look.question(1000), "long": lambda: look.question(LONG)}[name]()
        except Exception as why:  # one figure that cannot be had is told as such, and the others are still wanted
            record["failed"][name] = f"{type(why).__name__}: {why}"
            print(f"  INCONCLUSIVE {name}: {why}", flush=True)
        Path(arguments.out).write_text(json.dumps(record, indent=1))
    return bool(record["failed"])


if __name__ == "__main__":
    sys.exit(main())
