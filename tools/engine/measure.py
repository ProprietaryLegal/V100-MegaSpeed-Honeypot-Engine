#!/usr/bin/env -S python3 -B
# SPDX-License-Identifier: Apache-2.0
"""What a serving engine costs beside its cards: processor time, memory, waits of its callers. It looks from outside, so any server with the usual chat API is measured alike.

  measure.py run URL --out FILE [--only NAME,...] [--extra JSON]   all figures of a server that runs on this machine
  measure.py start --out FILE --url URL [--cold PATH ...] -- COMMAND   from the command to the first word, and from the signal to free cards
  measure.py table THEIRS OURS                                     two records beside each other"""
from __future__ import annotations

import argparse
import json
import os
import random
import signal
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "bench"))

import outside
from callers import Answer, Ask, Crowd, Person, Rest
from prompts import Text
from stream import Server

LONG = 250_000


def middle(values: list[float]) -> float:
    return statistics.median(values)


def part(values: list[float], share: float) -> float:
    """The value under which this share of them lies."""
    return sorted(values)[min(len(values) - 1, int(share * len(values)))]


class Case:
    """The server under measure and the text it is asked about."""

    def __init__(self, url: str, extra: dict, texts: int = 0) -> None:
        self.server = Server(url, "")
        self.port, self.model, self.longest = self.server.port, self.server.model, self.server.longest
        self.pid = outside.listener(self.port)
        self.text = Text(self.server, 3_000_000 * texts)  # every server is asked the same
        self.extra = extra
        self.figures: dict[str, dict] = {}
        self.noise = 0.0

    def tell(self, name: str, value: float, unit: str, better: str, **more: object) -> None:
        self.figures[name] = dict(value=value, unit=unit, better=better, **more)
        print(f"  {name:58} {value:12.4g} {unit:12} {json.dumps(more) if more else ''}", flush=True)

    def ask(self, messages: list[dict], most: int, *, temperature: float = 1.0, seed: int = 1, leaves_after: int | None = None, deaf: float = 0.0, keeps: bool = False) -> Ask:
        body = dict(model=self.model, messages=messages, max_tokens=most, temperature=temperature, seed=seed, ignore_eos=True, stream=True,
                    stream_options={"include_usage": True}, **self.extra)
        return Ask(body, leaves_after=leaves_after, deaf=deaf, keeps=keeps)

    def chat(self, words: int, task: str = "Go on writing in the manner of this text.") -> list[dict]:
        return [{"role": "user", "content": self.text.piece(words, task, 4096) + "\n\n---\n\n" + task}]

    def crowd(self, people: list[Person]) -> None:
        crowd = Crowd(self.port)
        crowd.run(people)
        self.noise = max(self.noise, crowd.away)

    def all(self, asks: list[Ask]) -> list[Answer]:
        """All ask at once."""
        answers: list[Answer] = []

        def person(ask: Ask) -> Person:
            answer = yield ask
            answers.append(answer)
        self.crowd([person(ask) for ask in asks])
        return answers

    def one(self, ask: Ask) -> Answer:
        return self.all([ask])[0]


def idle(case: Case) -> None:
    """Nobody asks anything."""
    time.sleep(10)
    before = outside.look(case.pid)
    time.sleep(60)
    use = outside.between(before, outside.look(case.pid))
    case.tell("idle: processor time in a minute", 1000 * use.ran * 60 / use.seconds, "ms", "less")
    case.tell("idle: threads woken in a second", use.wakes / use.seconds, "", "less", busiest=[(name, round(share, 4)) for name, share in use.busiest[:4]])


def write(count: int, words: int = 800) -> Callable[[Case], None]:
    """So many chats of a thousand words, all known, write at the same time."""
    def run(case: Case) -> None:
        chats = [case.chat(1000) for _ in range(count)]
        case.all([case.ask(chat, 1) for chat in chats])
        before = outside.look(case.pid)
        answers = case.all([case.ask(chat, words, seed=k) for k, chat in enumerate(chats)])
        use = outside.between(before, outside.look(case.pid))
        said = sum(a.words for a in answers)
        name = f"write {count}: "
        case.tell(name + "processor time for a thousand words", 1000 * use.ran / said, "s", "less", words=said, seconds=round(use.seconds, 2))
        case.tell(name + "processors in use", use.processors, "", "less", spinning=use.spinning, busiest=[(n, round(s, 3)) for n, s in use.busiest[:8]])
        case.tell(name + "words a second", said / (max(a.ended for a in answers) - min(a.sent for a in answers)), "words/s", "more")
        pauses = [p for a in answers for p in a.pauses()]
        case.tell(name + "longest wait for the next word", 1000 * max(pauses), "ms", "less", one_in_a_hundred=round(1000 * part(pauses, .99), 2), middle=round(1000 * middle(pauses), 2))
        case.tell(name + "pieces a word", sum(a.pieces for a in answers) / said, "", "more")
    return run


def read(case: Case) -> None:
    """Prompts of 30,000 words that nobody knows."""
    uses, times = [], []
    for _ in range(3):
        ask = case.ask(case.chat(30_000), 1)
        before = outside.look(case.pid)
        answer = case.one(ask)
        use = outside.between(before, outside.look(case.pid))
        uses.append(1000 * use.ran / answer.usage["prompt_tokens"])
        times.append(answer.usage["prompt_tokens"] / answer.first)
    case.tell("read: processor time for a thousand words", middle(uses), "s", "less", all=[round(u, 4) for u in uses])
    case.tell("read: words a second", middle(times), "words/s", "more", all=[round(t) for t in times])


def beside(case: Case) -> None:
    """Three long texts are read one after the other and nobody writes. Meanwhile somebody asks a short question every 1.3 seconds, whether the one before has its answer or not."""
    lengths = 57_000, 60_000, 63_000  # so that their last passes are of different length
    whole: list[Answer] = []
    waits: list[float] = []

    def reader() -> Person:
        for words in lengths:
            whole.append((yield case.ask(case.chat(words), 1)))

    def asker(k: int) -> Person:
        for n in range(k + 1):
            yield Rest(1.3 if n else .4)
            if len(whole) == len(lengths):
                return
        waits.append((yield case.ask(case.chat(100), 1)).first)
    case.crowd([reader(), *(asker(k) for k in range(160))])
    name = "beside a long read: "
    case.tell(name + "first word of a short question", 1000 * middle(waits), "ms", "less", longest=round(1000 * max(waits), 1), all=[round(1000 * w) for w in waits])
    case.tell(name + "its words a second", sum(a.usage["prompt_tokens"] for a in whole) / sum(a.first for a in whole), "words/s", "more", all=[round(a.usage["prompt_tokens"] / a.first) for a in whole])


def new(case: Case) -> None:
    """Questions that nobody has asked before come to a server that has nothing else to do, one after the other."""
    for words, times in (100, 21), (1000, 21), (8000, 7):
        answers = []
        for _ in range(times):
            time.sleep(.05)
            answers.append(case.one(case.ask(case.chat(words), 1)))
        case.tell(f"new {words}: first word", 1000 * middle([a.first for a in answers]), "ms", "less", words=answers[-1].usage["prompt_tokens"],
                  least=round(1000 * min(a.first for a in answers), 2), most=round(1000 * max(a.first for a in answers), 2))


def again(words: int, times: int) -> Callable[[Case], None]:
    """A conversation that is known but for its last question: what stands around the cards' work."""
    def run(case: Case) -> None:
        size = min(words, case.longest - 5000)
        chat = case.chat(size)
        case.one(case.ask(chat, 1))
        chat += [{"role": "assistant", "content": "Yes."}, {"role": "user", "content": "Go on."}]
        case.one(case.ask(chat, 1))
        answers = []
        for _ in range(times):
            time.sleep(.05)
            answers.append(case.one(case.ask(chat, 1)))
        name = f"again {words}: "
        known = answers[-1].usage.get("prompt_tokens_details", {}).get("cached_tokens")
        case.tell(name + "first word", 1000 * middle([a.first for a in answers]), "ms", "less", words=answers[-1].usage["prompt_tokens"], known=known,
                  least=round(1000 * min(a.first for a in answers), 2), most=round(1000 * max(a.first for a in answers), 2))
        case.tell(name + "end behind the last word", 1000 * middle([a.ended - a.sent - a.first for a in answers]), "ms", "less")
        spelled = []
        for _ in range(5):
            began = time.perf_counter()
            case.server.request("/tokenize", {"model": case.model, "messages": chat})
            spelled.append(time.perf_counter() - began)
        case.tell(name + "its words over /tokenize", 1000 * middle(spelled), "ms", "less")
    return run


def open_lines(case: Case) -> None:
    """Two hundred connections stand open, and nobody asks anything over them."""
    import socket
    chat = case.chat(100)
    case.one(case.ask(chat, 1))
    alone = [case.one(case.ask(chat, 1)).first for _ in range(9)]
    memory = outside.memory(case.pid)["VmRSS"]
    lines = [socket.create_connection(("127.0.0.1", case.port)) for _ in range(200)]
    time.sleep(12)
    before = outside.look(case.pid)
    time.sleep(10)
    use = outside.between(before, outside.look(case.pid))
    beside = [case.one(case.ask(chat, 1)).first for _ in range(9)]
    more = outside.memory(case.pid)["VmRSS"] - memory
    for line in lines:
        line.close()
    case.tell("200 open lines: processor time in a minute", 1000 * use.ran * 60 / use.seconds, "ms", "less")
    case.tell("200 open lines: first word", 1000 * middle(beside), "ms", "less", alone=round(1000 * middle(alone), 2))
    case.tell("200 open lines: more memory", more, "MiB", "less")


def slow_reader(case: Case) -> None:
    """A caller hears its first word and then reads nothing for ten seconds, while another one writes beside it."""
    slow, other = case.chat(1000), case.chat(1000)
    got: dict[str, Answer | str] = {}

    def person(name: str, ask: Ask) -> Person:
        got[name] = yield ask
    try:
        case.crowd([person("slow", case.ask(slow, 4000, deaf=10.0)), person("other", case.ask(other, 1500))])
    except Exception as why:  # what became of it is the figure
        got["broken"] = str(why)
    whole = isinstance(got.get("slow"), Answer) and got["slow"].words == 4000
    case.tell("slow reader: its answer is whole", float(whole), "", "more", why=got.get("broken", ""))
    if isinstance(got.get("other"), Answer):
        case.tell("slow reader: longest wait of the one beside it", 1000 * max(got["other"].pauses()), "ms", "less")


def leaver(count: int) -> Callable[[Case], None]:
    """All places are taken and one more waits. One hangs up: how soon does the one that waits hear its first word?"""
    def run(case: Case) -> None:
        chats = [case.chat(300) for _ in range(count + 1)]
        case.all([case.ask(chat, 1) for chat in chats])
        times = []
        for lap in range(5):
            hung: list[float] = []
            answers: list[Answer] = []

            def writer(k: int, lap: int = lap) -> Person:
                answer = yield case.ask(chats[k], 700, seed=lap, leaves_after=60 if k == 0 else None)
                if k == 0:
                    hung.append(time.perf_counter())
                    assert answer.left

            def waiter(lap: int = lap) -> Person:
                yield Rest(.15)
                answers.append((yield case.ask(chats[count], 1, seed=lap)))
            case.crowd([writer(k) for k in range(count)] + [waiter()])
            times.append(answers[0].sent + answers[0].first - hung[0])
        case.tell("leaver: its place is free after", 1000 * middle(times), "ms", "less", all=[round(1000 * t, 1) for t in times])
    return run


def load(seconds: float, count: int) -> Callable[[Case], None]:
    """So many people with questions of different lengths, who come, read their answers and go. The same people ask the same things of each server."""
    def run(case: Case) -> None:
        end = time.perf_counter() + seconds
        answers: list[Answer] = []
        beside = {"left": 0}

        def person(k: int) -> Person:
            dice = random.Random(7000 + k)
            yield Rest(.2 * k)
            while time.perf_counter() < end:
                words = int(30 * 400 ** dice.random())
                chat = [{"role": "user", "content": case.text.all[(at := dice.randrange(len(case.text.all) - 60_000)):at + 4 * words] + "\n\nWhat does this do?"}]
                most, seed, what, rest = dice.choice([1, 20, 90, 300, 700]), dice.randrange(1 << 30), dice.random(), dice.random()
                if what < .1:
                    yield case.ask(chat, most, seed=seed, leaves_after=1 + most // 3)
                    beside["left"] += 1
                    continue
                answer = yield case.ask(chat, most, seed=seed, keeps=True)
                answers.append(answer)
                if what < .4:
                    chat += [{"role": "assistant", "content": answer.text}, {"role": "user", "content": "Go on."}]
                    answers.append((yield case.ask(chat, most, seed=seed)))
                if rest < .3:
                    yield Rest(8 * dice.random())
        before = outside.look(case.pid)
        case.crowd([person(k) for k in range(count)])
        use = outside.between(before, outside.look(case.pid))
        said, asked = sum(a.words for a in answers), sum(a.usage["prompt_tokens"] for a in answers)
        firsts, pauses = [a.first for a in answers], [p for a in answers for p in a.pauses()]
        name = f"load {count}: "
        case.tell(name + "words a second in all", said / use.seconds, "words/s", "more", words=said, asked=asked, answers=len(answers), seconds=round(use.seconds, 1), left=beside["left"])
        case.tell(name + "first word, middle", 1000 * middle(firsts), "ms", "less")
        case.tell(name + "first word, one in twenty waits longer", 1000 * part(firsts, .95), "ms", "less")
        case.tell(name + "first word, longest", 1000 * max(firsts), "ms", "less")
        case.tell(name + "longest wait for the next word", 1000 * max(pauses), "ms", "less", one_in_a_hundred=round(1000 * part(pauses, .99), 1), one_in_a_thousand=round(1000 * part(pauses, .999), 1))
        case.tell(name + "processor time for a thousand words", 1000 * use.ran / said, "s", "less", processors=round(use.processors, 2))
    return run


def memory(case: Case) -> None:
    for name, mib in outside.memory(case.pid).items():
        case.tell(f"memory: {name}", mib, "MiB", "less")
    held = outside.cards(case.pid)
    if held:
        case.tell("memory: on the fullest card", max(held.values()), "MiB", "less", cards=list(held.values()))


PLAN: dict[str, Callable[[Case], None]] = {
    "idle": idle, "write1": write(1, 2000), "write4": write(4), "write16": write(16), "write64": write(64, 400), "read": read, "beside": beside, "new": new, "again": again(1000, 21), "again-long": again(LONG, 9),
    "open": open_lines, "slow": slow_reader, "leaver": leaver(16), "load": load(300, 16), "memory": memory,
}


def run(arguments: argparse.Namespace) -> int:
    case = Case(arguments.url, json.loads(arguments.extra), arguments.texts)
    names = arguments.only.split(",") if arguments.only else list(PLAN)
    if arguments.seats != 16:
        PLAN["leaver"] = leaver(arguments.seats)
    record = dict(begun=time.strftime("%FT%TZ", time.gmtime()), url=arguments.url, model=case.model, longest=case.longest, plan=names, words=arguments.words,
                  processors=os.cpu_count(), figures=case.figures, failed={})
    for name in names:
        print(name, flush=True)
        try:
            PLAN[name](case)
        except Exception as why:  # one figure that cannot be had is told as such, and the others are still wanted
            record["failed"][name] = f"{type(why).__name__}: {why}"
            print(f"  INCONCLUSIVE {name}: {why}", flush=True)
        record["noise_ms"] = 1000 * case.noise
        Path(arguments.out).write_text(json.dumps(record, indent=1))
    print(f"the callers themselves were busy for {1000 * case.noise:.1f} ms at most")
    return bool(record["failed"])


def drop(paths: list[str]) -> None:
    """The system forgets what it holds of these files, so that they come from the drive again."""
    for path in map(Path, paths):
        for file in [path] if path.is_file() else [p for p in path.rglob("*") if p.is_file()]:
            fd = os.open(file, os.O_RDONLY)
            os.fsync(fd)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            os.close(fd)


def first_word(url: str, extra: dict, server: subprocess.Popen, end: float) -> None:
    """Returns when a question has been answered."""
    model = None
    while True:
        if server.poll() is not None:
            raise SystemExit(f"the server ended with {server.returncode}")
        if time.perf_counter() > end:
            raise SystemExit("no answer in time")
        try:
            if model is None:
                with urllib.request.urlopen(url + "/v1/models", timeout=5) as answer:
                    model = json.load(answer)["data"][0]["id"]
            body = dict(model=model, messages=[{"role": "user", "content": "Hello"}], max_tokens=1, **extra)
            with urllib.request.urlopen(urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=60) as answer:
                json.load(answer)
            return
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            time.sleep(.01)


def start(arguments: argparse.Namespace) -> int:
    drop(arguments.cold)
    began = time.perf_counter()
    with open(arguments.log, "wb") as log:
        server = subprocess.Popen(arguments.command, stdout=log, stderr=log)
    first_word(arguments.url, json.loads(arguments.extra), server, began + 900)
    ready = time.perf_counter() - began
    held = outside.cards(server.pid)
    time.sleep(2)
    server.send_signal(signal.SIGTERM)
    told = time.perf_counter()
    server.wait(120)
    gone = time.perf_counter() - told
    record = dict(cold=bool(arguments.cold), first_word_s=ready, gone_s=gone, cards=held, status=server.returncode, words=arguments.words)
    Path(arguments.out).write_text(json.dumps(record, indent=1))
    print(json.dumps(record))
    return 0


def table(theirs: dict, ours: dict) -> None:
    print(f"{'figure':60} {'theirs':>12} {'ours':>12} unit")
    for name, old in theirs["figures"].items():
        new = ours["figures"].get(name)
        if new is None:
            print(f"{name:60} {old['value']:12.4g} {'-':>12} {old['unit']}")
            continue
        behind = new["value"] > old["value"] if old["better"] == "less" else new["value"] < old["value"]
        print(f"{name:60} {old['value']:12.4g} {new['value']:12.4g} {old['unit']:8} {'BEHIND' if behind else ''}".rstrip())
    for side, record in (("theirs", theirs), ("ours", ours)):
        for name, why in record["failed"].items():
            print(f"INCONCLUSIVE {side}, {name}: {why}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    does = parser.add_subparsers(dest="does", required=True)
    one = does.add_parser("run")
    one.add_argument("url")
    one.add_argument("--only", default="")
    one.add_argument("--seats", type=int, default=16, help="so many chats the server writes at one time")
    one.add_argument("--texts", type=int, default=0, help="0 to 3: another number asks about other texts, for a server that knows these already")
    two = does.add_parser("start")
    two.add_argument("--url", required=True)
    two.add_argument("--cold", nargs="*", default=[], help="files or folders the system forgets first")
    two.add_argument("--log", default=os.devnull)
    two.add_argument("command", nargs="+")
    for each in (one, two):
        each.add_argument("--out", required=True)
        each.add_argument("--extra", default="{}", help="more fields of every question, as JSON")
        each.add_argument("--words", default="", help="the conditions, for whoever reads the record")
    both = does.add_parser("table")
    both.add_argument("theirs")
    both.add_argument("ours")
    arguments = parser.parse_args()
    if arguments.does == "table":
        table(*(json.loads(Path(path).read_text()) for path in (arguments.theirs, arguments.ours)))
        return 0
    return run(arguments) if arguments.does == "run" else start(arguments)


if __name__ == "__main__":
    sys.exit(main())
