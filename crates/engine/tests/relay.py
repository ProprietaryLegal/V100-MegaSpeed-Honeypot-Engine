#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Two real teams through /v1/completions. Supply the executable printed
by build.sh DIR test --release -p honeypot --bin honeypot --no-run, the
twelve-layer pack, libraries and the public questions.jsonl used for scores.
Run only on reserved cards, in the order in which the teams should load.
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import socket
import struct
import subprocess as sp
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from time import monotonic
from typing import Iterator


def require(ok: bool, message: str) -> None:
    if not ok:
        raise RuntimeError(message)


def xids() -> int:
    return len(sp.check_output(["journalctl", "--quiet", "-k", "-b", "-g",
                               "NVRM: Xid", "--no-pager"]).splitlines())


def cards(indices: list[int], small: bool) -> tuple[str, list[str]]:
    details = sp.check_output([
        "nvidia-smi", "--query-gpu=index,uuid,pci.bus_id,name,memory.free,power.limit",
        "--format=csv,noheader,nounits"], text=True)
    available = {int(i): row for i, *row in (line.split(", ") for line in details.splitlines())}
    pins, buses = [], []
    for i in indices:
        pin, bus, name, free, watts = available[i]
        print(f"card {i} {name} free {free} MiB limit {watts} W")
        minimum = 6_000_000_000 if small else 31000 * 2**20
        require(int(free) * 2**20 >= minimum, f"insufficient free room on card {i}")
        require(("3090" if small else "V100") in name, f"wrong card {i}")
        pins.append(pin)
        buses.extend(["--card", bus])
    return ",".join(pins), buses


class Log:
    def __init__(self, proc: sp.Popen[str]) -> None:
        self.lines: list[str] = []
        self.changed = threading.Condition()
        self.ended = False
        self.proc = proc
        self.reader = threading.Thread(target=self.read)
        self.reader.start()

    def read(self) -> None:
        assert self.proc.stdout
        for line in self.proc.stdout:
            print(line.rstrip(), flush=True)
            with self.changed:
                self.lines.append(line)
                self.changed.notify_all()
        with self.changed:
            self.ended = True
            self.changed.notify_all()

    def count(self, phrase: str) -> int:
        with self.changed:
            return sum(phrase in line for line in self.lines)

    def expect(self, phrase: str, before: int = 0) -> None:
        with self.changed:
            ready = self.changed.wait_for(lambda: self.ended or self.count(phrase) > before,
                                          timeout=None if phrase == "answers on" else 15)
            require(ready and self.count(phrase) > before, f"missing server event {phrase}")


def check_steps(lines: list[str], at: int, rows: int, layers: int) -> None:
    counts = {"home": 0, "helper": 0}
    seen: set[tuple[str, str]] = set()
    for line in lines:
        if not line.startswith("relay-door "):
            continue
        _, side, start, length, door, calls, micros = line.split()
        require((int(start), int(length)) == (at, rows), "wrong piece timed")
        require((side, door) not in seen and side in counts, "unexpected step table")
        seen.add((side, door))
        require(int(calls) > 0 and float(micros) >= 0, "invalid step time")
        if door in ("attention_keep_all", "attention_keep_window"):
            counts[side] += int(calls)
    require(all(counts.values()) and sum(counts.values()) == layers, f"incomplete step table {counts}")


@contextmanager
def serve(a: argparse.Namespace, mode: str) -> Iterator[Log]:
    small = len(a.cards) == 2
    indices = a.cards[:1] if small and mode == "control" else a.cards
    pins, buses = cards(indices, small)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=pins, HONEYPOT_TRACE_STAGED="1")
    sample = (1537, 512, 12) if small else (53249, 4096, 52)
    measure = mode == "on" and a.test != "damage"
    if measure:
        env["HONEYPOT_TRACE_RELAY_ROW"] = str(sample[0])
    options = (["--room", "5700000000", "--windows", "4", "--chats", "2",
                "--pass", "512", "--longest", "8192", "--drafts", "0"] if small
               else ["--pass", "8192", "--longest", "131072"])
    args = ["serve", str(a.pack), "--kernels", str(a.kernels), "--host", "127.0.0.1",
            "--port", str(a.port), "--name", "muse-glimmer", *buses, *options,
            "--relay", mode]
    cmd = [a.binary, "--ignored", "--exact", "relay_pair::serve", "--nocapture"] if small else [a.binary, *args]
    print(f"starting {mode} on {indices} with {options}", flush=True)
    before = xids()
    print("Xid lines before", before)
    proc = sp.Popen(cmd, env=env, stdin=sp.PIPE if small else sp.DEVNULL, stdout=sp.PIPE, stderr=sp.STDOUT, text=True)
    if small:
        assert proc.stdin
        proc.stdin.write("\n".join(args) + "\n")
        proc.stdin.close()
    print("server pid", proc.pid)
    log = Log(proc)
    stop, fault = threading.Event(), threading.Event()

    def guard() -> None:
        try:
            while not stop.wait(1):
                if xids() != before:
                    raise RuntimeError("new Xid")
        except BaseException:
            fault.set()
            proc.terminate()
            raise

    monitor = threading.Thread(target=guard)
    monitor.start()
    try:
        log.expect("answers on")
        if small:
            usage = sp.check_output(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                                     "--format=csv,noheader,nounits"], text=True)
            used = [int(m) for p, m in (line.split(", ") for line in usage.splitlines()) if int(p) == proc.pid]
            print("server MiB", used)
            require(len(used) == len(indices) and max(used) * 2**20 <= 6_000_000_000, "check card budget")
        yield log
        require(proc.poll() is None or a.test == "damage", "server ended early")
    finally:
        if proc.poll() is None:
            proc.terminate()
        proc.wait()
        log.reader.join()
        stop.set()
        monitor.join()
        after = xids()
        print("server exit", proc.returncode, "Xid lines after", after)
        if after != before or fault.is_set():
            sp.run(["nvidia-smi", "--query-gpu=index,name,memory.used,temperature.gpu,power.draw",
                    "--format=csv"], check=True)
            raise RuntimeError("card check failed")
    require(proc.returncode == (74 if a.test == "damage" else 0), "unexpected server exit")
    if measure:
        check_steps(log.lines, *sample)


@dataclass(frozen=True)
class Word:
    number: int
    score: bytes
    best: dict[str, bytes]


def ask(port: int, q: dict, stream: bool = False) -> http.client.HTTPConnection:
    body = dict(model="muse-glimmer", prompt=q["prompt"], max_tokens=q["most"],
                ignore_eos=True, return_token_ids=True, stream=stream,
                **(q.get("draw") or {"temperature": 0}))
    if not stream:
        body.update(logprobs=5, return_tokens_as_token_ids=True)
    conn = http.client.HTTPConnection("127.0.0.1", port)
    conn.request("POST", "/v1/completions", json.dumps(body), {"Content-Type": "application/json"})
    return conn


def scores(port: int, q: dict, *, known: int) -> list[Word]:
    start = monotonic()
    conn = ask(port, q)
    try:
        response = conn.getresponse()
        raw = response.read()
        require(response.status == 200, f"bad response {response.status} {raw[:180]}")
        data = json.loads(raw)
    finally:
        conn.close()
    cached = data["usage"]["prompt_tokens_details"]["cached_tokens"]
    require(cached == known, f"unequal cuts: wanted {known} cached rows, got {cached}")
    choice = data["choices"][0]
    logs = choice["logprobs"]
    items = zip(choice["token_ids"], logs["token_logprobs"], logs["top_logprobs"], strict=True)
    words = [Word(i, struct.pack("!f", s), {k: struct.pack("!f", v) for k, v in top.items()})
             for i, s, top in items]
    require(len(words) == q["most"], "short answer")
    # A plain completion also returns the draw if it missed the top five.
    for word in words:
        drawn = f"token_id:{word.number}"
        require(word.best.get(drawn) == word.score, "missing or wrong drawn score")
        above = sum(struct.unpack("!f", s)[0] > struct.unpack("!f", word.score)[0]
                    for s in word.best.values())
        require(len(word.best) == 5 or (len(word.best) == 6 and above == 5), "incomplete top five")
    print(f"{len(q['prompt'])} rows, {cached} cached, {len(words)} words in {monotonic()-start:.4f} s", flush=True)
    return words


def equal(control: list[Word], result: list[Word]) -> None:
    for i, (wanted, got) in enumerate(zip(control, result, strict=True)):
        require(wanted == got, f"word {i} differs: {wanted}, {got}")
    print(f"{len(result)} IDs, scores and top five match bit for bit")


def small_pair(a: argparse.Namespace, q: list[dict]) -> None:
    long = dict(q[2], prompt=q[2]["prompt"] + q[10]["prompt"] + q[22]["prompt"])
    with serve(a, "control") as single:
        # Match the cold second team below. Even one cached row changes the last cut.
        control = {3: scores(a.port, q[3], known=0)}
        for i in [7, 22]:
            control[i] = scores(a.port, q[i], known=1)
        expected = scores(a.port, long, known=1)
        require(single.count("relay home") == 0, "control used the helper")
    with serve(a, "on") as pair:
        equal(control[3], scores(a.port, q[3], known=0))
        for i in [7, 22]:
            before = pair.count("relay home")
            ahead = pair.count("relay ahead")
            equal(control[i], scores(a.port, q[i], known=1))
            require(pair.count("relay home") >= before + 2, "both passes must be lent")
            require(pair.count("relay ahead") > ahead, "drained between adjacent passes")
        # Close after the first checked pass, with another pass under way.
        began, left = pair.count("relay take"), pair.count("relay drain")
        done = pair.count("relay home")
        released = pair.count("relay free")
        other = dict(q[6], prompt=q[6]["prompt"] + q[7]["prompt"] + q[22]["prompt"])
        abandoned = ask(a.port, other, stream=True)
        pair.expect("relay home", done)
        pair.expect("relay take", began + 1)
        assert abandoned.sock
        abandoned.sock.shutdown(socket.SHUT_RDWR)
        abandoned.close()
        pair.expect("relay drain", left)
        pair.expect("relay free", released)
        require(pair.count("relay home") - done == pair.count("relay take") - began, "undrained borrower")
        print("client left with a loan in flight, both sides drained")
        before = pair.count("relay ahead")
        equal(expected, scores(a.port, long, known=1))
        require(pair.count("relay ahead") > before, "could not lend again after departure")
        # A streaming writer on the first team must keep the lender busy.
        writer = ask(a.port, dict(q[1], most=512), stream=True)
        stream = writer.getresponse()
        require(stream.status == 200, "stream refused")
        words = (json.loads(line[6:])["choices"][0] for line in stream if line.startswith(b"data: {"))
        next(w for w in words if w.get("token_ids"))
        before = pair.count("relay take")
        equal(control[3], scores(a.port, q[3], known=0))
        metrics = http.client.HTTPConnection("127.0.0.1", a.port)
        metrics.request("GET", "/metrics")
        active = metrics.getresponse().read().splitlines()
        metrics.close()
        require(b"honeypot_active_answers 1" in active, "writer ended before the other read")
        next(w for w in words if w.get("token_ids"))
        require(before == pair.count("relay take"), "borrowed from a writer")
        stream.close()
        writer.close()
        print("writer kept its team during the other read")


def damage(a: argparse.Namespace, q: list[dict]) -> None:
    """Use a private damaged build, never a fault switch in the release."""
    with serve(a, "on") as pair:
        conn = ask(a.port, q[7])
        try:
            response = conn.getresponse()
            require(response.status >= 500, "answered on spoiled data")
        except (ConnectionResetError, http.client.RemoteDisconnected):
            pass
        finally:
            conn.close()
        pair.expect("damaged relay payload")
        require(pair.proc.wait() == 74, "expected a refused exchange")
    require(pair.count("HONEYPOT-FAULT 74") == 1, "expected a single refused exchange")
    require(pair.count("relay home") == 0, "released a spoiled piece")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test", choices=["small", "damage"])
    for key in ["binary", "pack", "kernels", "questions"]:
        parser.add_argument(key, type=Path)
    parser.add_argument("--cards", type=lambda s: list(map(int, s.split(","))), required=True)
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    require(len(set(args.cards)) == len(args.cards) == 2, "need two different cards")
    require(1024 <= args.port <= 65535, "bad port")
    with args.questions.open() as source:
        questions = list(map(json.loads, source))
    (small_pair if args.test == "small" else damage)(args, questions)


if __name__ == "__main__":
    main()
