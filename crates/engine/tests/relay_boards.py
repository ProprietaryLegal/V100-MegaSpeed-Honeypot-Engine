#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Take the locks of both teams, always in the same order, for at most ten minutes. Run
plain teams, the same cuts without lending and the paired read.
"""
import argparse
import fcntl
import http.client
import json
import signal
import subprocess
import sys
from itertools import chain
from pathlib import Path
from statistics import median
from time import monotonic
from types import FrameType
from typing import TextIO

from relay import equal, require, scores, serve

BENCH = Path(__file__).resolve().parents[3] / "tools" / "bench"
sys.path.insert(0, str(BENCH))
from stream import Server
from workloads import Bench


def limit(signum: int, frame: FrameType | None) -> None:
    raise TimeoutError("end of board reservation")


def try_both(first: TextIO, second: TextIO) -> TextIO | None:
    """Return the one to wait for, holding neither. None means we hold both."""
    now = fcntl.LOCK_EX | fcntl.LOCK_NB
    try:
        fcntl.flock(first, now)
    except BlockingIOError:
        return first
    try:
        fcntl.flock(second, now)
    except BlockingIOError:
        fcntl.flock(first, fcntl.LOCK_UN)
        return second
    return None


def page(a: argparse.Namespace, mode: str) -> None:
    url = f"http://127.0.0.1:{a.port}"
    subprocess.run([sys.executable, "-B", str(BENCH / "several.py"), url, "--chats", "1,2,4,8,16",
                    "--context", "4000", "--answer", "500", "--temperature", "1",
                    "--laps", str(a.laps)], check=True)
    if mode == "off":
        return
    bench = Bench([Server(url, "muse-glimmer")],
                  argparse.Namespace(answer=500, effort="low", turn_context=31000))
    write = []
    for task in ["prose", "law", "code", "reasoning"]:
        for temp in (0, 1):
            speed, _ = bench.measure(f"write {task} 1000 {temp}")
            write.append(speed)
            print(f"{mode} write {task} T{temp} {speed:.2f} words/s", flush=True)
    print(f"{mode} single median {median(write):.2f}")
    for job in ["read 1000", "read 8000", "read 30000", "read 120000", "turn 900"]:
        _, replies = bench.measure(job)
        r = replies[-1]
        new = r.prompt - r.cached
        print(f"{mode} {job} prompt {r.prompt} cached {r.cached} new {new} "
              f"first {r.first:.4f} s, {new/r.first:.2f} new words/s", flush=True)


def first(port: int, prompt: list[int], mode: str, *, history: int = 0) -> None:
    """Stop the clock at the first nonempty text. Check any shared history."""
    body = dict(model="muse-glimmer", prompt=prompt, max_tokens=8, temperature=0,
                stream=True, stream_options={"include_usage": True}, ignore_eos=True)
    conn = http.client.HTTPConnection("127.0.0.1", port)
    elapsed, usage = None, {}
    try:
        start = monotonic()
        conn.request("POST", "/v1/completions", json.dumps(body), {"Content-Type": "application/json"})
        response = conn.getresponse()
        require(response.status == 200, f"bad completion status {response.status}")
        for raw in response:
            if not raw.startswith(b"data:"):
                continue
            data = raw[5:].strip()
            if data == b"[DONE]":
                require(not response.read().strip(), "trailing data")
                break
            item = json.loads(data)
            require("error" not in item, "completion failed")
            usage = item.get("usage") or usage
            if elapsed is None and any(c.get("text") for c in item["choices"]):
                elapsed = monotonic() - start
        else:
            raise RuntimeError("short stream")
    finally:
        conn.close()
    require(elapsed is not None and usage["completion_tokens"] == 8, "short answer")
    cached = usage["prompt_tokens_details"]["cached_tokens"]
    require(usage["prompt_tokens"] == len(prompt), "unexpected prompt length")
    reuse = cached == history if history else 0 <= cached <= 2
    require(reuse, f"unexpected prompt reuse of {cached} rows")
    print(f"{mode} exact {len(prompt)} cached {cached} first {elapsed:.4f} s, "
          f"{(len(prompt) - cached) / elapsed:.2f} new words/s", flush=True)


def reads(a: argparse.Namespace, prompts: list[list[int]], mode: str) -> None:
    for prompt in prompts:
        first(a.port, prompt, mode)
    url = f"http://127.0.0.1:{a.port}"
    bench = Bench([Server(url, "muse-glimmer")], argparse.Namespace(answer=500, effort="low", turn_context=31000))
    for job in ["read 30000", "read 120000", "turn 900"]:
        _, replies = bench.measure(job)
        r = replies[-1]
        print(f"{mode} {job} prompt {r.prompt} cached {r.cached} new {r.prompt-r.cached} first {r.first:.4f} s", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    for key in ["binary", "pack", "kernels", "questions"]:
        p.add_argument(key, type=Path)
    p.add_argument("--cards", type=lambda s: list(map(int, s.split(","))), required=True)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--locks", type=Path, nargs=2, required=True, help="a lock file for each team")
    p.add_argument("--laps", type=int, default=2)
    p.add_argument("--reads-only", action="store_true", help="repeat the reads after the plain teams have been measured")
    p.add_argument("--compare", type=Path, action="append", default=[], help="another paired executable for the same reads")
    a = p.parse_args()
    require(len(set(a.cards)) == len(a.cards) == 8, "need two teams of four")
    require(1024 <= a.port <= 65535 and a.laps > 0, "bad port or laps")
    require(not a.compare or a.reads_only, "additional splits require a read trial")
    a.test = "boards"
    signal.signal(signal.SIGALRM, limit)
    with a.locks[0].open("a") as first, a.locks[1].open("a") as second:
        while (busy := try_both(first, second)) is not None:
            # Wait for only the busy team, without holding either lock.
            print("waiting for", busy.name, flush=True)
            fcntl.flock(busy, fcntl.LOCK_EX)
            fcntl.flock(busy, fcntl.LOCK_UN)
        signal.alarm(555)
        print("both boards locked, home first", a.cards, flush=True)
        run(a)
    signal.alarm(0)


def run(a: argparse.Namespace) -> None:
    start = monotonic()
    with a.questions.open() as source:
        public = [json.loads(line)["prompt"] for line in source]
    # Different fresh beginnings and the same actual token sequences on both engines.
    def prompt(i: int, size: int) -> list[int]:
        corpus = list(chain.from_iterable(public[i:] + public[:i]))
        return (corpus * (size // len(corpus) + 1))[:size]

    # Only the beginning-of-sequence token is shared with an earlier request.
    requests = [(dict(prompt=prompt(i, n), most=8), cached)
                for i, n, cached in [(7, 8136, 0), (10, 29952, 1), (3, 119846, 1)]]
    fresh = [prompt(i, n) for i, n in [(4, 1157), (5, 8136), (6, 29952), (9, 119846)]]
    recycled = dict(prompt=prompt(11, 119846), most=8)
    if not a.reads_only:
        with serve(a, "off") as plain:
            page(a, "off")
            require(plain.count("relay take") == 0, "plain teams borrowed")
    with serve(a, "control") as control:
        reference = [scores(a.port, q, known=cached) for q, cached in requests]
        if a.reads_only:
            after = scores(a.port, recycled, known=1)
        if not a.reads_only:
            page(a, "control")
        require(control.count("relay take") == 0, "control used the lender")
    for binary in [a.binary, *a.compare]:
        a.binary = binary
        print(f"paired executable {binary}", flush=True)
        with serve(a, "on") as pair:
            for (q, cached), wanted in zip(requests, reference, strict=True):
                before = pair.count("relay take")
                equal(wanted, scores(a.port, q, known=cached))
                require(pair.count("relay take") > before, "expected a loan")
            if a.reads_only:
                require(pair.count("relay ahead") > 0, "no prefix submitted ahead")
                reads(a, fresh, "paired")
                # Verify scores when the window pool has turned over.
                before = pair.count("relay take")
                equal(after, scores(a.port, recycled, known=1))
                require(pair.count("relay take") > before, "no loan on recycled pages")
                # The chat template can add a different number of words.
                # Also measure exactly 978 new tokens after 31,000.
                history = prompt(8, 31000)
                first(a.port, history, "seed")
                first(a.port, history + prompt(0, 978), "turn", history=len(history))
            else:
                page(a, "paired")
    print(f"total {monotonic()-start:.1f} s")


if __name__ == "__main__":
    main()
