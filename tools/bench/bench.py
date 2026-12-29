#!/usr/bin/env -S python3 -B
# SPDX-License-Identifier: Apache-2.0
"""Measure one local server or several on disjoint cards."""
import argparse
import hashlib
import http.client
import json
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from xml.etree.ElementTree import ParseError

from cards import sample
from compare import check, table
from prompts import ASK
from stream import Server
from workloads import Bench, plan


def utc() -> str:
    return time.strftime("%FT%TZ", time.gmtime())


def numbers(text: str) -> list[int]:
    sizes = list(map(int, text.split(","))) if text else []
    if len(set(sizes)) != len(sizes) or any(n <= 0 for n in sizes):
        raise ValueError("expected distinct positive sizes")
    return sizes


def arguments() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("url", help="comma-separated local HTTP URLs")
    p.add_argument("--model", default="")
    p.add_argument("--out", type=Path, default=Path(f"bench-{time.time_ns()}.json"))
    p.add_argument("--server-log", type=Path, action="append", help="one startup log per URL")
    p.add_argument("--kinds", type=lambda s: s.split(","), default=",".join(ASK))
    p.add_argument("--effort", default="low")
    for key, default in [("contexts", "1000,30000"), ("reads", None), ("turns", "900"),
                         ("quotes", "1000,30000"), ("chats", None), ("feel", "1,4,8"),
                         ("sizes", "100,1000,10000")]:
        p.add_argument("--" + key, type=numbers, default=default)
    for key, default in [("answer", 500), ("turn-context", 30000), ("chat-context", 4000),
                         ("long", 10000), ("passes", 2)]:
        p.add_argument("--" + key, type=int, default=default)
    a = p.parse_args()
    if a.passes < 2 or a.answer < 2 or min(a.chat_context, a.turn_context, a.long) <= 0:
        p.error("need two or more laps and answer tokens, and positive contexts")
    if set(a.kinds) - ASK.keys() or len(set(a.kinds)) != len(a.kinds):
        p.error("unknown or repeated kind")
    return a


def room(servers: list[Server], logs: list[Path] | None) -> list[int]:
    if logs:
        if len(logs) != len(servers):
            raise ValueError("need one startup log per URL")
        capacities = []
        for path in logs:
            log = path.read_text()
            hits = re.findall(r"\bcapacity_tokens=(\d+)\b", log)
            hits += re.findall(r"\broom for (\d+) words of all chats\b", log)
            if len(hits) != 1:
                raise ValueError(f"need one resident capacity in {path}")
            capacities.append(int(hits[0]))
    else:
        if any("capacity_tokens" not in s.info for s in servers):
            raise ValueError("no capacity_tokens in /v1/models, supply --server-log for each URL")
        capacities = [s.info["capacity_tokens"] for s in servers]
    if any(type(x) is not int or x <= 0 for x in capacities):
        raise ValueError("invalid resident capacity_tokens")
    return capacities


def run(a: argparse.Namespace, data: dict) -> None:
    urls = a.url.split(",")
    servers = [Server(url, a.model) for url in urls]
    if len({(s.model, s.longest) for s in servers}) != 1:
        raise ValueError("model or context mismatch")
    ports = [s.port for s in servers]
    owners: dict[int, int] = {}
    cards = sample(ports, owners)
    if len(owners) != len(servers):
        raise ValueError("each URL needs a different server")
    capacities = room(servers, a.server_log)
    one = len(cards) == 1
    if a.reads is None:
        a.reads = [1000, 8000, 30000, 50000 if one else 120000]
    if a.chats is None:
        a.chats = [1, 2, 4] if one else [1, 2, 4, 8, 16]
    names = plan(a)
    if not names:
        raise ValueError("empty plan")
    bench = Bench(servers, a)
    data.update(model=servers[0].model, servers=urls, max_model_len=servers[0].longest,
                capacity_source=list(map(str, a.server_log)) if a.server_log else "/v1/models",
                capacity_tokens=capacities, room=sum(capacities), plan=names,
                effective_targets=bench.text.targets,
                corpus=hashlib.sha256(bench.text.all.encode()).hexdigest(),
                hardware=[[[c["name"], c["limit_w"], c["memory_mhz"]]
                           for c in cards if c["port"] == p] for p in ports],
                samples=[dict(at=utc(), cards=cards)],
                options={k: v for k, v in vars(a).items()
                         if k not in ("url", "out", "model", "server_log")})
    stop = Event()

    def monitor() -> None:
        while True:
            final = stop.wait(.5)
            now = sample(ports, owners)
            data["samples"].append(dict(at=utc(), cards=now))
            def fixed(rows: list[dict]) -> list[tuple]:
                return [(c["device"], c["pid"], c["limit_w"], c["memory_mhz"]) for c in rows]
            if fixed(now) != fixed(cards):
                raise ValueError("card, process, power limit or memory clock changed")
            if final:
                return

    with ThreadPoolExecutor(1) as pool:
        watcher = pool.submit(monitor)
        try:
            data["warm"] = [r.record() for r in bench.warm()]
            values: dict[str, list[float]] = {}
            for lap in range(1, a.passes + 1):
                for name in names if lap % 2 else reversed(names):
                    if watcher.done():
                        watcher.result()
                    data["current"] = f"{name}, lap {lap}"
                    start = utc()
                    value, answers = bench.measure(name)
                    data["laps"].append(dict(name=name, value=value, start=start, end=utc(),
                                             answers=[r.record() for r in answers],
                                             **{"pass": lap}))
                    values.setdefault(name, []).append(value)
                    check(name, values[name])
        finally:
            stop.set()
            watcher.result()
    del data["current"]
    data["status"] = "complete"


def main() -> int:
    a = arguments()
    data = dict(begun=utc(), status="inconclusive", laps=[])
    with a.out.open("x") as file:
        try:
            run(a, data)
            table(data)
        except (ValueError, OSError, KeyError, TypeError, IndexError, ParseError,
                subprocess.SubprocessError, http.client.HTTPException, ArithmeticError) as error:
            data.update(status="inconclusive", reason=str(error))
            print(f"INCONCLUSIVE: {data.get('current', '')} {error}", file=sys.stderr)
            return 1
        finally:
            data["ended"] = utc()
            json.dump(data, file, indent=1, allow_nan=False)
    print(a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
