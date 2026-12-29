# SPDX-License-Identifier: Apache-2.0
"""What a running server takes of this machine, read from /proc and from nvidia-smi. The server is asked nothing and notices nothing."""
from __future__ import annotations

import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

PROC = Path("/proc")
TICK = 1 / os.sysconf("SC_CLK_TCK")


@dataclass(frozen=True)
class Thread:
    name: str
    ran: float  # seconds on a processor
    turns: int  # so often it was put on one


@dataclass(frozen=True)
class Look:
    at: float
    ran: float  # seconds of all threads together, of those too that are gone
    threads: dict[int, Thread]


@dataclass(frozen=True)
class Use:
    """What lay between two looks."""
    seconds: float
    ran: float
    wakes: int
    busiest: list[tuple[str, float]]  # name and share of one processor, largest first

    @property
    def processors(self) -> float:
        return self.ran / self.seconds

    @property
    def spinning(self) -> int:
        """Threads that hardly ever slept."""
        return sum(share > 0.9 for _, share in self.busiest)


def family(pid: int) -> list[int]:
    """The process and all that it started."""
    children: dict[int, list[int]] = {}
    for entry in PROC.iterdir():
        if entry.name.isdigit():
            try:
                stat = (entry / "stat").read_text()
            except (FileNotFoundError, ProcessLookupError):
                continue
            children.setdefault(int(stat[stat.rindex(")") + 2:].split()[1]), []).append(int(entry.name))
    all_, next_ = [], [pid]
    while next_:
        all_ += next_
        next_ = [child for parent in next_ for child in children.get(parent, [])]
    return all_


def look(pid: int) -> Look:
    ran, threads = 0.0, {}
    for one in family(pid):
        stat = (PROC / str(one) / "stat").read_text()
        user, system = stat[stat.rindex(")") + 2:].split()[11:13]
        ran += (int(user) + int(system)) * TICK
        for task in (PROC / str(one) / "task").iterdir():
            try:
                nanoseconds, _, turns = (task / "schedstat").read_text().split()
                threads[int(task.name)] = Thread((task / "comm").read_text().strip(), int(nanoseconds) / 1e9, int(turns))
            except (FileNotFoundError, ProcessLookupError):
                continue
    return Look(time.perf_counter(), ran, threads)


def between(before: Look, after: Look) -> Use:
    seconds = after.at - before.at
    none = Thread("", 0.0, 0)
    pairs = [(thread, before.threads.get(tid, none)) for tid, thread in after.threads.items()]
    busiest = sorted(((new.name, (new.ran - old.ran) / seconds) for new, old in pairs), key=lambda pair: -pair[1])
    return Use(seconds, after.ran - before.ran, sum(new.turns - old.turns for new, old in pairs), busiest)


def memory(pid: int) -> dict[str, int]:
    """Main memory in MiB. Resident: what lies there now. Locked: what the system may never take away; the driver's own share of that is in none of the numbers of /proc."""
    sums = dict.fromkeys(("VmRSS", "RssAnon", "RssFile", "RssShmem", "VmLck", "VmPin"), 0)
    for one in family(pid):
        for line in (PROC / str(one) / "status").read_text().splitlines():
            name, _, value = line.partition(":")
            if name in sums:
                sums[name] += int(value.split()[0])
    return {name: kib // 1024 for name, kib in sums.items()}


def cards(pid: int) -> dict[str, int]:
    """MiB that the server holds on each card, by the card's place on the bus."""
    lines = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_bus_id,pid,used_memory", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=20, check=True).stdout.splitlines()
    ours = set(family(pid))
    return {bus: int(used) for bus, one, used in (line.split(", ") for line in lines) if int(one) in ours}


def listener(port: int) -> int:
    """The process that answers at this port."""
    wanted = set()
    for table in ("tcp", "tcp6"):
        for line in (PROC / "net" / table).read_text().splitlines()[1:]:
            fields = line.split()
            if fields[3] == "0A" and int(fields[1].rsplit(":", 1)[1], 16) == port:
                wanted.add(f"socket:[{fields[9]}]")
    for entry in PROC.iterdir():
        if entry.name.isdigit():
            try:
                if any(os.readlink(fd) in wanted for fd in (entry / "fd").iterdir()):
                    return int(entry.name)
            except (PermissionError, FileNotFoundError, ProcessLookupError):
                continue
    raise LookupError(f"nobody of this user listens at port {port}")
