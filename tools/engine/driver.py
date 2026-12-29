# SPDX-License-Identifier: Apache-2.0
"""What a server's threads do at the driver and at their sockets, seen with bpftrace: nothing in the server changes, and every engine that goes through libcuda looks alike.

Four kinds of moments, in nanoseconds of CLOCK_MONOTONIC:
  seen    a thread knows that its card is through (a wait of the driver returns, or the function named by --seen is entered: for an engine that looks into memory itself)
  put     the first thing a thread puts in line after that, and `go` the first launch
  heard   bytes of a question came in at a socket
  told    bytes of an answer went out"""
from __future__ import annotations

import os
import re
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

LAUNCH = ("cuGraphLaunch*", "cuLaunchKernel*", "cuLaunchCooperativeKernel*")
OTHER = ("cuMemcpyAsync*", "cuMemcpyHtoDAsync*", "cuMemcpyDtoDAsync*", "cuMemcpyDtoHAsync*", "cuMemcpyPeerAsync*", "cuMemcpyBatchAsync*", "cuMemcpyWithAttributesAsync*",
         "cuMemsetD8Async*", "cuMemsetD16Async*", "cuMemsetD32Async*", "cuStreamWriteValue*", "cuStreamWaitValue*", "cuStreamBatchMemOp*", "cuEventRecord*", "cuStreamWaitEvent*")
WAITS = ("cuStreamSynchronize*", "cuEventSynchronize*", "cuCtxSynchronize*")

# A thread that has put something in line since the newest moment `seen` or `heard` says nothing more until the next one.
PROGRAM = """
BEGIN {{ @news = (uint64)1; printf("begun %llu\\n", nsecs); }}
{launch} /pid == {pid}/ {{
  @calls[comm, func] = count(); @from[tid] = nsecs; @last[tid] = nsecs; @name[tid] = func;
  if (@put[tid] != @news) {{ @put[tid] = @news; printf("put %d %llu %s\\n", tid, nsecs, func); }}
  if (@went[tid] != @news) {{ @went[tid] = @news; printf("go %d %llu %s\\n", tid, nsecs, func); }}
}}
{other} /pid == {pid}/ {{
  @calls[comm, func] = count(); @from[tid] = nsecs; @last[tid] = nsecs; @name[tid] = func;
  if (@put[tid] != @news) {{ @put[tid] = @news; printf("put %d %llu %s\\n", tid, nsecs, func); }}
}}
{both} /pid == {pid} && @from[tid] != 0/ {{ @inside[comm, @name[tid]] = sum(nsecs - @from[tid]); @from[tid] = 0; }}
{seen} /pid == {pid}/ {{ @news = nsecs; printf("seen %d %llu %llu\\n", tid, nsecs, @last[tid]); }}
tracepoint:syscalls:sys_exit_read, tracepoint:syscalls:sys_exit_recvfrom, tracepoint:syscalls:sys_exit_recvmsg
  /pid == {pid} && args.ret > 8/ {{ @news = nsecs; printf("heard %d %llu %d\\n", tid, nsecs, args.ret); }}
tracepoint:syscalls:sys_exit_write, tracepoint:syscalls:sys_exit_writev, tracepoint:syscalls:sys_exit_sendto, tracepoint:syscalls:sys_exit_sendmsg
  /pid == {pid} && args.ret > 8/ {{ printf("told %d %llu %d\\n", tid, nsecs, args.ret); }}
END {{ clear(@news); clear(@put); clear(@went); clear(@from); clear(@last); clear(@name); }}
"""


@dataclass(frozen=True)
class Moment:
    what: str
    thread: int
    at: int
    more: str


@dataclass
class Watched:
    moments: list[Moment] = field(default_factory=list)
    calls: dict[tuple[str, str], int] = field(default_factory=dict)  # thread's name and call
    inside: dict[tuple[str, str], int] = field(default_factory=dict)  # nanoseconds in them


def symbol(program: Path, pattern: str) -> str:
    """The one function of the program whose mangled name matches."""
    names = subprocess.run(["nm", str(program)], capture_output=True, text=True, check=True).stdout.splitlines()
    found = [line.split()[-1] for line in names if re.search(pattern, line)]
    if len(found) != 1:
        raise LookupError(f"{len(found)} functions of {program} match {pattern}")
    return found[0]


class Watcher:
    """`with Watcher(pid, seen) as watched:` and afterwards `watched` holds what was seen meanwhile."""

    def __init__(self, pid: int, seen: str = "") -> None:
        maps = Path(f"/proc/{pid}/maps").read_text()
        library = next(line.split()[-1] for line in maps.splitlines() if "libcuda.so" in line)
        at = lambda calls, kind: ",\n".join(f"{kind}:{library}:{call}" for call in calls)
        if seen:
            program = Path(f"/proc/{pid}/exe").resolve()
            end = f"uprobe:{program}:{symbol(program, seen)}"
        else:
            end = at(WAITS, "uretprobe")
        self.text = PROGRAM.format(pid=pid, launch=at(LAUNCH, "uprobe"), other=at(OTHER, "uprobe"), both=at(LAUNCH + OTHER, "uretprobe"), seen=end)
        self.watched = Watched()

    def __enter__(self) -> Watched:
        root = [] if os.geteuid() == 0 else ["sudo", "-n"]
        self.process = subprocess.Popen([*root, "env", "BPFTRACE_MAX_PROBES=4096", "bpftrace", "-B", "none", "-e", self.text], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        while not (line := self.process.stdout.readline()).startswith("begun"):
            if not line:
                raise RuntimeError(self.process.stderr.read()[-2000:])
        self.lines: list[str] = []
        self.reader = threading.Thread(target=lambda: self.lines.extend(self.process.stdout), daemon=True)
        self.reader.start()
        time.sleep(.5)
        return self.watched

    def __exit__(self, *_: object) -> None:
        # bpftrace writes its sums when it is interrupted; under sudo the signal goes through sudo
        subprocess.run([*([] if os.geteuid() == 0 else ["sudo", "-n"]), "kill", "-INT", str(self.child())], check=True)
        self.process.wait(60)
        self.reader.join(60)
        self.process.stdout.close()
        self.process.stderr.close()
        for line in self.lines:
            word = line.split()
            if len(word) >= 3 and word[0] in ("seen", "put", "go", "heard", "told"):
                self.watched.moments.append(Moment(word[0], int(word[1]), int(word[2]), " ".join(word[3:])))
            elif match := re.match(r"@calls\[(.+), (\w+)\]: (\d+)", line):
                self.watched.calls[match[1], match[2]] = int(match[3])
            elif match := re.match(r"@inside\[(.+), (\w+)\]: (\d+)", line):
                self.watched.inside[match[1], match[2]] = int(match[3])

    def child(self) -> int:
        """bpftrace itself, below sudo and env."""
        pid = self.process.pid
        while True:
            below = Path(f"/proc/{pid}/task/{pid}/children").read_text().split()
            if not below:
                return pid
            pid = int(below[0])
