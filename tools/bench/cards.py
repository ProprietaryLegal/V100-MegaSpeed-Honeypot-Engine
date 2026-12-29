# SPDX-License-Identifier: Apache-2.0
"""Identify local server processes by the sockets they own."""
import subprocess
from pathlib import Path

WANTED = "pci.bus_id,index,name,power.limit,clocks.sm,clocks.mem"


def owns(pid: int, port: int) -> bool:
    sockets = set()
    for line in Path("/proc/net/tcp").read_text().splitlines()[1:]:
        fields = line.split()
        address, number = fields[1].split(":")
        if (int(number, 16) == port and fields[3] == "0A"
                and address in ("0100007F", "00000000")):
            sockets.add(f"socket:[{fields[9]}]")
    try:
        open_files = list(Path(f"/proc/{pid}/fd").iterdir())
    except (PermissionError, FileNotFoundError):
        # Somebody else's process on another card, or one that is just ending. If it were the server, no
        # process would be found for the port, and sample() says so.
        return False
    for fd in open_files:
        try:
            target = fd.readlink()
        except FileNotFoundError:
            # A connection closed while the directory was being read.
            continue
        if str(target) in sockets:
            return True
    return False


def computing() -> dict[str, set[int]]:
    """The processes on each card that has any, by its place on the bus. This and the query below take a fifth of a
    second each, MEASURED with twelve busy cards; the full report (nvidia-smi -q -x) took up to eleven."""
    lines = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_bus_id,pid", "--format=csv,noheader"],
                                    text=True, timeout=10).splitlines()
    apps: dict[str, set[int]] = {}
    for line in lines:
        bus, pid = line.split(", ")
        apps.setdefault(bus, set()).add(int(pid))
    return apps


def sample(ports: list[int], owners: dict[int, int]) -> list[dict]:
    apps = computing()
    if not owners:
        for port in ports:
            matches = {pid for group in apps.values() for pid in group if owns(pid, port)}
            if len(matches) != 1:
                raise ValueError(f"cannot identify one GPU process listening on {port}")
            owners[matches.pop()] = port
    ours = [bus for bus, pids in apps.items() if owners.keys() & pids]
    if not ours:
        raise ValueError("missing server on cards")
    lines = subprocess.check_output(["nvidia-smi", "--query-gpu=" + WANTED, "--format=csv,noheader,nounits", "-i", ",".join(ours)],
                                    text=True, timeout=10).splitlines()
    rows = []
    for line in lines:
        bus, index, name, *numbers = line.split(", ")
        pids = apps[bus]
        if len(pids) != 1 or not pids <= owners.keys():
            raise ValueError(f"shared card, processes {sorted(pids)}")
        pid, = pids
        limit, sm, memory = map(float, numbers)   # a card that does not tell one of them says "[N/A]": no number, no bench
        rows.append(dict(device=int(index), pid=pid, name=name, port=owners[pid], limit_w=limit, sm_mhz=sm, memory_mhz=memory))
    if {r["port"] for r in rows} != set(ports):
        raise ValueError("missing server on cards")
    return rows
