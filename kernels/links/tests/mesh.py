# SPDX-License-Identifier: Apache-2.0
"""Resolve an authorized group by physical index after checking every directed edge."""
import csv
import subprocess
import sys


def smi(*args: str) -> list[str]:
    return subprocess.check_output(["nvidia-smi", *args], text=True).splitlines()


group = sys.argv[1].split(",")
if len(set(group)) != len(group) or len(group) not in (2, 4):
    raise SystemExit("need two or four distinct cards")
devices = smi("--query-gpu=index,name,memory.free,uuid", "--format=csv,noheader,nounits")
info = {i: (name, free, uuid) for i, name, free, uuid in csv.reader(devices, skipinitialspace=True)}
topo = [line.split() for line in smi("topo", "-m")]
labels = [s.removeprefix("\x1b[4m") for s in topo[0]]
for i in group:
    name, free, _ = info[i]
    if sys.argv[2] not in name or int(free) < 4096:
        raise SystemExit(f"card {i} wrong model or under 4096 MiB free")
    row, = [r[1:] for r in topo if r and r[0] == "GPU" + i]
    for j in group:
        if i != j and row[labels.index("GPU" + j)] != sys.argv[3]:
            raise SystemExit(f"card {i} to card {j} needs {sys.argv[3]}")
print(",".join(info[i][2] for i in group))
