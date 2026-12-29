# SPDX-License-Identifier: Apache-2.0
"""Translate an explicit reservation to CUDA order. Only stdout goes to CUDA."""
import csv
import re
import subprocess
import sys


def smi(*args: str) -> list[str]:
    return subprocess.check_output(["nvidia-smi", *args], text=True).splitlines()


target, reservation = sys.argv[1:]
pair = target == "compute_70"
group = reservation.split(",")
if len(set(group)) != len(group) or len(group) not in ((2,) if pair else (8, 12)):
    raise SystemExit("reserve the pair, Y,P or X,Y,P in rank order")
model = "RTX 3090" if pair else "V100"
local = "NV4" if pair else "NV2"
devices = smi("--query-gpu=index,name,memory.free,utilization.gpu,uuid", "--format=csv,noheader,nounits")
info = {i: (name, int(free), int(busy), uuid)
        for i, name, free, busy, uuid in csv.reader(devices, skipinitialspace=True)}
topo = [re.sub(r"\x1b\[[0-9;]*m", "", line).split() for line in smi("topo", "-m")]
labels = topo[0]
for r, i in enumerate(group):
    name, free, busy, _ = info[i]
    if model not in name or free < 5300 or busy > 8:
        raise SystemExit(f"card {i} needs {model}, 5300 MiB free, idle. Found {name}, {free} MiB free, {busy}% busy")
    row, = [line[1:] for line in topo[1:] if line and line[0] == "GPU" + i]
    for s, j in enumerate(group):
        if r == s:
            continue
        path = row[labels.index("GPU" + j)]
        if r // 4 == s // 4:
            if path != local:
                raise SystemExit(f"card {i} to {j} is {path}, need {local}")
        elif len(group) == 12 and r < 8 and s == (r ^ 4):
            if path not in ("PIX", "PXB"):
                raise SystemExit(f"card {i} to {j} is {path}, need the same PCIe switch")
print(",".join(info[i][3] for i in group))
