# SPDX-License-Identifier: Apache-2.0
"""Use the publisher's layer 2 residuals and its original output weights."""
from pathlib import Path
import sys
import torch
from weights import Source

root, records, output = map(Path, sys.argv[1:])
weights = Source(root)
def record(name):
    return torch.load(records / (name + ".pt"), weights_only=True, map_location="cpu")

ids = record("input")["ids"][0]
layer = record("2")
x = (layer["h"].float()*layer["pre"][..., None]).sum(-2).bfloat16().float()[0]
x = (x * torch.rsqrt((x*x).mean(-1, True) + 1e-20) * weights.read("norm.weight")).bfloat16()
scores = torch.cat([x.float() @ w.float().T for w in weights.read("head.weight").split(4096)], -1)
best = scores.topk(2)
with output.open("x") as file:
    for n in (3, 2):
        row = n - 1
        print("prompt", ids[:n].tolist(), "best", best.indices[row].tolist(), best.values[row].tolist())
        print(*ids[:n].tolist(), best.indices[row, 0].item(), file=file)
