# SPDX-License-Identifier: Apache-2.0
"""Prepare the shared head from the published weights and the two final residuals."""
import json
from pathlib import Path
import sys

import numpy as np
from safetensors import safe_open
import torch

source, out = map(Path, sys.argv[1:])
root = source / "original"
files = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]


def read(key: str) -> torch.Tensor:
    with safe_open(root / files[key], framework="pt", device="cpu") as f:
        return f.get_tensor(key)


def collapse(folder: str, name: str) -> torch.Tensor:
    data = torch.load(source / folder / (name+".pt"), weights_only=True, map_location="cpu")
    x = data["h"][0].float() * data["pre"][0].reshape(-1,4,1)
    return x.sum(1).bfloat16().float()


target, draft = collapse("continuation","39")[3:], collapse("reference","42")
assert target.shape == (6,5120) and draft.shape == (5,5120)
np.savez(out / "residuals.npz",target=target.numpy(),draft=draft.numpy(),
         norm=read("norm.weight").float().numpy(),final=read("mtp.2.norm.weight").float().numpy(),
         projection=read("mtp.2.confidence_head.proj.weight").float().flatten().numpy())
head = read("head.weight")
assert head.shape == (129280,5120)
matrix = np.lib.format.open_memmap(out / "vocabulary.npy", mode="w+", dtype=np.float16, shape=(5120,129280))
for at in range(0,129280,4096):
    chunk = head[at:at+4096].half()
    if not torch.isfinite(chunk).all():
        raise ValueError(f"nonfinite vocabulary weights at {at}")
    matrix[:,at:at+len(chunk)] = chunk.T.numpy()
matrix.flush()
print("head",head.shape,head.dtype,"target",target.shape,"draft",draft.shape)
