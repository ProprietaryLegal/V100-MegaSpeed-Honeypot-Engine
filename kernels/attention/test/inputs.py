# SPDX-License-Identifier: Apache-2.0
"""Read the public DeepSeek continuation and the original checkpoint on CPU."""
import json
import math
from pathlib import Path
import sys

import numpy as np
from safetensors import safe_open
import torch

source, out = map(Path, sys.argv[1:])
root = source / "original"
files = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]


def read(name: str) -> torch.Tensor:
    name = "layers.2." + name
    with safe_open(root / files[name], framework="pt", device="cpu") as shard:
        return shard.get_tensor(name)


def matrix(name: str, rows: int) -> torch.Tensor:
    x = read("attn." + name + ".weight")[:rows].float()
    scale = read("attn." + name + ".scale")[:rows // 32].float()
    return (x.unflatten(1, (-1, 32)) * scale.repeat_interleave(32, 0).unsqueeze(-1)).flatten(1).half()


def norm(x: torch.Tensor, weight: str) -> torch.Tensor:
    return (x * torch.rsqrt(x.square().mean(-1, True) + 1e-20) * read(weight).float()).half()


record = torch.load(source / "continuation/2.pt", weights_only=True, map_location="cpu")
stream = record["before"][0, -6:].float()
pre = record["incoming"].reshape(-1, 4)[-6:].float()
hidden = norm((stream * pre[:, :, None]).sum(1), "attn_norm.weight")
qa, kv = matrix("wq_a", 1280), matrix("wkv", 512)
low = norm(hidden.float() @ qa.float().T, "attn.q_norm.weight")
qb = matrix("wq_b", 8192)
query = (low.float() @ qb.float().T).half()
oa = matrix("wo_a", 2048).T
ob = matrix("wo_b", 5120)[:, :2048]
positions = torch.arange(3, 9)
i = torch.arange(32).float()
lo = math.floor(32 * math.log(65536 / (64 * math.pi)) / math.log(160000))
hi = math.ceil(32 * math.log(65536 / (2 * math.pi)) / math.log(160000))
freq = 160000 ** (-i / 32) * (1 - 15 / 16 * ((i - lo) / (hi - lo)).clamp(0, 1))
theta = torch.outer(torch.cat((positions, positions[:1] - 1)).float(), freq)
angles = torch.cat((theta.cos(), theta.sin()), 1)
both = torch.cat([read(f"attn.compressor.{what}.weight") for what in ("wkv", "wgate")])
pair = both.view(64, 8, 2, 2, 10, 8, 4, 8).permute(0, 3, 5, 2, 4, 6, 1, 7).contiguous()
wk = read("attn.indexer.wk.weight").half().float().view(8, 4, 4, 2, 16, 16).permute(0, 1, 4, 3, 5, 2)
index_query = matrix("indexer.wq_b", 4096).view(4, 1024, 1280)
index_project = read("attn.indexer.weights_proj.weight").half().view(4, 8, 5120)
data = dict(index_query=index_query, index_project=index_project, hidden=hidden, low=low, matrix=index_query[0],
            project=index_project[0], angles=angles[:6],
            turns=angles, positions=positions, query=query, qa=qa, kv=kv, qb=qb, oa=oa, ob=ob,
            raw=(hidden.float() @ kv.float().T).half(), sink=read("attn.attn_sink")[:16].float(),
            qnorm=read("attn.q_norm.weight").float(), norm=read("attn.kv_norm.weight").float(),
            pair=pair.view(torch.int16), single=both[:512].half(), wk=wk,
            knorm=read("attn.indexer.k_norm.weight").float(), cnorm=read("attn.compressor.norm.weight").float())
np.savez(out / "input.npz", **{key: value.contiguous().numpy() for key, value in data.items()})
print("layer 2", hidden.shape, positions.tolist())
