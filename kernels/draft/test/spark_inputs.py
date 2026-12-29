# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# PLI Labs engine 4784adc3, draft_tokens.py packers. Changed for CPU tests.
"""Prepare the published continuation, target logits and DSpark operands on CPU."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
from safetensors import safe_open
import torch
from torch import Tensor

source, out, engine = map(Path, sys.argv[1:])
sys.path.insert(0, str(engine / "vllm/models/deepseek_v41"))
from draft_pack import pack_dense8

root = source / "original"
files = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]


def read(name: str) -> Tensor:
    with safe_open(root / files[name], framework="pt", device="cpu") as f:
        return f.get_tensor(name)


def record(key: str, folder: str = "continuation") -> dict[str, Tensor]:
    return torch.load(source / folder / (key+".pt"), weights_only=True, map_location="cpu")


STEPS, RANK, BLOCK = 5, 256, 256
EMPTY = -(1 << 31)
UP = 1.0 + 1e-6  # lengths are rounded up


def pack_rows(weight: Tensor) -> tuple[Tensor, Tensor]:
    """[n, 256] BF16 rows to [n, 8, 4] 4-bit words (value + 8) and [n, 4] bounds.

    The scale of a row is the one of 24 that leaves the smallest error.
    """
    n = len(weight)
    codes = torch.empty(n, RANK // 8, dtype=torch.int32, device=weight.device)
    bounds = torch.zeros(n, 4, dtype=torch.float32, device=weight.device)
    shift = torch.arange(0, 32, 4, device=weight.device)
    # byte lanes of the kernel: dims 0..3 in the low nibbles of a word, 4..7 in the high ones
    lane = torch.tensor((0, 4, 1, 5, 2, 6, 3, 7), device=weight.device)
    for at in range(0, n, 4096):
        w = weight[at : at + 4096].double()
        top = w.abs().amax(1, keepdim=True).clamp(min=1e-30)
        best = torch.full((len(w), 1), torch.inf, dtype=torch.float64, device=w.device)
        scale = top / 7
        for step in range(24):
            s = top / 7 * (1.12 - 0.03 * step)
            error = (w - (w / s).round().clamp(-8, 7) * s).square().sum(1, keepdim=True)
            scale = torch.where(error < best, s, scale)
            best = torch.minimum(error, best)
        scale = scale.float().double()  # the value the kernel multiplies with
        q = (w / scale).round().clamp(-8, 7)
        near = q * scale
        bounds[at : at + len(w), 0] = scale[:, 0].float()
        bounds[at : at + len(w), 1] = ((w - near).norm(dim=1) * UP).float()
        bounds[at : at + len(w), 2] = (torch.maximum(w.norm(dim=1), near.norm(dim=1)) * UP).float()
        nibbles = (q.long() + 8).view(len(w), -1, 8)[..., lane]
        word = (nibbles << shift).sum(-1)
        codes[at : at + len(w)] = torch.where(word >= 1 << 31, word - (1 << 32), word).int()
    return codes.view(n, RANK // 32, 4), bounds


def pack_embedding(embed: Tensor) -> tuple[Tensor, Tensor]:
    """[V, 256] FP16 rows to [V, 4] (se, 1 / se, |e|, sum of e8) and [V] |e - se e8|."""
    table = torch.empty(len(embed), 4, dtype=torch.float32, device=embed.device)
    error = torch.empty(len(embed), dtype=torch.float32, device=embed.device)
    for at in range(0, len(embed), 8192):
        e = embed[at : at + 8192].float()
        se = e.abs().amax(1).clamp(min=1e-20) / 127
        inverse = 1 / se
        e8 = (e * inverse[:, None]).round()
        if bool((e8.abs() > 127).any()):
            raise ValueError("V4.1 draft picks: an embedding row does not fit eight bits")
        table[at : at + len(e)] = torch.stack((se, inverse, e.double().norm(dim=1).mul(UP).float(), e8.sum(1)), 1)
        error[at : at + len(e)] = ((e.double() - e8.double() * se[:, None].double()).norm(dim=1) * UP).float()
    return table, error


verified = record("verified")
head = record("head")
proposal = record("draft", "reference")
context = record("context")
words = proposal["words"][0]
assert torch.equal(verified["proposal"][0], words)
embed = read("mtp.2.markov_head.embed.weight").half()
markov = read("mtp.2.markov_head.head.weight")
code,bounds = pack_rows(markov)
token,error = pack_embedding(embed)
base = proposal["scores"][0].float() - embed[words[:-1]].float() @ markov.float().T
print("target",verified["target"].tolist(),"proposal",words.tolist(), "committed",verified["committed"].tolist())
data = dict(words=words, target=verified["target"][0], kept=verified["committed"].shape[1]-3,
            logits=head["logits"][0,3:].half(), base=base.half(), markov=markov.view(torch.int16), embed=embed,
            token=token, error=error, code=code, bounds=bounds,
            taps=context["taps"][0].half(), source=context["source"][0].half())
np.savez(out / "spark.npz",**{k:v.contiguous().numpy() if isinstance(v,Tensor) else v for k,v in data.items()})

for layer in range(3):
    p = f"mtp.{layer}."
    row = record(str(40+layer))
    x = (row["before"][0].float()*row["incoming"][0].reshape(5,4,1)).sum(1)
    x = x*torch.rsqrt(x.square().mean(1,True)+1e-20)*read(p+"attn_norm.weight").float()
    matrices = dict(x=x.half(), qnorm=read(p+"attn.q_norm.weight").float(),
                    knorm=read(p+"attn.kv_norm.weight").float(), sink=read(p+"attn.attn_sink")[:16].float(),
                    router=read(p+"ffn.gate.weight").float(), bias=read(p+"ffn.gate.bias").float())
    for key,name,first,n,k in [
        ("qa","attn.wq_a",0,1280,5120),("kv","attn.wkv",0,512,5120),
        ("qb","attn.wq_b",0,8192,1280),("oa0","attn.wo_a",0,1024,4096),
        ("oa1","attn.wo_a",1024,1024,4096),("ob","attn.wo_b",0,5120,2048),
        ("gate","ffn.shared_experts.w1",0,576,5120),("up","ffn.shared_experts.w3",0,576,5120)]:
        w = read(p+name+".weight")[first:first+n,:k].contiguous()
        s = read(p+name+".scale")[first//32:(first+n)//32,:k//32].contiguous()
        matrices[key], matrices[key+"_scale"] = pack_dense8(w,s)
        if key == "kv":
            matrices["rawkv"] = (w.float().unflatten(1,(-1,32))*s.float().repeat_interleave(32,0).unsqueeze(-1)).flatten(1).half()
    np.savez(out / f"layer{layer}.npz",**{k:v.contiguous().numpy() for k,v in matrices.items()})
    print("draft",layer,x.shape,flush=True)


def values(name: str) -> Tensor:
    w = read(name+".weight").float()
    s = read(name+".scale").float()
    return (w.unflatten(1,(-1,32))*s.repeat_interleave(32,0).unsqueeze(-1)).flatten(1)


# tail6.merge in ordinary matrix order, retaining all three full keys.
main = values("mtp.0.main_proj")
scale = read("mtp.0.main_norm.weight").float()
left = torch.stack([values(f"mtp.{i}.attn.wkv")*scale for i in range(3)])
merged = (left @ main).half()
np.save(out / "merged.npy",merged.numpy())
print("context",merged.shape)
