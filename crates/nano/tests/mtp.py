# SPDX-License-Identifier: Apache-2.0
"""Check the first complete drafter block in isolation on real post-norm target states."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from compare import rows
from proof import F, H, Rank, activate, attend, ln, rms, routed, sig
from reference import Model


class Packed(Rank):
    def __init__(self, path: Path, rank: int):
        self.file = path / f"rank{rank}.hpk"
        with self.file.open("rb") as stream:
            prefix = stream.read(24)
            assert prefix[:8] == b"HONEYPK\0"
            n = int.from_bytes(prefix[12:16],"little")
            header = json.loads(stream.read(n))
        assert header["rank"] == rank and header["cards"] == 4
        base = (n+24+2**21-1)//2**21*2**21
        self.planes = {t["name"]:dict(start=base+t["offset"],bytes=t["bytes"]) for t in header["tensors"]}


def packed(cards: list[Packed], words: list[int], previous: np.ndarray) -> tuple[np.ndarray,...]:
    w = cards[0]
    p = "mtp_layers.0."
    att = p+"attention."
    index = att+"indexer."
    embeddings = [card.get("tok_embeddings.weight").reshape(65536,3072) for card in cards]
    tokens = np.stack([embeddings[i//65536][i%65536] for i in words])
    pair = np.hstack([rms(tokens,w.get("mtp_norm_e.weight")),rms(previous.astype(H),w.get("mtp_norm_h.weight"))])
    start = w.linear("mtp_linear",pair)
    shortcut = rms(start,w.get(p+"shortcut_moe_pre_norm.weight"))
    x = rms(start,w.get(p+"attention_norm.weight"))
    def norm(name, value):
        return ln(value,w.get(index+name+".weight"),w.get(index+name+".bias"))
    iq = w.linear(index+"wq_b",norm("q_input_norm",x)).reshape(-1,4,128)
    raw = np.hstack([w.linear(index+k,x) for k in ("wk","weights_proj")])
    cache = np.hstack([w.linear(att+"wk",x),w.linear(att+"wv",x),norm("k_norm",raw[:,:128])])
    updates = []
    for rank in cards:
        q = rank.linear(att+"wq",x).reshape(-1,4,256)
        heads = attend(q,iq,raw,cache,np.arange(len(words)))
        updates.append(rank.linear(att+"wo",heads.reshape(len(words),-1)))
    mixed = (start+np.sum(updates,axis=0,dtype=F).astype(H)).astype(H)
    x = rms(mixed,w.get(p+"ffn_norm.weight"))
    latent = w.linear(p+"routed_expert_down_proj",shortcut)
    scores = sig(shortcut.astype(F) @ w.get(p+"gate.weight").reshape(512,3072).astype(F).T)
    ids = np.argsort(-(scores+w.get(p+"router_biases",F)),axis=1,kind="stable")[:,:10]
    gains = np.take_along_axis(scores,ids,1)
    gains *= F(3.16)/gains.sum(1,keepdims=True)
    shared, partial = [], []
    for rank in cards:
        def load(e):
            return tuple(rank.get(f"{p}experts.{e}.w{i}.{key}",np.uint8).reshape(width,-1)
                         for i,width in ((1,1024),(2,768)) for key in ("weight","weight_scale"))
        partial.append(routed(latent,ids,gains,load))
        middle = activate(rank.linear(p+"shared_experts.w1",x))
        shared.append(rank.linear(p+"shared_experts.w2",middle))
    total = np.sum(partial,axis=0,dtype=F).astype(H)
    routed_update = w.linear(p+"routed_expert_up_proj",rms(total,w.get(p+"routed_expert_norm.weight")))
    update = np.sum(shared,axis=0,dtype=F).astype(H).astype(F)+routed_update
    return start,mixed,rms((mixed+update).astype(H),w.get("mtp_norm.weight"))


@torch.inference_mode()
def main() -> None:
    cli = argparse.ArgumentParser()
    cli.add_argument("model",type=Path)
    cli.add_argument("packs",type=Path)
    cli.add_argument("target",type=Path)
    cli.add_argument("--spoil",action="store_true")
    args = cli.parse_args()
    target = np.load(args.target)
    words, hidden = target["words"].tolist(), target["hidden"]
    assert len(words) == 5 and hidden.shape == (5,3072)
    ref = Model(args.model,None)
    expected = ref.draft(words,torch.from_numpy(hidden))
    images = [Packed(args.packs,i) for i in range(4)]
    actual = packed(images,words[::-1] if args.spoil else words,hidden)
    for name,got,want in zip(("join","attention residual","final"),actual,expected,strict=True):
        rows("MTP "+name,got,want.numpy())


if __name__=="__main__":
    main()
