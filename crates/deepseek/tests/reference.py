# SPDX-License-Identifier: Apache-2.0
"""Run the publisher's Block, Engram and DSparkBlock with streamed real weights.
Arguments: original 1214 directory, path to CPU kernel shim, output directory.
"""
import json
import os
from pathlib import Path
import sys
import time

os.environ["KL_KERNELS"] = "torch"
import torch
from torch import nn
from safetensors import safe_open
from tokenizers import Tokenizer

original, shim, out = map(Path, sys.argv[1:4])
sys.path[:0] = [str(shim), str(original / "inference")]
import model as ref
from engram import EngramLayout, NgramHashState
import kernel

out.mkdir(exist_ok=True)
index = json.loads((original / "model.safetensors.index.json").read_text())["weight_map"]
files = {f: safe_open(original / f, framework="pt", device="cpu") for f in set(index.values())}
assert len(files) == 48
args = ref.ModelArgs(**json.loads((original / "inference/config.json").read_text()),
                     temperature=0, max_seq_len=256, max_batch_size=1)
layout = EngramLayout.from_args(args)
torch.set_default_dtype(torch.bfloat16)


class Vocabulary:
    backend_tokenizer = Tokenizer.from_file(str(original / "tokenizer.json"))

    def __len__(self):
        return self.backend_tokenizer.get_vocab_size()


def get(key):
    return files[index[key]].get_tensor(key)


def load(module, prefix):
    for key, old in list(module.named_parameters()):
        name = prefix + key
        value = get(name)
        if old.dtype == torch.float4_e2m1fn_x2:
            value = value.view(old.dtype)
        if key.endswith("wo_a.weight"):
            value = kernel.deq_fp8_w(value, get(name.removesuffix("weight") + "scale"))
        assert value.shape == old.shape, (name, value.shape, old.shape)
        parent, _, attr = key.rpartition(".")
        setattr(module.get_submodule(parent), attr, nn.Parameter(value.to(old.dtype), requires_grad=False))
    for m in module.modules():
        if isinstance(m, ref.Linear) and getattr(m, "scale", None) is not None:
            m.weight.scale = m.scale
    return module


class Active(nn.Module):
    def __init__(self, experts, prefix):
        super().__init__()
        self.layout = list(experts)
        self.prefix = prefix

    def __getitem__(self, i):
        return load(self.layout[i], self.prefix + str(i) + ".")


def block(i):
    prefix = f"layers.{i}." if i < 40 else f"mtp.{i-40}."
    ref.precompute_freqs_cis.cache_clear()
    with torch.device("meta"):
        layer = ref.Block(i, args, layout) if i < 40 else ref.DSparkBlock(i, args)
    layer.ffn.experts = Active(layer.ffn.experts, prefix + "ffn.experts.")
    for key, buf in list(layer.named_buffers()):
        parent, _, name = key.rpartition(".")
        setattr(layer.get_submodule(parent), name, torch.zeros_like(buf, device="cpu"))
    a = layer.attn
    ref.precompute_freqs_cis.cache_clear()
    a.freqs_cis = ref.precompute_freqs_cis(64, args.max_seq_len, 65536 if a.compress_ratio else 0,
                                           160000 if a.compress_ratio else 10000, 16, 32, 1)
    return load(layer, prefix)


def save(name, **data):
    torch.save({key: value.clone() for key, value in data.items()}, out / (name + ".pt"))


@torch.inference_mode()
def main():
    start = time.monotonic()
    vocab = Vocabulary()
    hashes = NgramHashState(args, layout, vocab)
    hashes.token_map.numpy().astype("<u4").tofile(out / "token-map.bin")
    ids = torch.tensor([vocab.backend_tokenizer.encode("We the People", add_special_tokens=False).ids])
    assert ids.tolist() == [[2581, 270, 9637]]
    verify = sys.argv[4:]
    if verify:
        assert len(verify) == 1
        first = Path(verify[0])
        assert first.resolve() != out.resolve()
        proposal = torch.load(first / "draft.pt", weights_only=True)["words"]
        ids = torch.cat((ids, proposal), dim=1)
    ngrams = hashes(ids, 0)
    save("input", ids=ids, ngrams=ngrams)
    with torch.device("meta"):
        embed = ref.ParallelEmbedding(129280, 5120)
        head = ref.ParallelHead(129280, 5120)
        norm = ref.RMSNorm(5120, 1e-20)
    load(embed, "embed.")
    load(norm, "norm.")
    h = embed(ids).unsqueeze(2).repeat(1, 1, 4, 1)
    pre = ref.make_identity_pre_mix(h, 4)
    taps = []
    for i in range(40):
        layer = block(i)
        before, incoming = h, pre
        if layer.engram is not None:
            h = layer.engram(h, ngrams[:, :, layer.engram.layer_hash_index])
        if i in (37, 38, 39):
            taps.append(h.mean(2))
        h, pre = layer(h, 0, pre, None)
        assert torch.isfinite(h).all()
        save(str(i), before=before, incoming=incoming, h=h, pre=pre)
        print("layer", i, "elapsed", round(time.monotonic()-start, 2))
        del layer
    load(head, "head.")
    logits = head(norm(ref.Block.hc_pre(None, h, pre)), full_logits=True)
    if verify:
        # Recompute the complete prefix. This oracle has no writes to undo.
        target = logits[:, 3:].argmax(-1)
        assert torch.equal(logits[:, 2].argmax(-1), proposal[:, 0])
        stop = next((j for j in range(5) if target[0, j] != proposal[0, j+1]), 5)
        keep = stop + 1
        ids = ids[:, :3+keep]
        taps = [t[:, :ids.size(1)] for t in taps]
        save("verified", target=target, proposal=proposal, committed=ids)
        print("target", target.tolist(), "committed", keep)
        anchor = target[:, stop]
    else:
        anchor = logits[:, -1].argmax(-1)
    save("head", logits=logits, anchor=anchor)
    print("anchor", anchor.tolist())
    taps = torch.cat(taps, -1)
    for i in range(40, 43):
        layer = block(i)
        if i == 40:
            layer.embed = embed
            h, source = layer.forward_embed(taps, anchor)
            pre = ref.make_identity_pre_mix(h, 4)
            save("context", taps=taps, source=source)
        # The first call fills [0,n-1), then feed row n-1 to open the draft.
        layer(h, 0, pre, source[:, :-1])
        before, incoming = h, pre
        h, pre = layer(h, ids.size(1)-1, pre, source[:, -1:])
        save(str(i), before=before, incoming=incoming, h=h, pre=pre)
    layer.head = head
    words, scores, confidence = layer.forward_head(h, pre, anchor)
    assert torch.isfinite(scores).all() and torch.isfinite(confidence).all()
    save("draft", words=words, scores=scores, confidence=confidence)
    print("DSpark", words.tolist(), "elapsed", time.monotonic()-start)


if __name__ == "__main__":
    main()
