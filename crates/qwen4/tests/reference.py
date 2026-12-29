# SPDX-License-Identifier: Apache-2.0
"""Run the installed Hugging Face text model with the original RadixArk tensors.

Materialize only experts visited by HF eager forward. Resolve PLE rows on demand.
No pack data and no Honeypot math enter this run.
"""
import json
from pathlib import Path
import sys

import numpy as np
import torch
from transformers import AutoTokenizer
from transformers.models.qwen4_moe import modeling_qwen4_moe as hf

from weights import PLE, PREFIX, SCALE, Source


def request():
    design = Path(__file__).resolve().parents[3] / "docs" / "DESIGN.md"
    passage = design.read_text().split("One program,", 1)[1].split()
    request = "Repeat this passage verbatim, without adding any comments.\n\nOne program, " + " ".join(passage[:90])
    assert len(request.split()) == 100
    return request


def prompt(root):
    tokenizer = AutoTokenizer.from_pretrained(root / "tokenizer-compat", local_files_only=True)
    return tokenizer.apply_chat_template([{"role": "user", "content": request()}],
                                         add_generation_prompt=True, reasoning_effort="off",
                                         return_tensors="pt", return_dict=True)["input_ids"]


class Lexicon(torch.nn.Module):
    """The native embedding is too large to expand into floats on this host."""
    def __init__(self, source, parameter):
        super().__init__()
        self.weight = parameter
        self.source = source

    def forward(self, indices):
        rows = indices.flatten().tolist()
        raw = np.stack([self.source.get(PLE + f"ngram_embedding.shard_{n//1250028}.weight")[n%1250028]
                        for n in rows])
        return (torch.from_numpy(raw).view(torch.float8_e4m3fn).float() *
                self.source.get(SCALE).item()).reshape(*indices.shape, 128)


class Experts:
    """Indexable backing of HF's two stacked parameters, from unpacked source rows."""
    def __init__(self, source, layer, parts):
        self.source = source
        self.base = PREFIX + f"layers.{layer}.mlp.experts."
        self.parts = parts
        levels = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6., -0., -.5, -1., -1.5, -2., -3., -4., -6.])
        byte = torch.arange(256)
        self.pairs = torch.stack((levels[byte % 16], levels[byte // 16]), 1)

    def matrix(self, expert, part):
        name = self.base + f"{expert}.{part}_proj.weight"
        codes = torch.from_numpy(self.source.get(name).copy())
        groups = torch.from_numpy(self.source.get(name + "_scale").copy()).view(torch.float8_e4m3fn)
        global_scale = self.source.get(name + "_scale_2").item()
        values = self.pairs.index_select(0, codes.flatten().int()).view(*groups.shape, 16)
        return values.mul_(groups.float().unsqueeze(-1)).mul_(global_scale).flatten(1)

    def __getitem__(self, expert):
        matrices = [self.matrix(int(expert), p) for p in self.parts]
        return matrices[0] if len(matrices) == 1 else torch.cat(matrices)


def load(root):
    source = Source(root)
    config = hf.Qwen4MoeTextConfig.from_dict(json.loads((root / "config.json").read_bytes())["text_config"])
    config._attn_implementation = "eager"
    config._experts_implementation = "eager"
    with torch.device("meta"):
        model = hf.Qwen4MoeTextModel(config)
    model.rotary_emb = hf.Qwen4MoeTextRotaryEmbedding(config)
    assert model.layers[0].linear_attn.norm.activation == "sigmoid"
    assert config.norm_topk_prob
    for i, layer in enumerate(model.layers):
        experts = layer.mlp.experts
        del experts.gate_up_proj, experts.down_proj
        experts.gate_up_proj = Experts(source, i, ["gate", "up"])
        experts.down_proj = Experts(source, i, ["down"])
    ple = model.layers[1].ple.ple_embedding
    ple.ngram_embedding = Lexicon(source, ple.ngram_embedding.weight)

    def dense(name):
        return torch.from_numpy(source.get(name).copy()).view(torch.bfloat16).float()

    for name, parameter in model.named_parameters():
        if name.endswith(".ngram_embedding.weight"):
            continue
        parent, attr = name.rsplit(".", 1)
        value = dense(PREFIX + name)
        assert value.shape == parameter.shape
        setattr(model.get_submodule(parent), attr, torch.nn.Parameter(value, requires_grad=False))
    for name in ["layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets"]:
        setattr(ple, name, torch.from_numpy(source.get(PLE + name).copy()))
    return model.eval(), dense("lm_head.weight")


@torch.inference_mode()
def run(root, output):
    ids = prompt(root)
    print(f"HF eager, 100 words, {ids.shape[1]} input tokens", flush=True)
    model, head = load(root)
    captures = []
    hooks = [layer.register_forward_hook(lambda module, args, result: captures.append(result[0].clone()))
             for layer in model.layers[:6]]
    result = model(input_ids=ids, use_cache=True)
    for hook in hooks:
        hook.remove()
    rows = torch.stack(captures)
    assert rows.shape == (6, ids.shape[1], 8192) and torch.isfinite(rows).all()
    print("HF prompt complete", list(rows.shape), flush=True)
    answer = []
    for pos in range(32):
        if pos:
            result = model(input_ids=torch.tensor([[answer[-1]]]), cache=result.cache, use_cache=True)
        logits = head @ result.last_hidden_state[0, -1]
        assert torch.isfinite(logits).all()
        answer.append(logits.argmax().item())
        if (pos+1) % 8 == 0:
            print(f"HF generated {pos+1}", flush=True)
    assert not set(answer[:-1]).intersection((248044, 248046))
    np.savez(output, rows=rows.numpy(), answer=np.array(answer, dtype="<i4"))


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
