# SPDX-License-Identifier: Apache-2.0
"""Compare binary16 residual streams with the first eight Meta decoder layers.

Input is the prompt IDs, eight residual tensors in layer order, then the
last row's best ID after the final norm and vocabulary projection.
"""
import json
import sys

import numpy as np
import torch
from safetensors import safe_open
from transformers.models.muse_glimmer.modeling_muse_glimmer import (
    MuseGlimmerRMSNorm,
    MuseGlimmerTextConfig,
    MuseGlimmerTextDecoderLayer,
    MuseGlimmerTextRotaryEmbedding,
)

from prompts import model

index = json.loads((model / "model.safetensors.index.json").read_bytes())["weight_map"]
prefix = "model.language_model."
levels = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6., -0., -.5, -1., -1.5, -2., -3., -4., -6.])


def raw(key):
    with safe_open(model / index[key], framework="pt", device="cpu") as f:
        return f.get_tensor(key)


def weight(name, rows=slice(None)):
    if name + "_scale" not in index:
        return raw(name).float()
    codes = raw(name)[rows]
    scale = raw(name + "_scale").view(torch.uint8)[rows].view(torch.float8_e4m3fn).float() * raw(name + "_scale_2")
    out = torch.empty(len(codes), codes.size(1) * 2)
    # The checkpoint has ordinary rows and even indices in the low nibble.
    for x, s, dst in zip(codes.split(1024), scale.split(1024), out.split(1024), strict=True):
        dst[:, 0::2] = levels[(x & 15).long()]
        dst[:, 1::2] = levels[(x >> 4).long()]
        dst.view(len(x), -1, 16).mul_(s.unsqueeze(-1))
    return out


def compare(i, actual, expected):
    assert actual.shape == expected.shape
    cos = torch.nn.functional.cosine_similarity(actual, expected, dim=-1)
    rel = (actual - expected).norm() / expected.norm()
    print(f"layer {i+1} cosine mean {cos.mean():.8f} min {cos.min():.8f} "
          f"relative L2 {rel:.6f}", flush=True)
    assert cos.mean() > .999 and cos.min() > .99, i+1


@torch.inference_mode()
def main(n):
    cfg = MuseGlimmerTextConfig.from_dict(json.loads((model / "config.json").read_bytes())["text_config"])
    cfg._attn_implementation = "eager"
    data = sys.stdin.buffer
    ids = torch.from_numpy(np.frombuffer(data.read(n*4), "<i4").copy()).long()
    actual = np.frombuffer(data.read(8*n*cfg.hidden_size*2), "<f2").reshape(8, n, cfg.hidden_size)
    best, = np.frombuffer(data.read(), "<i4")
    pos = torch.arange(n).unsqueeze(0)
    embed = MuseGlimmerRMSNorm(eps=cfg.rms_norm_eps, with_scale=False)
    x = embed(weight(prefix + "embed_tokens.weight", ids)).unsqueeze(0)
    angles = MuseGlimmerTextRotaryEmbedding(cfg)(x, pos)
    delta = pos.T - pos
    for i in range(8):
        with torch.device("meta"):
            layer = MuseGlimmerTextDecoderLayer(cfg, i)
        layer.load_state_dict({name: weight(f"{prefix}layers.{i}.{name}")
                               for name in layer.state_dict()}, assign=True)
        window = cfg.layer_types[i] == "sliding_attention"
        allowed = delta >= 0
        if window:
            allowed &= delta < cfg.sliding_window
        mask = torch.zeros(n, n).masked_fill_(~allowed, -torch.inf)[None, None]
        x = layer.eval()(x, attention_mask=mask, position_ids=pos,
                         position_embeddings=angles if window else None)
        compare(i, torch.from_numpy(actual[i].astype("float32")), x[0])
        del layer
    norm = MuseGlimmerRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
    norm.load_state_dict({"weight": raw(prefix + "norm.weight").float()})
    last = norm(x[0, -1])
    dots = torch.cat([weight("lm_head.weight", slice(j, j+4096)) @ last
                      for j in range(0, cfg.vocab_size, 4096)])
    cap = cfg.final_logit_softcapping
    scores = cap * torch.tanh(dots * cfg.output_multiplier / cap)
    print(f"last word paper {best} transformers {scores.argmax().item()}", flush=True)
    assert best == scores.argmax().item()


if __name__ == "__main__":
    main(int(sys.argv[1]))
