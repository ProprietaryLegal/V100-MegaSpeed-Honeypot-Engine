# SPDX-License-Identifier: Apache-2.0
"""Check TP4 cuts with actual HF expert inputs. CPU arithmetic, no collective."""
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

from paper import parameters
from reference import load, prompt
from weights import image, unpack


class Rank:
    def __init__(self, folder, rank):
        header, self.data = image(folder / f"rank{rank}.hpk")
        assert header["cards"] == 4 and header["rank"] == rank
        self.tensors = {t["name"]: t for t in header["tensors"]}
        self.codes = parameters()

    def raw(self, name):
        t = self.tensors[name]
        return self.data[t["offset"]:t["offset"] + t["bytes"]]

    def projection(self, name):
        weight = self.tensors[name]
        n, k = weight["shape"]
        codes = unpack(self.raw(name), n, k//16, True)
        scale = unpack(self.raw(name+"_scale"), n, k//16, False)
        groups = torch.from_numpy(scale.copy()).view(torch.float8_e4m3fn).float()
        values = self.codes[torch.from_numpy(codes).long()].view(n, k//16, 16)
        return (values * groups[:, :, None]).reshape(n, k) * weight["global_scale"]

    def routed(self, layer, hidden, ids, probabilities):
        result = torch.zeros_like(hidden)
        for index in ids.unique().tolist():
            rows, slots = torch.where(ids == index)
            key = f"layers.{layer}.mlp.experts.{index}."
            gate, up, down = (self.projection(key + p + "_proj.weight") for p in ("gate", "up", "down"))
            assert gate.shape == up.shape == (128, 2048) and down.shape == (2048, 128)
            x = hidden[rows]
            middle = F.silu(x @ gate.T) * (x @ up.T)
            result[rows] += (middle @ down.T) * probabilities[rows, slots, None]
        return result


@torch.inference_mode()
def run(root, folder, spoil):
    model, head = load(root)
    inputs = {}
    for layer in (0, 39):
        def save(module, args, result, layer=layer):
            inputs[layer] = (args, result)
        model.layers[layer].mlp.experts.register_forward_hook(save)
    hidden = model(input_ids=prompt(root)[:, :8], use_cache=True).last_hidden_state[0]
    assert set(inputs) == {0, 39}
    ranks = [Rank(folder, r) for r in range(4)]
    # Keep HF activations in float. This checks the partition in isolation.
    for layer, (args, expected) in inputs.items():
        terms = [r.routed(layer, *args) for r in ranks]
        if spoil:
            terms.pop()
        got = torch.stack(terms).sum(0)
        torch.testing.assert_close(got, expected)
        print(f"layer {layer+1} TP4 routed sum, eight rows, max abs {abs(got-expected).max():.9g}")
    scores, words = [], []
    for i, rank in enumerate(ranks):
        weight = torch.from_numpy(rank.raw("lm_head.weight").copy()).view(torch.float16).view(62080, 2048)
        value, word = (hidden @ weight.float().T).max(1)
        scores.append(value)
        words.append(word + i*62080)
    best = torch.stack(scores).argmax(0)
    winners = torch.stack(words)[best, torch.arange(8)]
    assert torch.equal(winners, (hidden @ head.T).argmax(1))
    print("TP4 head local scores and rank offsets give all eight HF winners")


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:] == ["spoil"])
