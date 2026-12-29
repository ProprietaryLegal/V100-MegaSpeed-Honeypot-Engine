# SPDX-License-Identifier: Apache-2.0
"""On CPU: reference.py MODEL OUT [--verify | --sample | --long | --short] < z-lab/dflash@1a3834c/dflash/model.py"""
import hashlib
import json
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import torch
from safetensors import safe_open
from tokenizers import Tokenizer
from transformers.models.muse_glimmer import modeling_muse_glimmer as muse

# Test only. Never import a floating branch or execute a different program.
raw = sys.stdin.buffer.read()
digest = hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest()
if digest != "532f83ff913abe05e5efacab9a3c18e9b0d3cd09":
    raise ValueError(f"unexpected DFlash git blob {digest}")
df = ModuleType("dflash_reference")
exec(compile(raw, "dflash/model.py", "exec"), df.__dict__)
root, out = map(Path, sys.argv[1:3])
assert sys.argv[3:] in ([], ["--verify"], ["--sample"], ["--long"], ["--short"])
mode = sys.argv[3] if len(sys.argv) == 4 else ""
repo = Path(__file__).resolve().parents[3]
codes = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6., -0., -.5, -1., -1.5, -2., -3., -4., -6.])


class Weights:
    def __init__(self, folder):
        index = json.loads((folder / "model.safetensors.index.json").read_text())["weight_map"]
        self.files = {name: safe_open(folder / name, framework="pt") for name in set(index.values())}
        self.index = index

    def get(self, name):
        return self.files[self.index[name]].get_tensor(name)

    def weight(self, name, rows=slice(None)):
        name = name.removesuffix(".weight") if "codebook" in name else name
        w = self.get(name)
        if w.dtype != torch.uint8:
            return w[rows].float()
        # E2M1 low nibble first, sixteen values to each E4M3 block scale.
        s = self.get(name + "_scale").view(torch.uint8)[rows].view(torch.float8_e4m3fn)
        scale = self.get(name + "_scale_2")
        w = w[rows]
        result = torch.empty(w.shape[0], w.shape[1]*2)
        for start in range(0, len(w), 512):
            part = slice(start, start + 512)
            dest = result[part]
            dest[:, 0::2] = codes[(w[part] & 15).long()]
            dest[:, 1::2] = codes[(w[part] >> 4).long()]
            dest.view(len(dest), -1, 16).mul_((s[part].float() * scale).unsqueeze(-1))
        return result


def load(module, weights, prefix=""):
    module.load_state_dict({key: weights.weight(prefix + key) for key in module.state_dict()}, assign=True)
    return module.eval()


def target(weights, following):
    prefix = "model.language_model."
    config = muse.MuseGlimmerTextConfig(**json.loads((root / "config.json").read_text())["text_config"])
    config._attn_implementation = "eager"
    prompt = "The capital of France is"
    if mode == "--long":
        sys.path.insert(0, str(repo / "tools/bench"))
        from prompts import ASK
        prompt = ASK["reasoning"]
    words = Tokenizer.from_file(str(root / "tokenizer.json")).encode(prompt).ids
    assert words[0] == config.bos_token_id
    if mode == "--long":
        assert len(words) > 64
        np.array(words, dtype="i4").tofile(out / "long.ids")
    words += following
    x = weights.weight(prefix + "embed_tokens.weight", words)[None]
    x = muse.MuseGlimmerRMSNorm(eps=config.rms_norm_eps, with_scale=False)(x)
    n = len(words)
    mask = torch.full((1, 1, n, n), -torch.inf).triu(1)
    rotary = muse.MuseGlimmerTextRotaryEmbedding(config)(x, torch.arange(n)[None])
    states = [x]
    for i in range(config.num_hidden_layers):
        with torch.device("meta"):
            layer = muse.MuseGlimmerTextDecoderLayer(config, i)
        load(layer, weights, f"{prefix}layers.{i}.")
        x = layer(x, position_embeddings=rotary if config.layer_rope_theta[i] else None, attention_mask=mask)
        states.append(x)
        if i % 12 == 1:
            print("layer", i, "RMS", x.square().mean().sqrt().item(), flush=True)
    norm = load(muse.MuseGlimmerRMSNorm(config.hidden_size, config.rms_norm_eps), weights, prefix + "norm.")
    return states, norm(x[0, -(len(following)+1):])


@torch.inference_mode()
def reference():
    weights = Weights(root)
    following = np.fromfile(out / "graph.bin", "i4", 8).tolist() if mode in ("--verify", "--sample") else []
    if mode != "--short":
        states, final = target(weights, following)
    config = df.Qwen3Config(**json.loads((root / "drafter/config.json").read_text()))
    with torch.device("meta"):
        model = df.DFlash2DraftModel(config)
    model.rotary_emb = df.Qwen3RotaryEmbedding(config)
    draft = Weights(root / "drafter")
    load(model, draft)
    assert model.target_layer_ids == [1, 13, 25, 37, 49]
    head = weights.weight("lm_head.weight")
    if mode == "--short":
        source = np.load(out / "reference.npz")
        context = torch.from_numpy(source["taps"]).transpose(0, 1).reshape(1, 6, -1).float()
        best = torch.from_numpy(source["anchor"]).int()
    else:
        context = df.extract_context_feature(states, model.target_layer_ids).half().float()
        raw_scores = final @ head.T
        best = raw_scores.argmax(-1).int()
    n = context.shape[1]
    if mode == "--sample":
        # Use the independent full sort in kernels/draw on the published target's scores.
        import runpy
        oracle = runpy.run_path(str(repo / "kernels/draw/reference.py"))
        scores = (20 * torch.tanh(raw_scores * (26**-.5 / 20))).half().numpy()
        draw, dice = oracle["draw"], oracle["Dice"]
        for seed in (7, 11, 0, 37, 64, 71, 97, 1234):
            choices = [draw(row, dice(seed=seed, place=n-len(following)+i)) for i, row in enumerate(scores)]
            print("seed", seed, "draws", choices, flush=True)
            if choices[0] == following[0] and choices[1:3] != best[1:3].tolist():
                best = torch.tensor(choices, dtype=torch.int32)
                (out / "sample.seed").write_text(str(seed))
                break
        else:
            raise AssertionError("no sampled witness distinct from greedy")
    anchor = best[:1]
    taps = context[0].view(n, 5, -1).transpose(0, 1).half()
    if following:
        assert len(following) == 8 and anchor.item() == following[0]
        taps = taps[:, -8:]
        count = 1
        while count < 8 and best[count].item() == following[count]:
            count += 1
        anchor = best[count:count+1]
        n -= 8 - count
        context = context[:, :n]
        print("verified predictions", best[1:].tolist(), "kept rows", count, flush=True)
    if mode in ("--long", "--short"):
        for width in (1, 2, 3, 4, 7):
            noise = weights.weight("model.language_model.embed_tokens.weight", [anchor.item()] + [model.mask_token_id]*width)[None]
            hidden = model(position_ids=torch.arange(n+1+width)[None], target_hidden=context, noise_embedding=noise)[:, 1:]
            logits = model.compute_logits(hidden, lambda h: h @ head.T)
            path = model.candidate_selector.select(hidden, logits, anchor, 0.0)[0]
            print(mode, n, width, anchor.tolist(), path.tolist(), flush=True)
            with (out / f"{mode[2:]}{width}.bin").open("wb") as fixture:
                for item in (anchor.int(), path.int(), taps):
                    item.numpy().tofile(fixture)
        # Enumerate every extension of the chosen prefixes from the published selector scores.
        selector = model.candidate_selector
        score, ids = torch.topk(logits[0], 16)
        projection = selector.hidden_projection(hidden[0])
        frontier, words, parents, gains = [], [], [], []
        previous, depth, probability = anchor.item(), 0, 1.
        for row in range(7):
            last = selector.predecessor_codebook.weight[previous] * projection[depth]
            values = score[depth] + selector.successor_codebook(ids[depth]) @ last
            for word, p in zip(ids[depth], torch.softmax(values / 1.53, dim=-1)):
                frontier.append((probability * p.item(), word.item(), row, depth + 1))
            chosen = max(frontier, key=lambda x: x[0])
            frontier.remove(chosen)
            probability, previous, parent, depth = chosen
            gains.append(probability)
            words.append(previous)
            parents.append(parent)
        price = {1: 0, 2: .043, 4: .156, 7: .40}
        k = max(price, key=lambda k: sum(gains[:k]) - price[k])
        print("priced tree", words[:k], parents[:k])
        np.array([anchor.item(), k] + words[:k] + parents[:k], "i4").tofile(out / (mode[2:] + ".tree"))
        return
    noise = weights.weight("model.language_model.embed_tokens.weight", [anchor.item()] + [model.mask_token_id]*7)[None]
    pos = torch.arange(n + 8)[None]
    hidden = model(position_ids=pos, target_hidden=context, noise_embedding=noise)[:, 1:]
    logits = model.compute_logits(hidden, lambda h: h @ head.T)
    path = model.candidate_selector.select(hidden, logits, anchor, 0.0)[0]
    print("published chain", anchor.tolist(), path.tolist())
    if following:
        prefix = "sample" if mode == "--sample" else "next"
        # A chat that returns beside another one gets a four-mask block, including after a tree.
        short = model(position_ids=pos[:, :n+5], target_hidden=context, noise_embedding=noise[:, :5])[:, 1:]
        small = model.candidate_selector.select(short, model.compute_logits(short, lambda h: h @ head.T), anchor, 0.0)[0]
        print("four-mask chain", anchor.tolist(), small.tolist())
        small.int().numpy().tofile(out / (prefix + "4.bin"))
        with (out / (prefix + ".bin")).open("wb") as fixture:
            for item in (best[1:], torch.tensor([count], dtype=torch.int32), path.int(), taps):
                item.numpy().tofile(fixture)
        return
    with (out / "graph.bin").open("wb") as fixture:
        for item in (anchor.int(), path.int(), taps):
            item.numpy().tofile(fixture)
    # Individual operations see exactly the half inputs that cross the doors.
    x = model.layers[0].input_layernorm(noise.half().float()).half().float()
    conv = model.layers[0].attention_conv
    delta = conv.kernel_projection(x).half().float().view(1, 8, 2, 2, 416)
    filtered = df._grouped_dynamic_convolve(x, delta[:, :, 0], conv.base_kernel[0], 16)
    first = model.layers[0].self_attn
    q = first.q_proj(filtered).view(8, 32, 128).half().float()
    k = first.k_proj(filtered).view(8, 8, 128).half().float()
    v = first.v_proj(filtered).view(8, 8, 128).half().float()
    # Reuse genuine K,V to exercise a page wrap at the exact sliding boundary.
    cq, ck = first.q_norm(q), first.k_norm(k)
    angles = model.rotary_emb(x, torch.arange(2056)[None])
    tq, tk = df.apply_rotary_pos_emb(cq.transpose(0, 1)[None], ck.repeat(257, 1, 1).transpose(0, 1)[None], *angles)
    visible = df._attention_mask(tq, tk, is_causal=False, sliding_window=2048)
    assert visible[0,0].int().argmax(-1).tolist() == list(range(1, 9))
    tv = v.repeat(257, 1, 1).transpose(0, 1)[None]
    seen = torch.nn.functional.scaled_dot_product_attention(
        tq, tk.repeat_interleave(4, 1), tv.repeat_interleave(4, 1), attn_mask=visible)
    raw_logits = logits.half().float()
    picked = model.candidate_selector.select(hidden.half().float(), raw_logits, anchor, 0.0)[0]
    np.savez(out / "reference.npz", taps=taps,
             fc=model.fc(context)[0], anchor=anchor.int(), noise=noise[0].half(), x=x[0].half(),
             delta=delta[0].half(), filtered=filtered[0], q=q.half(), k=k.half(), v=v.half(),
             keys=tk[0, :, :2048].transpose(0, 1).half(), seen=seen[0].transpose(0, 1),
             hidden=hidden[0].half(), logits=raw_logits[0].half(), picked=picked[0].int(),
             projected=model.candidate_selector.hidden_projection(hidden.half().float())[0],
             chain=path[0].int())
    print("reference rows", n, "anchor", anchor.item(), "selector", picked.tolist())


reference()
