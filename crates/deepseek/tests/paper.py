# SPDX-License-Identifier: Apache-2.0
"""Independent processor evaluation of the packed equations.

Use publisher BF16 boundaries to isolate the math from Volta half rounding.
Each target comparison starts from the publisher's input to that layer.
The three draft layers run consecutively. No import of model.py or its kernels.
"""
import math
from pathlib import Path
import sys
import torch
from torch.nn import functional as F
from weights import Stripes
from selection import shortlist

BF = torch.bfloat16
binary, root, reference = map(Path, sys.argv[1:4])
mode = sys.argv[4]
assert mode in ("spoil", "early", "all", "draft")
pack = Stripes(binary, root)


def record(name):
    return torch.load(reference / f"{name}.pt", weights_only=True, map_location="cpu")


def compare(name, actual, expected):
    assert actual.shape == expected.shape, (name, actual.shape, expected.shape)
    a, b = [v.float().flatten(2)[0] for v in (actual, expected)]
    cos = F.cosine_similarity(a, b, 1)
    err = (a-b).abs().amax(1)
    print(name, "cos", cos.tolist(), "max", err.tolist())
    assert torch.isfinite(a).all() and cos.min() >= .9999, (name, "row direction")
    assert (err <= .02*b.abs().amax(1)).all(), (name, "peak relative to row maximum")


def fp8(x):
    blocks = x.float().unflatten(-1, (-1, 32))
    peak = blocks.abs().amax(-1, keepdim=True).clamp_min(1e-4)
    scales = torch.exp2(torch.ceil(torch.log2(peak / 448)))
    return ((blocks / scales).to(torch.float8_e4m3fn).float()*scales).flatten(-2).to(BF)


def fp4(x, width):
    blocks = x.float().unflatten(-1, (-1, width))
    raw = blocks.abs().amax(-1, keepdim=True) / 6
    if width == 16:
        scales = raw.clamp_min(2**-9).to(torch.float8_e4m3fn).float()
    else:
        scales = torch.exp2(raw.clamp_min(2**-126).log2().ceil())
    y = blocks / scales
    # Round to the nearest representable magnitude, ties to even.
    step = torch.where(y.abs() < 2, .5, torch.where(y.abs() < 4, 1., 2.))
    return ((y/step).round().clamp(-6/step, 6/step)*step*scales).flatten(-2).to(BF)


def norm(x, weight):
    z = x.float()
    return (z * torch.rsqrt(z.square().mean(-1, keepdim=True)+1e-20)*weight.float()).to(BF)


def turn(x, positions, indexed, inverse=False):
    i = torch.arange(32, dtype=torch.float32)
    base = 160000 if indexed else 10000
    f = 1 / base**(i/32)
    if indexed:
        lo = math.floor(32*math.log(65536/(64*math.pi))/math.log(base))
        hi = math.ceil(32*math.log(65536/(2*math.pi))/math.log(base))
        r = ((i-lo)/(hi-lo)).clamp(0, 1)
        f = f/16*r + f*(1-r)
    phi = torch.outer(positions.float(), -f if inverse else f)
    if x.ndim == 3:
        phi = phi.unsqueeze(1)
    a, b = x[..., -64:].float().unflatten(-1, (32, 2)).unbind(-1)
    c, s = torch.cos(phi), torch.sin(phi)
    return torch.cat((x[..., :-64], torch.stack((a*c-b*s, b*c+a*s), -1).flatten(-2).to(BF)), -1)


def matrix(base):
    w = pack.read(base+".weight")
    s = pack.read(base+".scale").float()
    if w.dtype == torch.int8:
        raw = w.view(torch.uint8)
        codes = torch.stack((raw & 15, raw >> 4), -1).flatten(1)
        values = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6., -0., -.5, -1., -1.5, -2., -3., -4., -6.])
        data = torch.take(values, codes.long())
    else:
        data = w.float()
        s = s.repeat_interleave(32, 0)
    return (data.unflatten(1, (-1, 32)) * s.unsqueeze(-1)).flatten(1).to(BF)


def linear(x, name):
    return F.linear(fp8(x), matrix(name))


def engram(x, prefix, hashes):
    base = prefix+"engram."
    rows = hashes.flatten().tolist()
    # Host tables are not part of a card's rank image.
    w = pack.orig.read(base+"embed.weight").view(torch.uint8)[rows].view(torch.float8_e4m3fn)
    s = pack.orig.read(base+"embed.scale").view(torch.uint8)[rows].view(torch.float8_e8m0fnu)
    dense = w.float() * s.float().repeat_interleave(32, dim=1)
    p = linear(dense.reshape(len(x), -1).to(BF), base+"wkv").reshape(len(x), 5, -1).float()
    k, v = p[:, :4], p[:, 4:]
    q = x.float()
    w = pack.read(base+"q_weight").float()*pack.read(base+"k_weight").float()
    corr = (q*w*k).sum(-1, keepdim=True)
    d = corr*(torch.rsqrt(q.square().mean(-1, True)+1e-20)*torch.rsqrt(k.square().mean(-1, True)+1e-20))/math.sqrt(5120)
    gain = torch.sigmoid(torch.copysign(d.abs().clamp_min(1e-6).sqrt(), d))
    return (q + gain*v).to(BF)


def mix(x, incoming, prefix, op):
    def param(key):
        return pack.read(prefix+"hc_"+op+"_"+key)
    flat = x.flatten(1).float()
    dot = F.linear(flat, param("fn"))*torch.rsqrt(flat.square().mean(-1, True)+1e-20)
    t = dot*param("scale").repeat_interleave(torch.tensor([4, 4, 16]))+param("base")
    pre = t[:, :4].sigmoid()+1e-6
    gain = 2*t[:, 4:8].sigmoid()
    c = t[:, 8:].view(-1, 4, 4).softmax(-1)+1e-6
    for axis in [1]+[2, 1]*19:
        c = c / (c.sum(axis, keepdim=True)+1e-6)
    h = ((incoming if mode != "spoil" else pre).unsqueeze(-1)*x.float()).sum(1).to(BF)
    return norm(h, pack.read(prefix+op+"_norm.weight")), pre, gain, c


def route(x, prefix, picks):
    base = prefix+"ffn."
    logits = F.linear(x.float(), pack.read(base+"gate.weight").float())
    u = F.softplus(logits).sqrt()
    chosen = (u+pack.read(base+"gate.bias")).argsort(dim=1, descending=True, stable=True)[:, :picks]
    w = u.gather(1, chosen)
    w = w/(w.sum(1, True)+1e-20)*1.5

    def expert(z, key, coeff):
        a = linear(z, base+key+".w1").float().clamp_max(10)
        b = linear(z, base+key+".w3").float().clamp(-10, 10)
        return linear((F.silu(a)*b*coeff).to(BF), base+key+".w2").float()

    out = torch.zeros_like(x, dtype=torch.float32)
    for e in chosen.unique(sorted=True):
        rows, slots = torch.where(chosen == e)
        out[rows] += expert(x[rows], f"experts.{int(e)}", w[rows, slots, None])
    return (out + expert(x, "shared_experts", 1.)).to(BF)


def select(x, low, a, layer, cache):
    ratio = 2 if layer < 20 else 1
    m = len(x)//ratio
    pos = torch.arange(m)*ratio
    if layer in (2, 8, 14, 20):
        b = a+"compressor."
        w = pack.read(b+"wkv.weight")
        if ratio == 2:
            project = lambda t: F.linear(x[:2*m].float(), t.float()).view(m, 2, -1)
            raw = (project(w)*project(pack.read(b+"wgate.weight")).softmax(1)).sum(1).to(BF)
        else:
            raw = F.linear(x, w)
        z = norm(raw, pack.read(b+"norm.weight"))
        k = norm(F.linear(z, pack.read(a+"indexer.wk.weight")), pack.read(a+"indexer.k_norm.weight"))
        cache["key"] = fp4(turn(k, pos, True), 32)
        cache["latent"] = fp4(turn(z, pos, True), 16)
    if layer in (2, 8, 14, 20, 24, 28, 32, 36):
        iq = linear(low, a+"indexer.wq_b").view(len(x), 32, 128)
        iq = fp4(turn(iq, torch.arange(len(x)), True), 32)
        weights = F.linear(x, pack.read(a+"indexer.weights_proj.weight"))/64
        scores = ((iq @ cache["key"].T).relu()*weights[..., None]).sum(1)
        cache["picks"] = []
        if layer == 20:
            cache["blocks"] = []
        for r in range(len(x)):
            reach = (r+1)//ratio
            previous = cache["blocks"][r] if layer > 20 else None
            selected, blocks = shortlist(scores[r, :reach], layer, previous)
            if layer == 20:
                cache["blocks"].append(blocks)
            cache["picks"].append(selected)


def attention(x, prefix, i, cache, source):
    a = prefix+"attn."
    indexed = 2 <= i < 40
    pos = torch.arange(len(x)) + (len(source) if i >= 40 else 0)
    low = norm(linear(x, a+"wq_a"), pack.read(a+"q_norm.weight"))
    q = turn(linear(low, a+"wq_b").view(len(x), 64, 512), pos, indexed)
    w = matrix(a+"wkv")
    kn = pack.read(a+"kv_norm.weight")
    def window(v, p):
        return fp8(turn(norm(F.linear(fp8(v), w), kn), p, indexed))
    win = window(x, pos)
    if indexed:
        select(x, low, a, i, cache)
    if i >= 40:
        all_rows = torch.cat((window(source, torch.arange(len(source)))[-128:], win))
    sink = pack.read(a+"attn_sink")
    # This short prompt uses one 64-key tile. Keep masked lanes through
    # the products and FP32 reduction. Compacting to eight lanes changed
    # five BF16 results in the drafter.
    tile = torch.zeros((len(q), 64, 512), dtype=torch.float32)
    live = torch.zeros((len(q), 1, 64), dtype=torch.bool)
    for r in range(len(q)):
        table = all_rows if i >= 40 else win[max(0, r-127):r+1]
        assert len(table) <= 64
        tile[r, :len(table)] = table
        live[r, 0, :len(table)] = True
        if indexed:
            extra = cache["latent"][cache["picks"][r]]
            assert len(win)+len(extra) <= 64
            tile[r, len(win):len(win)+len(extra)] = extra
            live[r, 0, len(win):len(win)+len(extra)] = True
    logits = torch.bmm(q.float(), tile.transpose(1, 2)) * (512**-.5)
    logits.masked_fill_(~live, -torch.inf)
    peak = logits.amax(2, True)
    mass = (logits-peak).exp()
    value = torch.bmm(mass.to(BF).float(), tile)
    out = value/(mass.sum(2, True)+(sink[None, :, None]-peak).exp())
    z = fp8(turn(out.to(BF), pos, indexed, True)).reshape(len(x), 8, -1)
    oa = matrix(a+"wo_a").view(8, 1024, 4096)
    return linear(torch.bmm(z.transpose(0, 1), oa.transpose(1, 2)).transpose(0, 1).flatten(1), a+"wo_b")


def layer(h, pre, i, cache, ngrams, source=None):
    prefix = f"layers.{i}." if i < 40 else f"mtp.{i-40}."
    if i in (1, 14):
        h = engram(h, prefix, ngrams[:, int(i == 14)])
    for kind in ("attn", "ffn"):
        x, pre, gain, c = mix(h, pre, prefix, kind)
        y = attention(x, prefix, i, cache, source) if kind == "attn" else route(x, prefix, 6 if i < 40 else 3)
        h = ((c[..., None]*h[:, :, None]).sum(1) + gain[..., None]*y[:, None, :]).to(BF)
    return h, pre


def collapse(h, pre):
    return (h.float()*pre[..., None]).sum(1).to(BF)


@torch.inference_mode()
def main():
    test = record("input")
    cache = {}
    selected = {"spoil": [0], "early": [0, 1, 2, 3], "all": [0, 1, 2, 3, 14, 20, 24, 28], "draft": []}
    for i in selected[mode]:
        row = record(i)
        h, pre = layer(row["before"][0], row["incoming"][0], i, cache, test["ngrams"][0])
        compare(f"layer {i}", h[None], row["h"])
        compare(f"pre {i}", pre[None], row["pre"])
    if mode in ("early", "spoil"):
        return
    head = pack.read("head.weight")
    def logits(x):
        return torch.cat([F.linear(x.float(), w.float()) for w in head.split(4096)], -1)
    final = record(39)
    raw = collapse(final["h"][0], final["pre"][0])
    scores = logits(norm(raw, pack.read("norm.weight")))
    compare("head", scores[None], record("head")["logits"])
    anchor = scores[-1].argmax()
    assert anchor == record("head")["anchor"][0]
    taps = torch.cat([record(i)["before"][0].mean(1) for i in (37, 38, 39)], -1)
    source = norm(linear(taps, "mtp.0.main_proj"), pack.read("mtp.0.main_norm.weight"))
    compare("context", source[None], record("context")["source"])
    indices = torch.tensor([int(anchor)]+[128799]*4)
    h = pack.read("embed.weight")[indices, None].repeat(1, 4, 1)
    pre = torch.tensor([[1., 0., 0., 0.]]).repeat(5, 1)
    for i in (40, 41, 42):
        h, pre = layer(h, pre, i, {}, None, source)
        compare(f"draft pre {i-40}", pre[None], record(i)["pre"])
        compare(f"DSpark {i-40}", h[None], record(i)["h"])
    raw = collapse(h, pre)
    scores = logits(norm(raw, pack.read("mtp.2.norm.weight")))
    embed = pack.read("mtp.2.markov_head.embed.weight")
    markov = pack.read("mtp.2.markov_head.head.weight").float()
    proj = pack.read("mtp.2.confidence_head.proj.weight").float()
    words = [int(anchor)]
    confidence = []
    for j in range(5):
        e = embed[words[-1]].float()
        scores[j] += markov @ e
        confidence.append(proj @ torch.cat((raw[j].float(), e)))
        words.append(int(scores[j].argmax()))
    draft = record("draft")
    compare("draft logits", scores[None], draft["scores"])
    compare("confidence", torch.cat(confidence).view(1, 1, -1), draft["confidence"][:, None])
    print("DSpark", words)
    assert words == draft["words"][0].tolist()


if __name__ == "__main__":
    try:
        main()
    finally:
        pack.close()
