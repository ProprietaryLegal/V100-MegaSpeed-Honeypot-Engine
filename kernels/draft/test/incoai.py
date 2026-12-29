# SPDX-License-Identifier: Apache-2.0
"""Compare the new kernels to NumPy on real Qwen4 rows and reject a damaged build."""
from pathlib import Path
import json
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "test"))
from card import Card, Kind, Room

folder, damaged, pack, capture = map(Path, sys.argv[1:])
card = Card(0)
good, bad = (Kind(card, lib, "draft") for lib in (folder, damaged))
file = pack / "rank0.hpk"
with file.open("rb") as f:
    f.seek(12)
    n = int.from_bytes(f.read(4), "little")
    f.seek(24)
    header = json.loads(f.read(n))
weights = {w["name"]: w for w in header["tensors"]}


def plane(name):
    w = weights[name]
    return np.memmap(file, "<f2", "r", file.stat().st_size - header["data_bytes"] + w["offset"], tuple(w["shape"]))


def check(door, field, expected, **args):
    for library in (bad, good):
        data = {k: Room(card, np.ascontiguousarray(x)) if isinstance(x, np.ndarray) else x for k, x in args.items()}
        library.door(door, **data)()
        card.wait()
        got = data[field].get()
        for x in data.values():
            if isinstance(x, Room):
                x.free()
        if expected.dtype.kind in "iu":
            matches = np.array_equal(got, expected)
        else:
            error = np.linalg.norm(got.astype(float) - expected) / np.linalg.norm(expected.astype(float))
            matches = error < .002
        if matches != (library is good):
            raise ValueError((door, field, "missed corruption" if matches else "wrong result"))
    print(door, "passed and caught corruption", flush=True)


def bf(x):
    bits = np.asarray(x, dtype="<f4").view("<u4")
    return ((bits + 32767 + ((bits >> 16) & 1)) & 0xffff0000).view("<f4")


def normalized(x, weight):
    return x * weight / np.sqrt((x.astype(float)**2).mean(-1, keepdims=True) + 1.e-6)


x = np.fromfile(capture / "state_mix.hidden.out", np.float16).reshape(8, 2048)
anchor = np.array([248045], np.int32)
table = plane("embed_tokens.weight")
weight = plane("dflash2.layers.0.input_layernorm.weight")
past = table[[248045] + [248077] * 7].astype(np.float32)
check("dense_seed", "output", bf(normalized(past, weight)), rows=8, anchor=anchor, table=table,
      weight=weight, past=np.empty_like(past), output=np.empty_like(x))
check("dense_join", "past", bf(past + x), rows=8, input=x, weight=weight, past=past,
      scale=1., output=np.empty_like(x))

gate = np.tile(x, (1, 3)) / np.float16(32.)
up = np.roll(gate, 1, axis=0)
g = bf(gate * 32.)
product = bf(bf(g / (1 + np.exp(-g))) * bf(up * 32.))
scales = np.exp2(np.ceil(np.log2(np.maximum(1, np.abs(product).max(1) / 32752))))
check("product", "output", product / scales[:, None], rows=8, columns=6144, gate=gate, up=up,
      output=np.empty_like(gate), restore=np.empty(8, np.float32))

k, v = [x[:, i:i+256].reshape(8, 2, 128) for i in (0, 256)]
keys = np.tile(k, (257, 1, 1))
values = np.tile(v, (257, 1, 1))
phase = np.arange(2054, 2062)[:, None] * 1.e7**(-np.arange(64)/64)
angles = np.hstack((np.cos(phase), np.sin(phase))).astype(np.float32)
norm = plane("dflash2.layers.0.self_attn.k_norm.weight")
turned = normalized(k, norm)
a, b = np.split(turned, 2, axis=-1)
co, si = np.split(angles[:, None], 2, axis=-1)
expected = keys.copy()
expected[[2054, 2055, 0]] = np.concatenate([a*co-b*si, b*co+a*si], axis=-1)[:3]
check("dense_keep", "keys", expected, rows=8, first=np.array([2054], np.int32),
      path=np.array([0, 1, 2, -1, -1, -1, -1, -1], np.int32), angles=angles,
      weight=norm, k=k, v=v, keys=keys, values=values)

# A root at 2057 includes exactly 2047 older rows. Each query also
# includes itself. The next mask must have no influence.
out = np.empty((8, 16, 128), float)
for r in range(8):
    indices = np.arange(10 + r, 2057) % 2056
    kk = np.concatenate((expected[indices], k[:r+1])).astype(float)
    vv = np.concatenate((values[indices], v[:r+1])).astype(float)
    for h, query in enumerate(x[r].reshape(16, 128)):
        logits = (kk[:, h//8] @ query) / np.sqrt(128)
        p = np.exp(logits - logits.max())
        out[r, h] = (p @ vv[:, h//8]) / p.sum()
check("causal", "output", out.reshape(x.shape), rows=8, first=np.array([2054], np.int32),
      extra=np.array([3], np.int32), keys=expected, values=values, q=x, k=k, v=v,
      sums=np.empty((8, 16, 32, 130), np.float32), output=np.empty_like(x))


def rings(chats, rows):
    # The first chat has no accepted tail. The others use different positions
    # and the last one crosses the end of its physical ring.
    raw = np.stack([np.roll(x, i, axis=0)[:rows] for i in range(chats)])
    args = dict(chats=chats, rows=rows, q_norm=plane("dflash2.layers.0.self_attn.q_norm.weight"), k_norm=norm,
                q=raw, k=raw[:, :, :256], v=raw[:, :, 256:512],
                sums=np.empty((chats, rows, 16, 32, 130), np.float32), output=np.empty_like(raw))
    want = {key: [] for key in ("q", "k", "output")}
    alone = {key: [] for key in want}

    def put(fields):
        return {key: Room(card, np.ascontiguousarray(buf)) if isinstance(buf, np.ndarray) else buf
                for key, buf in fields.items()}

    def release(fields):
        for buf in fields.values():
            if isinstance(buf, Room):
                buf.get()
                buf.free()

    for i, first in enumerate((0, 31, 1000, 2054)):
        if i >= chats:
            args.update({f"{name}{i}": None for name in ("first", "extra", "angles", "ring")})
            continue
        phase = np.arange(first, first + rows + 7)[:, None] * 1.e7**(-np.arange(64)/64)
        turns = np.hstack((np.cos(phase), np.sin(phase))).astype(np.float32)
        ring = np.roll(np.stack((keys, values)), i, axis=1)
        start = np.array([first], np.int32)
        extra = np.array([i], np.int32) if i else None
        args.update({f"first{i}": start, f"extra{i}": extra, f"angles{i}": turns, f"ring{i}": ring})
        co, si = np.split(turns[i:i+rows, None].astype(float), 2, axis=-1)

        def rotate(name, heads):
            h = args[name][i].reshape(rows, heads, 128).astype(float)
            a, b = np.split(normalized(h, args[name + "_norm"]), 2, axis=-1)
            return np.concatenate((a*co - b*si, b*co + a*si), axis=-1).astype(np.float16)

        q1, k1 = rotate("q", 16), rotate("k", 2)
        want["q"].append(q1.reshape(rows, 2048))
        want["k"].append(k1.reshape(rows, 256))
        expect = np.empty_like(q1, dtype=float)
        for r in range(rows):
            slots = np.arange(max(0, first + i + r - 2047), first + i) % 2056
            kk = np.concatenate((ring[0, slots], k1[:r+1])).astype(float)
            vv = np.concatenate((ring[1, slots], args["v"][i, :r+1].reshape(-1, 2, 128))).astype(float)
            logits = q1[r].reshape(2, 8, 128).astype(float) @ kk.transpose(1, 2, 0) / np.sqrt(128.)
            p = np.exp(logits - logits.max(axis=-1, keepdims=True))
            expect[r] = ((p @ vv.transpose(1, 0, 2)) / p.sum(axis=-1, keepdims=True)).reshape(16, 128)
        want["output"].append(expect.reshape(rows, 2048))

        d = put(dict(first=start, extra=extra, angles=turns, keys=ring[0], values=ring[1],
                     q_norm=args["q_norm"], k_norm=norm, **{key: args[key][i] for key in ("q", "k", "v", "sums", "output")}))
        good.door("sized_turn", queries=16, keys=2, epsilon=1.e-6, chats=1, block=rows,
                  **{key: d[key] for key in ("extra", "angles", "q_norm", "k_norm", "q", "k")})()
        good.door("causal", rows=rows,
                  **{key: d[key] for key in ("first", "extra", "keys", "values", "q", "k", "v", "sums", "output")})()
        card.wait()
        for key in alone:
            alone[key].append(d[key].get())
        release(d)

    for library in (bad, good):
        d = put(args)
        library.door("qwen_rings", **d)()
        card.wait()
        for key in want:
            got = d[key].get()
            reference = np.array(want[key], dtype=float)
            relative = np.linalg.norm(got - reference) / np.linalg.norm(reference)
            identical = np.array_equal(got.view("<u2"), np.array(alone[key]).view("<u2"))
            if library is good and (not relative < .002 or not identical):
                raise ValueError(("qwen_rings", chats, rows, key, relative, identical))
            if library is bad and key == "output" and (not np.isfinite(relative) or relative < .002 or identical):
                raise ValueError(("missed bad ring scores", relative))
        release(d)
    print(chats, "rings", rows, "rows matched NumPy and individual halves, caught bad scores", flush=True)


for count in (2, 3, 4):
    for width in (2, 4, 8):
        rings(count, width)

ids = np.argsort(-x[1:], kind="stable")[:, :16].astype(np.int32)
scores = np.take_along_axis(x[1:], ids, axis=1).astype(np.float32)
projected = x[1:, :256]
before, after = [plane("dflash2.candidate_selector." + side + "_codebook") for side in ("predecessor", "successor")]
path = [anchor[0]]
for r in range(7):
    edge = after[ids[r]].astype(float) @ (before[path[-1]].astype(float) * projected[r])
    path.append(ids[r, np.argmax(scores[r] + edge)])
for local in (True, False):
    check("chain", "answer", np.array([7, *path, *range(7)], np.int32), steps=7, anchor=anchor, ids=ids,
          scores=scores, projected=projected, entries=len(before) if local else ids.size,
          roots=None if local else before[anchor], before=before if local else before[ids],
          after=after if local else after[ids], answer=np.zeros(16, np.int32))
