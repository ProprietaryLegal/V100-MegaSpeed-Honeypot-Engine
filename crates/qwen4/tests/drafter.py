# SPDX-License-Identifier: Apache-2.0
"""Compare IncoAI's sized DFlash doors with NumPy using the real weights and cut rows."""
import json
import os
from pathlib import Path
import struct
import sys

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"kernels"/"test"))
from card import Card, Kind, Room
sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"kernels"/"draft"/"test"))
from guesses import Dice, Odds, check

folder, model, capture = map(Path, sys.argv[1:])
file = model/"model.safetensors"
with file.open("rb") as f:
    size, = struct.unpack("<Q", f.read(8))
    entries = json.loads(f.read(size))


def weight(name):
    w = entries[name]
    if w["dtype"] != "BF16":
        raise ValueError(name)
    buf = np.memmap(file, "<u2", "r", 8+size+w["data_offsets"][0], tuple(w["shape"]))
    return (buf.astype(np.uint32) << 16).view(np.float32).astype(np.float16)


card = Card(0)
lib = Kind(card, folder, "draft")
links = Kind(card, folder, "links")
spoiled = Kind(card, Path(os.environ["DAMAGED_DRAFT"]), "draft") if "DAMAGED_DRAFT" in os.environ else None
wrong = {}
caught = set()


def run(name, library=lib, **args):
    data = {k: Room(card, np.ascontiguousarray(v)) if isinstance(v, np.ndarray) else v for k, v in args.items()}
    if spoiled and library is lib:
        spoiled.door(name, **data)()
        card.wait()
        changed = {"sized_tap": "taps", "half_features": "output", "sized_filter": "output", "sized_turn": "q",
                   "sized_lists": "partial", "sized_rank": "ids", "sized_edges": "edges", "propose": "answer"}[name]
        wrong[name] = data[changed].get()
        for key in ("taps", "q", "k"):
            if key in data:
                data[key].put(args[key])
    library.door(name, **data)()
    card.wait()
    for k, buf in data.items():
        if isinstance(buf, Room):
            if args[k].flags.writeable:
                args[k][...] = buf.get()
            buf.free()


def close(label, got, want):
    ratio = np.linalg.norm(got.astype(float)-want)/np.linalg.norm(want.astype(float))
    if not ratio < 0.002:
        raise ValueError((label, ratio))
    print(label, ratio, flush=True)


def reject(name, want, *, exact=False):
    if not spoiled:
        return
    got = wrong[name]
    if exact:
        same = np.array_equal(got, want)
    else:
        same = np.linalg.norm(got.astype(float)-want) < .002*np.linalg.norm(want.astype(float))
    if same:
        raise ValueError("accepted damaged "+name)
    caught.add(name)


def project(rows, matrix):
    return (rows.astype(np.float32) @ matrix.astype(np.float32).T).astype(np.float16)


x = np.fromfile(capture/"state_mix.hidden.out", np.float16).reshape(8, 2048)
taps = np.zeros((8, 5, 2048), np.float16)
for i in range(5):
    a = np.roll(x, i, axis=0)
    run("sized_tap", rows=8, hidden=2048, tap=i, input=a, taps=taps)
    np.testing.assert_array_equal(taps[:, i], a)
    if i == 0 and spoiled:
        wrong["sized_tap"] = wrong["sized_tap"][:, i]
        reject("sized_tap", a, exact=True)
fc = weight("fc.weight")
result = np.zeros_like(x)
run("half_features", rows=8, hidden=2048, taps=taps, weight=fc, output=result)
projected = project(taps.reshape(8, -1), fc)
close("fc", result, projected)
reject("half_features", projected)

base = weight("layers.0.attention_conv.base_kernel")
delta = project(x, weight("layers.0.attention_conv.kernel_projection.weight")).reshape(8, 2, 2, 128)
for side in range(2):
    run("sized_filter", chats=2, block=4, side=side, hidden=2048, scale=1., input=x,
        delta=delta, base=base, restore=None, output=result)
    y = np.zeros_like(x, dtype=np.float32)
    for r in range(8):
        for i in range(min(2, r % 4+1)):
            y[r] += x[r-i]*(base[side, i].astype(float)+np.repeat(delta[r, side, i], 16))
    close("filter", result, y)
    reject("sized_filter", y)

angles = np.arange(22)[:, None] * 1.e7**(-np.arange(64)/64)
angles = np.concatenate([np.cos(angles), np.sin(angles)], axis=1).astype(np.float32)
turn = dict(chats=2, block=4, queries=16, keys=2, epsilon=1e-6, extra=None, angles=angles)
wanted = {}
for key in ("q", "k"):
    name = "layers.0.self_attn."+key
    norm = weight(name+"_norm.weight")
    z = project(x, weight(name+"_proj.weight")).reshape(8, -1, 128)
    turn[key+"_norm"], turn[key] = norm, z
    a = z.astype(float)
    a = a*norm/np.sqrt((a*a).mean(-1, keepdims=True)+1e-6)
    b = np.concatenate([-a[:, :, 64:], a[:, :, :64]], axis=2)
    co, si = np.split(angles.reshape(2, 11, 128)[:, :4].reshape(8, 1, 128), 2, axis=2)
    wanted[key] = a*np.tile(co, 2)+b*np.tile(si, 2)
run("sized_turn", **turn)
for key in wanted:
    close(key, turn[key], wanted[key])
reject("sized_turn", wanted["q"])

# Exercise padding, the last legal ID and ties on both sides of Muse's old boundary.
words, vocab = 248077, 248320
logits = np.resize(x, (2, vocab))
logits[:, words-1] = np.nextafter(x.max(), np.float16(np.inf))
logits[:, words:] = np.finfo(np.float16).max
partial = np.zeros((2, 256, 16), np.uint64)
ids, scores = np.zeros((2, 16), np.int32), np.zeros((2, 16), np.float32)
params = dict(steps=2, vocab=vocab, words=words)
run("sized_lists", **params, logits=logits, partial=partial)
run("sized_rank", **params, logits=logits, partial=partial, ids=ids, scores=scores)
order = np.argsort(-logits[:, :words], kind="stable")[:, :16]
np.testing.assert_array_equal(ids, order)
reject("sized_rank", order, exact=True)
# The list entry's low half is words - id. The last live ID wins this region.
region = (words-1)//1024
np.testing.assert_array_equal(partial[:, region, 0].astype(np.uint32), 1)
if spoiled:
    wrong["sized_lists"] = wrong["sized_lists"][:, region, 0].astype(np.uint32)
    reject("sized_lists", np.ones(2, np.uint32), exact=True)
np.testing.assert_array_equal(scores, np.take_along_axis(logits, ids, axis=1))

before, after = [weight("candidate_selector."+k+"_codebook") for k in ("predecessor", "successor")]
projection = project(x[:2], weight("candidate_selector.hidden_projection.weight"))
edges = np.zeros((2, 16, 16), np.float32)
anchor = np.array([248045], np.int32)
run("sized_edges", **params, chats=1, anchor=anchor, ids=ids, scores=scores,
    before=before, after=after, projected=projection, edges=edges)
for r in range(2):
    prev = ids[r-1] if r else np.repeat(anchor, 16)
    want = (before[prev].astype(float)*projection[r]) @ after[ids[r]].astype(float).T
    close("edges", edges[r], want+scores[r])
    if r == 0 and spoiled:
        wrong["sized_edges"] = wrong["sized_edges"][r]
        reject("sized_edges", want+scores[r])
    np.testing.assert_allclose(edges[r], want+scores[r], rtol=1e-5, atol=1e-4)
for dice in (Dice(), Dice(temperature=1., seed=7, place=2047, accepted=3)):
    answer = np.zeros(8, np.int32)
    run("propose", steps=2, chats=1, tree=False, anchor=anchor, ids=ids, edges=edges, answer=answer,
        picks=1, requests=np.zeros(5, np.int32), extra=np.array([dice.accepted], np.int32),
        dice=dice.letter(), **vars(Odds()))
    check(answer, int(anchor[0]), ids, edges, False, dice)
    # On several ranks the same high IDs address already gathered rows.
    compact = np.zeros_like(answer)
    run("propose", library=links, steps=2, chats=1, tree=False, anchor=anchor, ids=ids, edges=np.zeros_like(edges),
        scores=scores, projected=projection, roots=before[anchor], before=before[ids], after=after[ids],
        picks=1, requests=np.zeros(5, np.int32), extra=np.array([dice.accepted], np.int32),
        dice=dice.letter(), answer=compact, **vars(Odds()))
    np.testing.assert_array_equal(compact, answer)
    if spoiled:
        wrong["propose"] = wrong["propose"][2:4]
        reject("propose", answer[2:4], exact=True)
    if not dice.temperature:
        first = edges[0, 0].argmax()
        second = edges[1, first].argmax()
        np.testing.assert_array_equal(answer[:6], [2, anchor[0], ids[0, first], ids[1, second], 0, 1])
if spoiled:
    if len(caught) != 8:
        raise ValueError(f"incomplete fault coverage: {caught}")
    print("caught", sorted(caught))
print("IncoAI doors passed")
