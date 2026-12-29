# SPDX-License-Identifier: Apache-2.0
"""Run the prompt doors on actual panels, checking each sender, owner and reader."""
import ctypes as C
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np

from features import HALF, WIDTH, Kind, Rank, Room, open_group, rounding, same
from beside import unpacked

EDGES = (81, 127, 128, 129, 255, 256, 257, 511, 513, 1024, 4095, 4096)


def matrix(r: Rank, path: Path, name: str) -> dict[str, object]:
    r.select()
    with path.open("rb") as source:
        length, = struct.unpack_from("<I", source.read(24), 12)
        tensors = {t["name"]: t for t in json.loads(source.read(length))["tensors"]}
    base = (24 + length + 2097151) // 2097152 * 2097152
    def load(key: str) -> Room:
        t = tensors[key]
        data = np.fromfile(path, np.uint8, t["bytes"], offset=base+t["offset"])
        assert data.size == t["bytes"]
        return Room(r.card, data)
    return dict(codes=load(name), scales=load(name + "_scale"))


def destinations(rooms, rank):
    rest = [r for i, r in enumerate(rooms) if i != rank]
    return {f"peer{i}": rest[i] if i < len(rest) else None for i in range(3)}


def together(ranks, calls, skew=False):
    for rank, run in zip(ranks, calls, strict=True):
        rank.select()
        if skew and rank.rank == len(ranks) - 1:
            time.sleep(0.005)
        run()
    for rank in ranks:
        rank.generation += 1  # own and spread each publish twice
        rank.check()


def reference(full, numbers, width, scale, all_columns):
    # Read the original unsplit pack, including the original panel order.
    cols = np.arange(WIDTH) if all_columns else np.unique(np.r_[
        np.arange(0, WIDTH, 127), [0, 1, 4, 7, 8, 15, 16, 31, 63, 127, 128, 255, 256, WIDTH-1]])
    codes = full["codes"].get().reshape(WIDTH, width//2)
    scales = full["scales"].get().reshape(WIDTH, width//16)
    exact = np.empty((len(numbers), len(cols)), dtype=np.float64)
    x = numbers.astype(np.float64)
    for i in range(0, len(cols), 512):
        part = cols[i:i+512]
        exact[:, i:i+len(part)] = (x @ unpacked(codes, scales, part).T) * scale
    return cols, exact


def measure(ranks, label, launches, meetings):
    # Use events on the real queues. A replay of Own sees the same data bank
    # every time, since it advances by two. Its incoming Deal has completed.
    rounds = 32
    for i in range(rounds):
        for rank, run in zip(ranks, launches, strict=True):
            rank.select()
            card = rank.card
            if i == 0:
                card("cuEventRecord", card.start, card.queue)
            run()
            if i == rounds - 1:
                card("cuEventRecord", card.stop, card.queue)
    times = []
    for r in ranks:
        r.generation += meetings * rounds - 1
        r.check()
        ms = C.c_float()
        r.card("cuEventElapsedTime", C.byref(ms), r.card.start, r.card.stop)
        times.append(round(ms.value * 1000 / rounds, 2))
    print(f"{label}, {rounds} laps in us by rank", times, flush=True)


NO_NEXT = dict(columns=0, kv_columns=0, scale=(0.,)*4, codes=None, scales=None, q=None, gate=None, k=None, v=None)


def following(r, n, silu):
    if n != 4096:
        return NO_NEXT
    part, keys = ("mlp", ["gate", "up"]) if silu else ("self_attn", ["q", "gate", "k", "v"])
    names = [f"layers.0.{part}.{key}_proj.weight" for key in keys]
    def panels(suffix):
        return r.room(np.concatenate([r.load(key + suffix, np.dtype("u1")) for key in names]))
    def empty(cols):
        return r.room(np.full((n, cols), np.nan, HALF))
    columns = (19968 if silu else 4096) // r.count
    scale = tuple(r.tensors[key]["global_scale"] for key in names)
    return dict(columns=columns, kv_columns=0 if silu else 128, codes=panels(""), scales=panels("_scale"),
                scale=scale + (0., 0.) if silu else scale, q=empty(columns),
                gate=None if silu else empty(columns), k=None if silu else empty(128), v=None if silu else empty(128))


def check_following(r, plan, hidden):
    if not plan["columns"]:
        return
    split = bool(plan["kv_columns"])
    args = dict(plan, input=hidden, rows=4096, width=WIDTH)
    refs = {}
    for key in ("q", "gate", "k", "v"):
        out = args.pop(key)
        if out:
            target = key if split else "output"
            refs[key] = args[target] = r.room(np.full(out.shape, np.nan, HALF))
    if not split:
        del args["kv_columns"]
        args["scale"] = args["scale"][:2]
    r.mul.door("tall_split" if split else "tall_silu", **args)()
    r.card.wait()
    for key, ref in refs.items():
        expected = ref.get()
        assert np.isfinite(expected).all()
        same(f"early {r.rank} {key}", plan[key].get(), expected)


def projection(ranks, pack, suffix, width, counts, profile, all_columns):
    cards = len(ranks)
    k = width // cards
    name = f"layers.0.{suffix}_proj.weight"
    first = ranks[0]
    full = matrix(first, pack.parent / "tp1" / "rank0.hpk", name)
    parts = [matrix(r, r.path, name) for r in ranks]
    scale = first.tensors[name]["global_scale"]
    assert all(r.tensors[name]["global_scale"] == scale for r in ranks)
    rng = np.random.default_rng(width)
    numbers = rng.standard_normal((max(counts), width), dtype=np.float32).astype(HALF)
    residual = rng.standard_normal((max(counts), WIDTH), dtype=np.float32).astype(HALF)
    first.select()
    cols, expected64 = reference(full, numbers, width, scale, all_columns)
    largest = 0.

    def run(start, n):
        nonlocal largest
        x, before = numbers[start:start+n], residual[start:start+n]
        norm = dict(rows=n, post_eps=1e-8, next_eps=1e-5, next_gemma=int(suffix != "mlp.down"))
        outputs, past, local, deals, owns = [], [], [], [], []
        bank = (first.generation+1) & 1
        for r, w in zip(ranks, parts, strict=True):
            r.select()
            outputs.append(r.room(np.full_like(before, np.nan)))
            past.append(r.room(before))
            local.append(r.room(np.full_like(before, np.nan)))
            shard = r.room(x[:, r.rank*k:(r.rank+1)*k])
            args = dict(rows=n, width=k, input=shard, **w)
            r.mul.door("tall_plain", columns=WIDTH, output=local[-1], scale=scale, **args)()
            deals.append(r.links.door("deal", **r.fields, **args))
            r.card.wait()
        plans = []
        for i, r in enumerate(ranks):
            r.select()
            plans.append(following(r, n, suffix == "self_attn.o"))
            owns.append(r.links.door("own", **r.fields, **norm, **plans[-1], **destinations(outputs, i), factor=scale,
                                     hidden=outputs[i], past=past[i], post=r.post, next=r.next))
        together(ranks, [lambda a=a, b=b: (a(), b()) for a, b in zip(deals, owns, strict=True)], n == 129)
        # Compare every delivered FP32 shard after the same scaling to an
        # independent one-card launch. A different tile layout would fail.
        merged = np.zeros((n, WIDTH), np.float32)
        owner = np.arange(n) // 128 % cards
        for sender, r in enumerate(ranks):
            r.select()
            own = local[sender].get()
            raw = np.empty_like(merged)
            for dest, t in enumerate(ranks):
                t.select()
                mask = owner == dest
                if not mask.any():
                    continue
                index = bank*(cards-1) + sender-int(sender > dest)
                if dest == sender:
                    index = (1-bank)*(cards-1)
                pos = t.box.at + 256 + index * t.fields["stride"]
                # A line interleaves two rows of sixteen columns. Undo
                # the tensor core's 0,1,4,5 / 2,3,6,7 lane order.
                rows = mask.sum()
                lines = t.box._down(pos, np.empty(((rows+1)//2, WIDTH//16, 2, 2, 2, 2, 2), np.float32))
                raw[mask] = lines.transpose(0, 2, 1, 3, 5, 4, 6).reshape(-1, WIDTH)[:rows]
            same(f"shard {sender} {suffix} {n}", (raw * np.float32(scale*128)).astype(HALF), own)
            merged += raw
        first.select()
        projected = (merged * np.float32(scale*128)).astype(HALF)
        out, state = first.room(projected), first.room(before)
        first.norm.door("sandwich", **norm, width=WIDTH, hidden=out, past=state, post=first.post, next=first.next)()
        single = first.room(np.full_like(before, np.nan))
        first.mul.door("tall_plain", rows=n, width=width, columns=WIDTH, scale=scale, **full,
                       input=first.room(x), output=single)()
        first.card.wait()
        want, after, plain = out.get(), state.get(), single.get()
        assert np.isfinite(want).all() and np.isfinite(after).all()
        for i, r in enumerate(ranks):
            r.select()
            same(f"hidden {i} {suffix} {n}", outputs[i].get(), want)
            check_following(r, plans[i], outputs[i])
            same(f"residual {i} {suffix} {n}", past[i].get(), np.where((owner == i)[:, None], after, before))
        if profile and n == 4096:
            spreads = [r.links.door("spread", **r.fields, **destinations(outputs, i),
                                    first=0, rows=n, local=outputs[i]) for i, r in enumerate(ranks)]
            measure(ranks, suffix+" deal", deals, 0)
            measure(ranks, suffix+" own", owns, 2)
            measure(ranks, suffix+" spread", spreads, 2)
            measure(ranks, suffix+" pair", [lambda a=a, b=b: (a(), b()) for a, b in zip(deals, owns, strict=True)], 2)
        for r in ranks:
            r.release()
        exact = expected64[start:start+n]
        # Per-product FP32 truncation bound from beside.tall, plus one
        # final half rounding. Check every row against the unsplit weights.
        def rms(a):
            return np.sqrt(np.mean(np.square(a, dtype=np.float64)))
        unit = rms(exact)
        bound = width // 4 * 2.0**-23 + 2.0**-11
        error = rms(projected[:, cols] - exact) / unit
        ref = rms(plain[:, cols] - exact) / unit
        assert error <= bound and ref <= bound, (suffix, n, error, ref, bound)
        assert rms(plain.astype(np.float32) - projected) <= 2 * bound * unit
        largest = max(largest, error)
        return want, after

    for n in counts:
        result = run(0, n)
        if n == 4096 and not profile:
            for start, size in ((0, 129), (129, 3967)):
                for whole, cut in zip(result, run(start, size), strict=True):
                    same("cut", cut, whole[start:start+size])
    print(cards, suffix, counts, len(cols), "columns, max relative RMS vs FP64", largest, "all ranks exact", flush=True)
    for r, w in [(first, full), *zip(ranks, parts, strict=True)]:
        r.select()
        for room in w.values():
            room.free()


def draft(directory, ranks):
    name = "dflash2.fc.weight"
    first = ranks[0]
    cards = len(ranks)
    weights = [matrix(r, r.path, name) for r in ranks]
    first.select()
    reference = Kind(first.card, directory, "draft")
    for n in EDGES:
        cut = max(0, n - 2048)
        size = n - cut
        source = np.random.default_rng(n).standard_normal((n, 5, WIDTH), dtype=np.float32).astype(HALF)
        blank = np.full((size, WIDTH), np.nan, HALF)
        first.select()
        want = first.room(blank)
        scale = first.tensors[name]["global_scale"]
        reference.door("features", rows=size, scale=scale, taps=first.room(source[cut:]),
                       **weights[0], output=want)()
        first.card.wait()
        expected = want.get()
        assert np.isfinite(expected).all()
        outputs = []
        owners = np.arange(n) // 128 % cards
        for i, r in enumerate(ranks):
            r.select()
            taps = r.room(np.full_like(source, np.nan))
            part = np.where((owners == i)[:, None, None], source, HALF.type(np.nan))
            for k in range(5):
                r.links.door("tap", rank=i, cards=cards, rows=n, tap=k, input=r.room(part[:, k]), taps=taps)()
            r.card.wait()
            same("tap", taps.get(), part)
            output = r.room(blank)
            r.links.door("features", rank=i, cards=cards, rows=size, first=cut, scale=scale,
                         taps=taps.at+cut*5*WIDTH*2, **weights[i], output=output)()
            r.card.wait()
            same(f"project at {n} rows rank {i}", output.get(), np.where((owners[cut:] == i)[:, None], expected, blank))
            outputs.append(output)
        together(ranks, [r.links.door("spread", **r.fields, **destinations(outputs, i),
                                     first=cut, rows=size, local=outputs[i]) for i, r in enumerate(ranks)])
        pick = []
        for i, r in enumerate(ranks):
            r.select()
            same("projected window", outputs[i].get(), expected)
            pick.append(r.room(source[-1, 4] if owners[-1] == i else blank[0]))
        together(ranks, [r.links.door("spread", **r.fields, **destinations(pick, i),
                                     first=n-1, rows=1, local=pick[i]) for i, r in enumerate(ranks)])
        for i, r in enumerate(ranks):
            r.select()
            same("last residual", pick[i].get(), source[-1, 4])
            r.release()
    for r, w in zip(ranks, weights, strict=True):
        r.select()
        for room in w.values():
            room.free()
    print(cards, "taps, retained features and one picked residual exact for", EDGES, flush=True)


def missing(ranks):
    blank = np.zeros((81, WIDTH), HALF)
    outputs = []
    for r in ranks:
        r.select()
        outputs.append(r.room(blank))
    r = ranks[0]
    r.select()
    own = r.links.door("own", **r.fields, **NO_NEXT, **destinations(outputs, 0), rows=81, factor=1.,
                       hidden=outputs[0], past=r.room(blank), post=r.post, next=r.next, next_gemma=0,
                       post_eps=1e-8, next_eps=1e-5)
    start = time.monotonic()
    own()
    own()  # sticky fault must prevent a second wait
    r.card.wait()
    elapsed = time.monotonic() - start
    header = r.box._down(r.box.at, np.empty(4, np.uint32))
    assert header[0] == 5 and header[2] == r.generation, header
    assert .09 < elapsed < .2, elapsed
    print(len(ranks), "missing rank 1, two calls", round(1000*elapsed, 3), "ms, fault", header[0])


if __name__ == "__main__":
    directory, source = map(Path, sys.argv[1:3])
    cards = open_group(directory, source)
    for card in cards:
        card.fields["stride"] = 4096 // len(cards) * WIDTH * 4
    profile = sys.argv[3:] == ["--profile"]
    all_columns = sys.argv[3:] == ["--all-columns"]
    counts = (4096,) if profile else EDGES if all_columns else tuple(map(int, sys.argv[3:])) or EDGES
    for layer, width in (("self_attn.o", 4096), ("mlp.down", 19968)):
        if layer == "mlp.down":
            rounding(cards)  # one publication switches the next data bank
        projection(cards, source, layer, width, counts, profile, all_columns)
    if not profile:
        draft(directory, cards)
        missing(cards)
