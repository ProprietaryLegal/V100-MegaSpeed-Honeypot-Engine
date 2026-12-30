# SPDX-License-Identifier: Apache-2.0
"""group_products.py LIB CAPTURES PANELS ROUTES LAYER [--case ...] [--next] [--times]

Compare the grouped door and every posted quarter to per-piece products
from the real packed layer. Use the recorded states and gains with the
public routing trace. Run once per layer to release all mapped panels.
"""
from __future__ import annotations

import argparse
import ctypes as C
from pathlib import Path
from statistics import median
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mapped import Card, Host, Kind, Room, equal

CASES = {
    "short": (256, 512),
    "ragged": (4092, 64, 515),
    "pair": (4000,) * 8,
    "full": (4092,) * 8 + (515,),
    "limit": (4092,) * 8 + (516,),
}
FAULTS = ("gate", "scale", "down", "gain", "order", "shared")
WIDTH = 5120
QUARTER = 4_700_160


def run(args: argparse.Namespace) -> None:
    card = Card(0)
    if args.times:
        assert "V100" in card.name and not args.spoil
    doors = Kind(card, args.lib, "experts")
    lengths = CASES[args.case]
    n, longest = sum(lengths), max(lengths)
    layer = args.layer
    print(card.name, "layer", layer, lengths, flush=True)
    with np.load(args.captures / "layer15.npz") as data:
        take = np.arange(n) % len(data["hidden"])
        x, w = data["hidden"][take], data["weights"][take]
    header, *docs = (args.routes / "routes.docs").read_text().splitlines()
    trace = np.memmap(args.routes / "routes.ids", "<u2", "r", shape=(40, int(header.split()[0]), 6))
    clips = [slice(int(a), int(b)) for a, b, split, _ in map(str.split, docs)
             if split == "judge" and int(b) - int(a) == 4000]
    assert len(clips) == 8
    picks = (np.concatenate([trace[layer, s] for s in clips]) if args.case == "pair"
             else trace[layer, :n]).astype(np.int32)
    assert picks.shape == (n, 6) and np.max(picks) < 384
    host = Host(card, args.panels / f"layer{layer}.bin")

    def zeros(*shape: int, dtype: type = np.float16) -> Room:
        return Room(card, np.zeros(shape, dtype))

    def good() -> None:
        card.wait()
        assert status.get()[0] == 0, "expert status"

    status = zeros(1, dtype=np.uint32)
    ids, gains, hidden = (Room(card, a) for a in (picks, w, x))
    shared = Room(card, np.roll(x[:longest], 1, axis=0))
    plan = zeros(5760, 4, dtype=np.int32)
    order = zeros(n, 6, dtype=np.uint32)
    mid = zeros(n * 6, 576)
    routes = zeros(longest * 6, WIDTH)
    joined = zeros(longest, WIDTH)
    cuts = list(zip(np.cumsum((0,) + lengths[:-1]).tolist(), lengths))
    # A separate full panel gives the old products no dependence on
    # a bank or a placement table, including at the nine-piece limit.
    panel = Room(card, host.raw)
    fields = {k: panel.at + v - host.fields["up"] for k, v in host.fields.items()}
    wanted = []
    for start, rows in cuts:
        doors.door("flash_read", status=status, rows=rows, hidden=hidden.at + start*10240,
                   ids=ids.at + start*24, gate=fields["up"], gate_scale=fields["up_scale"],
                   down=fields["down"], down_scale=fields["down_scale"], plan=plan, order=order,
                   mid=mid, output=routes)()
        doors.door("flash_join", rows=rows, routes=routes, gains=gains.at + start*24,
                   shared=shared, output=joined)()
        good()
        result = joined.get()[:rows].copy()
        assert np.isfinite(result).all() and np.any(result)
        wanted.append(result)
    panel.free()
    assert sum(a.size for a in wanted) == n * WIDTH
    print("reference", n*WIDTH, "halves", sum(np.count_nonzero(a) for a in wanted), "nonzero", flush=True)

    slots = 269
    width = 384 - slots
    ranks = np.fromfile(Path(__file__).resolve().parents[1] / "src/priority.bin", "<u2").reshape(40, 384)
    hot = np.flatnonzero(ranks[layer] < slots)
    initial = np.full(384, -1, np.int32)
    initial[hot] = np.arange(slots)
    assert np.any(initial[picks] < 0) and np.any(initial[picks] >= 0)
    cache = np.concatenate([v[hot].ravel() for v in host.views.values()])
    resident = Room(card, cache)
    places, history = Room(card, initial), zeros(384, dtype=np.uint32)
    tables = zeros(2, 640, dtype=np.int32)
    pool = zeros(2, width, QUARTER, dtype=np.uint8)
    band = zeros(n * 6, 256)
    packed = Room(card, x)
    stride = ((longest+3)//4) * 10240
    boxes = [zeros(256 + 6*stride, dtype=np.uint8) for _ in range(4)]
    common = dict(status=status, slots=slots, places=places, cache=resident, history=history,
                  layer=layer, width=width, source=host.fields["up"], tables=tables, pool=pool,
                  future_places=None, future=None, plan=plan, order=order, mid=mid)
    if args.next:
        assert layer == 14
        future = Host(card, args.panels / "layer15.bin")
        locations = np.full(384, -1, np.int32)
        locations[ranks[15] < slots] = np.arange(slots)
        missing = np.flatnonzero(locations < 0).astype(np.int32)
        common.update(future_places=Room(card, locations), future=future.fields["up"])
    posts = []
    for j, (start, rows) in enumerate(cuts):
        rank = j % 4
        posts.append(dict(rows=rows, rank=rank, cards=4, stride=stride, shared=shared, output=joined,
                          **{f"box{i}": box for i, box in enumerate(boxes)}))
    if args.spoil:
        if args.spoil in ("gate", "down", "scale"):
            field = {"gate": "up", "scale": "up_scale", "down": "down"}[args.spoil]
            expert = int(picks[initial[picks] >= 0][0])
            view = host.views[field]
            offset = (host.fields[field]-host.fields["up"])//384*slots + initial[expert].item()*view.shape[1]
            resident._up(resident.at+offset, view[expert] ^ (1 if field == "up_scale" else 0x88))
        elif args.spoil == "gain":
            gains.put(-w)
        elif args.spoil == "order":
            ids.put(picks[:, ::-1].copy())
        else:
            shared.put(-shared.get())

    product = doors.door("sweep", rows=n, hidden=packed, ids=ids, gains=gains, band=band, selected=None, **common)
    finish = [doors.door("sweep_post", routed=packed.at + start*10240, **post)
              for (start, _), post in zip(cuts, posts)]
    product()
    good()
    pulls = []
    if args.next:
        # A partial arrival cannot be accepted by a subsequent product.
        for start, rows in cuts:
            directory = tables.get()[1]
            assert directory[0] == -16 and directory[577] == start, "partial bank"
            pull = doors.door("sweep_pull", status=status, layer=15, source=future.fields["up"],
                              width=width, tables=tables, pool=pool, start=start, rows=rows, total=n)
            pulls.append(pull)
            pull()
            good()
        directory = tables.get()[1]
        assert directory[0] == 16 and directory[385] == width and directory[577] == n
        expected = np.full(384, -1, np.int32)
        expected[missing] = np.arange(width)
        equal("following locations", directory[1:385], expected)
        equal("following ids", directory[386:386+width], missing)
        start = pool.at + width * QUARTER
        for name, plane in future.views.items():
            want = plane[missing]
            equal("following " + name, pool._down(start, np.empty_like(want)), want)
            start += want.nbytes
        assert start == pool.at + pool.bytes
        print("next bank exact", width * QUARTER, "bytes", flush=True)
    for j, ((_, rows), post) in enumerate(zip(cuts, finish)):
        rank, part = j % 4, (rows+3)//4
        joined.put(np.full(joined.shape, np.nan, np.float16))
        for box in boxes:
            box._up(box.at+256, np.full(6*stride, 255, np.uint8))
        post()
        good()
        for to, box in enumerate(boxes):
            rows_here = min(part, rows-to*part)
            if to == rank:
                got = joined.get()[:rows_here]
            else:
                at = 256 + (3+rank-int(rank > to))*stride
                got = box.get()[at:at+rows_here*10240].view(np.float16).reshape(rows_here, WIDTH)
            equal(f"piece {j} quarter {to}", got, wanted[j][to*part:to*part+rows_here])
    print("exact", n*WIDTH, "posted halves", flush=True)
    # Check every route in the permutation, including numbers above 65535.
    equal("permutation", np.sort(order.get().ravel()), np.arange(n*6, dtype=np.uint32))
    if len(lengths) == 9:
        assert not args.times
        return
    after = (places.get(), history.get())
    cold = tables.get()
    cold[layer & 1, 0] = layer + 1
    old = []
    for j, ((start, rows), post) in enumerate(zip(cuts, posts)):
        old.extend([doors.door("ahead_read", rows=rows, hidden=hidden.at + start*10240, ids=ids.at + start*24,
                               index=j, pieces=len(cuts), group_rows=n, group_ids=ids,
                               output=routes, **common),
                    doors.door("flash_join_post", routes=routes, gains=gains.at + start*24, **post)])

    def restore() -> None:
        places.put(initial)
        history.put(np.zeros(384, np.uint32))
        tables.put(cold)
        resident.put(cache)

    def previous() -> None:
        for call in old:
            call()

    def together() -> None:
        for start, rows in cuts:
            card("cuMemcpyDtoDAsync_v2", C.c_uint64(packed.at + start*10240),
                 C.c_uint64(hidden.at + start*10240), C.c_size_t(rows*10240), card.queue)
        product()
        for post in finish:
            post()
        for pull in pulls:
            pull()

    restore()
    previous()
    good()
    equal("directory", places.get(), after[0])
    equal("history", history.get(), after[1])
    print("directory and history exact", flush=True)
    if args.times:
        samples: dict[str, list[float]] = {"previous": [], "together": []}
        for lap in range(5):
            for run_one in (previous, together)[::1 if lap % 2 == 0 else -1]:
                restore()
                ms = card.microseconds(run_one, 1) / 1000
                good()
                samples[run_one.__name__].append(ms)
        for name, values in samples.items():
            print(name, "ms", np.round(values, 3), "median per piece", median(values)/len(cuts), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for arg in ("lib", "captures", "panels", "routes"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("layer", type=int, choices=(14, 15))
    parser.add_argument("--case", choices=CASES, default="pair")
    parser.add_argument("--spoil", choices=FAULTS)
    parser.add_argument("--times", action="store_true")
    parser.add_argument("--next", action="store_true", help="also bring layer 15 during layer 14")
    run(parser.parse_args())
