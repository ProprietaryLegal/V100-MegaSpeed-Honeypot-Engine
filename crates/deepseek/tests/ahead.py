# SPDX-License-Identifier: Apache-2.0
"""ahead.py LIB CAPTURES PANELS ROUTES [--twelve] [--spoil]

Layer 14 prefetches 15 during the products of a real dialogue. A write
then changes layer 15's directory. Compare both reads with the direct
kernel and check that changing a prefetched W2 value is detected.
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mapped import Card, Host, Kind, Room, equal


def main() -> None:
    lib, data, panels, routes, *opts = sys.argv[1:]
    twelve = opts[:1] == ["--twelve"]
    if twelve:
        opts.pop(0)
    assert opts in ([], ["--spoil"])
    card = Card(0)
    experts = Kind(card, Path(lib), "experts")
    print(card.name, "layers 14 and 15", flush=True)
    assert "experts_ahead_read" in experts.forms, "no layer-ahead door"
    with np.load(Path(data) / "layer15.npz") as capture:
        states, write = capture["hidden"], capture["ids"]
    header, *docs = (Path(routes) / "routes.docs").read_text().splitlines()
    start = next(int(a) for a, b, split, kind in map(str.split, docs)
                 if split == "judge" and kind == "dialogue" and int(b) - int(a) == 4000)
    book = np.memmap(Path(routes) / "routes.ids", "<u2", "r", shape=(40, int(header.split()[0]), 6))
    priority = Path(__file__).resolve().parents[1] / "src/priority.bin"
    rank = np.fromfile(priority, "<u2").reshape(40, 384)
    # At 512K and eight pieces the first board's limiting layer has
    # 269 residents. The two banks share the size of that complement.
    width, count = (12, 372) if twelve else (115, 269)
    if twelve:
        # The six rows of a separate c1 opinion displace expert 383,
        # whose quarter the dialogue will need again.
        write = book[15, 102288:102294].astype(np.int32)
    print(count, "residents", width, "places per bank", flush=True)
    layers = (14, 15)
    directories = {}
    for i in layers:
        hot = np.flatnonzero(rank[i] < count)
        where = np.full(384, -1, np.int32)
        where[hot] = np.arange(count)
        directories[i] = Room(card, where)

    def zeros(*shape: int, dtype: type = np.float16) -> Room:
        return Room(card, np.zeros(shape, dtype))

    tables = zeros(2, 640, dtype=np.int32)
    pool = zeros(2, width, 4_700_160, dtype=np.uint8)
    cache = zeros(count, 4_700_160, dtype=np.uint8)
    status = zeros(1, dtype=np.uint32)
    history = zeros(384, dtype=np.uint32)
    lengths = (877, 1536, 1535, 52)
    assert sum(lengths) == 4000
    # Reserve the whole device footprint at startup. The two mapped
    # host panels may take longer to read than another job's lifetime.
    nmax = max(lengths)
    fields = dict(hidden=zeros(nmax, 5120), plan=zeros(1153, 4, dtype=np.uint32),
                  order=zeros(nmax, 6, dtype=np.uint16), mid=zeros(nmax*6, 576),
                  output=zeros(nmax*6, 5120))
    hosts = {i: Host(card, Path(panels) / f"layer{i}.bin") for i in layers}
    for layer in layers:
        host = hosts[layer]
        position = directories[layer]
        initial = position.get()
        hot = np.flatnonzero(initial >= 0)
        cache.put(np.concatenate([v[hot].ravel() for v in host.views.values()]))
        history.put(np.zeros(384, np.uint32))
        picks = book[layer, start:start+sum(lengths)].astype(np.int32)
        ids = Room(card, picks)
        common = dict(status=status, slots=count, places=position, cache=cache, history=history)
        if layer == 15:
            # A real recorded six-row round changes both the hot and cold sets.
            turn = Room(card, write)
            moves = zeros(385, 4, dtype=np.uint32)
            experts.door("keep", ids=turn, rows=6, moves=moves, **common, **host.fields)()
            card.wait()
            assert status.get()[0] == 0
            now = position.get()
            became_cold = np.flatnonzero((initial >= 0) & (now < 0))
            assert np.intersect1d(became_cold, picks).size
            if twelve:
                assert became_cold.tolist() == [383]
            print("writer displaced", len(became_cold), flush=True)
            if opts:
                unchanged = np.flatnonzero((initial < 0) & (now < 0))
                victim = int(np.intersect1d(picks[:lengths[0]], unchanged)[0])
                slot = int(tables.get()[1, 1 + victim])
                assert 0 <= slot < width
                plane = host.views["down"][victim]
                at = pool.at + width * (4_700_160 + 3_133_440) + slot * plane.size
                pool._up(at, plane ^ 0x88)
        baseline = position.get()
        scores = history.get().astype(np.int64)
        offset = 0
        for index, n in enumerate(lengths):
            take = np.arange(offset, offset+n) % len(states)
            fields["hidden"]._up(fields["hidden"].at, states[take])
            at = ids.at + offset * 24
            f = host.fields
            experts.door("flash_read", rows=n, status=status, ids=at, **fields, gate=f["up"],
                         gate_scale=f["up_scale"], down=f["down"], down_scale=f["down_scale"])()
            card.wait()
            assert status.get()[0] == 0
            expected = fields["output"].get()[:n*6]
            assert np.isfinite(expected).all() and np.any(expected)
            for name in ("mid", "output"):
                fields[name].put(np.full(fields[name].shape, np.nan, np.float16))
            next_layer = layer + 1
            experts.door("ahead_read", layer=layer, rows=n, ids=at, index=index, pieces=len(lengths),
                         group_rows=len(picks), group_ids=ids, source=f["up"], width=width,
                         tables=tables, pool=pool, future_places=directories.get(next_layer),
                         future=hosts[next_layer].fields["up"] if next_layer in hosts else None,
                         **common, **fields)()
            card.wait()
            assert status.get()[0] == 0
            result = fields["output"].get()
            equal(f"layer {layer} piece {index}", result[:n*6], expected)
            assert np.isnan(result[n*6:]).all(), "wrote past this piece"
            if index + 1 < len(lengths):
                equal("slots stable through group", position.get(), baseline)
            offset += n
        for row in picks:
            scores = scores * 1021 // 1024
            scores[row] += 65536
        equal("all pieces counted exactly once", history.get(), scores.astype(np.uint32))
        actual = position.get()
        kept = np.flatnonzero(actual >= 0)
        equal("slots", np.sort(actual[kept]), np.arange(count, dtype=np.int32))
        by_slot = kept[actual[kept].argsort()]
        cursor = cache.at
        for plane in host.views.values():
            for batch in np.array_split(by_slot, 8):
                want = plane[batch]
                equal("cache plane", cache._down(cursor, np.empty_like(want)), want)
                cursor += want.size
        if layer == 14:
            tag = tables.get()[1]
            assert tag[0] == 16
            away = np.flatnonzero(directories[15].get() < 0)
            equal("next layer staged", np.sort(tag[1+away]), np.arange(width, dtype=np.int32))
            staged = away[tag[1+away].argsort()]
            cursor = pool.at + width * 4_700_160
            for plane in hosts[15].views.values():
                want = plane[staged]
                equal("next plane", pool._down(cursor, np.empty_like(want)), want)
                cursor += want.size
        print("matched layer", layer, "all", len(picks), "rows", flush=True)
        ids.free()


if __name__ == "__main__":
    main()
