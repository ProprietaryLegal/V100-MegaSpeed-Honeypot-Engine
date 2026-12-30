# SPDX-License-Identifier: Apache-2.0
"""ahead_time.py LIB CAPTURES PANELS ROUTES

Time exactly two successive layers of eight pieces on one V100. Each
iteration starts cold from the production ordering. The same 269 hot
quarters are given to both methods to isolate the transfer schedule.
"""
from __future__ import annotations

from pathlib import Path
from statistics import median
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mapped import Card, Host, Kind, Room, equal


def main() -> None:
    lib, data, panels, routes = sys.argv[1:]
    card = Card(0)
    assert "V100" in card.name
    experts = Kind(card, Path(lib), "experts")
    header, *docs = (Path(routes) / "routes.docs").read_text().splitlines()
    clips = [slice(int(a), int(b)) for a, b, split, _ in map(str.split, docs)
             if split == "judge" and int(b) - int(a) == 4000]
    assert len(clips) == 8
    ids = np.memmap(Path(routes) / "routes.ids", "<u2", "r", shape=(40, int(header.split()[0]), 6))
    priority = Path(__file__).resolve().parents[1] / "src/priority.bin"
    rank = np.fromfile(priority, "<u2").reshape(40, 384)
    layers = (14, 15)
    n, slots = 4000, 269
    width = 384 - slots
    print(card.name, layers, len(clips), "pieces", n, "rows", slots, "slots", flush=True)

    def zeros(*shape: int, dtype: type = np.float16) -> Room:
        return Room(card, np.zeros(shape, dtype))

    with np.load(Path(data) / "layer15.npz") as d:
        states = d["hidden"]
    host = {i: Host(card, Path(panels) / f"layer{i}.bin") for i in layers}
    group = {i: Room(card, np.concatenate([ids[i, rows] for rows in clips]).astype(np.int32)) for i in layers}
    status = zeros(1, dtype=np.uint32)
    tables = zeros(2, 640, dtype=np.int32)
    pool = zeros(2, width, 4_700_160, dtype=np.uint8)
    whole = zeros(384, 4_700_160, dtype=np.uint8)
    plan, order = zeros(1153, 4, dtype=np.uint32), zeros(n, 6, dtype=np.uint16)
    mid = zeros(n*6, 576)
    moves = zeros(385, 4, dtype=np.uint32)
    requested = zeros(384, dtype=np.uint32)
    hidden = Room(card, states[np.arange(n) % len(states)])
    base = {}
    weights = {}
    where = {}
    saved = {}
    history = {}
    for i in layers:
        chosen = np.flatnonzero(rank[i] < slots)
        base[i] = np.full(384, -1, np.int32)
        base[i][chosen] = np.arange(slots)
        weights[i] = np.concatenate([v[chosen].ravel() for v in host[i].views.values()])
        where[i] = Room(card, base[i])
        saved[i] = Room(card, weights[i])
        history[i] = zeros(384, dtype=np.uint32)

    def reset() -> None:
        for i in layers:
            where[i].put(base[i])
            history[i].put(np.zeros(384, np.uint32))
            saved[i].put(weights[i])
        tables.put(np.zeros(tables.shape, np.int32))

    # Keep separate outputs for all pieces. Compare all bytes once,
    # outside the timed section, before taking any measurements.
    outputs = [zeros(n*6, 5120) for _ in range(2 * len(clips))]
    methods = {}
    for name in ("serial", "ahead"):
        launches = []
        for i in layers:
            f = host[i].fields
            original = dict(gate=f["up"], gate_scale=f["up_scale"], down=f["down"], down_scale=f["down_scale"])
            common = dict(status=status, slots=slots, places=where[i], cache=saved[i])
            staged = {k: whole.at + v - f["up"] for k, v in f.items()}
            if name == "serial":
                launches.append(experts.door("gather_cold", status=status, slots=slots, places=where[i],
                                             rows=n*len(clips), ids=group[i], requested=requested, panel=whole, **original))
            for j in range(len(clips)):
                pos = (i - layers[0]) * len(clips) + j
                read = dict(rows=n, hidden=hidden, ids=group[i].at + j*n*24, plan=plan, order=order,
                            mid=mid, output=outputs[pos], **common)
                if name == "serial":
                    launches.append(experts.door("placed_read", gate=staged["up"], gate_scale=staged["up_scale"],
                                                 down=staged["down"], down_scale=staged["down_scale"], **read))
                else:
                    launches.append(experts.door("ahead_read", layer=i, index=j, pieces=len(clips),
                                                 history=history[i], group_rows=n*len(clips), group_ids=group[i],
                                                 source=f["up"], width=width, tables=tables, pool=pool,
                                                 future_places=where.get(i+1),
                                                 future=host[i+1].fields["up"] if i+1 in host else None, **read))
            if name == "serial":
                launches.append(experts.door("keep", rows=n*len(clips), ids=group[i], history=history[i],
                                             moves=moves, **common, **staged))
        methods[name] = launches

    def submit(name: str) -> None:
        for launch in methods[name]:
            launch()

    reset()
    submit("serial")
    card.wait()
    assert status.get()[0] == 0
    expected = [out.get() for out in outputs]
    dirs = {i: where[i].get() for i in layers}
    for out in outputs:
        out.put(np.full(out.shape, np.nan, np.float16))
    reset()
    submit("ahead")
    card.wait()
    assert status.get()[0] == 0
    for i, (out, wanted) in enumerate(zip(outputs, expected)):
        assert np.isfinite(wanted).all() and np.any(wanted)
        equal(f"piece {i}", out.get(), wanted)
    for i in layers:
        equal("final directory", where[i].get(), dirs[i])
    print(len(outputs), "products and both directories equal", flush=True)
    times = {name: [] for name in methods}
    for sample in range(5):
        for name in list(methods)[::1 if sample % 2 == 0 else -1]:
            reset()
            times[name].append(card.microseconds(lambda: submit(name), 1) / 1000)
            assert status.get()[0] == 0
    for name, ms in times.items():
        print(name, "ms", np.round(ms, 3), "median", round(median(ms), 3), flush=True)


if __name__ == "__main__":
    main()
