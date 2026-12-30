# SPDX-License-Identifier: Apache-2.0
"""sweep.py LIB CAPTURES LAYER PANEL [--spoil]

One layer of two to eight pieces. Check every staged byte, compare the
products against reading the pack directly and check the final residents.
--spoil changes W2 values in one fetched quarter before it is used.
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mapped import Card, Host, Kind, Room, equal


def main() -> None:
    lib, data, layer, path, *options = sys.argv[1:]
    assert options in ([], ["--spoil"])
    card = Card(0)
    experts = Kind(card, Path(lib), "experts")
    print(card.name, "layer", layer, flush=True)
    host = Host(card, Path(path))
    with np.load(Path(data) / f"layer{layer}.npz") as d:
        states, choices, hot = d["hidden"], d["ids"], d["chosen"][::-2]
    places = np.full(384, -1, np.int32)
    places[hot] = np.arange(len(hot))
    cache = np.concatenate([plane[hot].ravel() for plane in host.views.values()])

    def zeros(*shape: int, dtype: type = np.float16) -> Room:
        return Room(card, np.zeros(shape, dtype))

    status = zeros(1, dtype=np.uint32)
    staged = zeros(len(host.raw), dtype=np.uint8)
    here = {k: staged.at + v - host.fields["up"] for k, v in host.fields.items()}
    requested = zeros(384, dtype=np.uint32)
    slots = dict(slots=len(hot), places=Room(card, places), cache=Room(card, cache))
    history = zeros(384, dtype=np.uint32)
    moves = zeros(385, 4, dtype=np.uint32)
    for lengths in ((7, 40), (4092,) * 8):
        # Repeat disjoint parts of the recorded round. An ID appearing
        # only in the last piece must be present before the first read.
        pieces = [np.resize(np.arange(i % 2, len(states), 2), n) for i, n in enumerate(lengths)]
        picks = choices[np.concatenate(pieces)]
        ids = Room(card, picks)
        was = slots["places"].get()
        need = (np.bincount(picks.ravel(), minlength=384) > 0) & (was < 0)
        assert need.any() and np.any(was[picks] >= 0)
        assert len(np.setdiff1d(np.flatnonzero(need), picks[:lengths[0]]))
        experts.door("gather_cold", status=status, rows=len(picks), ids=ids,
                     slots=len(hot), places=slots["places"], gate=host.fields["up"],
                     gate_scale=host.fields["up_scale"], down=host.fields["down"],
                     down_scale=host.fields["down_scale"], requested=requested, panel=staged)()
        card.wait()
        assert status.get()[0] == 0
        equal("missing from this group", requested.get(), need.astype(np.uint32))
        fetched = staged.get()
        for name, expected in host.views.items():
            start = here[name] - staged.at
            got = fetched[start:start+expected.size].reshape(expected.shape)
            equal(name, got[need], expected[need])
            # Everything else was cleared at the start of the group.
            for stripe in np.split(got, 16):
                offset = (stripe.ctypes.data - got.ctypes.data) // got.shape[1]
                assert not np.any(stripe[~need[offset:offset+len(stripe)]]), name
        del got, stripe, fetched
        if options:
            bad = int(np.flatnonzero(need)[0])
            plane = host.views["down"][bad]
            staged._up(here["down"] + bad * plane.size, plane ^ 0x88)

        # The large group checks the exact ID limit and the keeper's
        # history. The two different short pieces exercise the products.
        if len(pieces) == 2:
            offset = 0
            for take in pieces:
                n = len(take)
                read = dict(hidden=Room(card, states[take]), plan=zeros(1153, 4, dtype=np.uint32),
                            order=zeros(n, 6, dtype=np.uint16), mid=zeros(n*6, 576),
                            output=zeros(n*6, 5120))

                def product(f: dict[str, int], placed: bool) -> np.ndarray:
                    read["output"].put(np.zeros((n*6, 5120), np.float16))
                    experts.door("placed_read" if placed else "flash_read", status=status,
                                 rows=n, ids=ids.at + offset, **read, **(slots if placed else {}),
                                 gate=f["up"], gate_scale=f["up_scale"], down=f["down"],
                                 down_scale=f["down_scale"])()
                    card.wait()
                    assert status.get()[0] == 0
                    return read["output"].get()

                wanted = product(host.fields, False)
                assert np.isfinite(wanted).all() and np.any(wanted)
                equal(f"{n} rows", product(here, True), wanted)
                offset += n * 6 * 4
                for room in read.values():
                    room.free()
        equal("no early replacement", slots["places"].get(), was)
        scores = history.get().astype(np.int64)
        for row in picks:
            scores = scores * 1021 // 1024
            scores[row] += 65536
        experts.door("keep", status=status, rows=len(picks), ids=ids, history=history,
                     moves=moves, **slots, **here)()
        card.wait()
        assert status.get()[0] == 0
        equal("all pieces in order", history.get(), scores.astype(np.uint32))
        actual = slots["places"].get()
        chosen = np.flatnonzero(actual >= 0)
        equal("slots", np.sort(actual[chosen]), np.arange(len(hot), dtype=np.int32))
        by_slot = chosen[actual[chosen].argsort()]
        expect = np.concatenate([v[by_slot].ravel() for v in host.views.values()])
        equal("every byte after promotion", slots["cache"].get(), expect)
        print("matched", len(lengths), "pieces", len(picks), "rows", need.sum(), "fetches", flush=True)
        ids.free()
        if len(pieces) == 2:
            staged.put(np.zeros(len(host.raw), np.uint8))


if __name__ == "__main__":
    main()
