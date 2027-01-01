# SPDX-License-Identifier: Apache-2.0
"""prefetch.py LIB CAPTURES LAYER PANEL ROUTES [--times]

Run one recorded round's states against the public V-4 dialogue's actual
routes. Compare a read with concurrent transfers and the two-step read
against the unmodified twelve-card kernel. Time cold reads on Volta only.
"""
from __future__ import annotations

from pathlib import Path
import statistics
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mapped import Card, Host, Kind, QUARTER, Room, equal, records


def split(picks: np.ndarray, places: np.ndarray, link: int) -> np.ndarray:
    """Every feasible cut, cheapest finish first. Break ties toward fewer CPU jobs."""
    counts = np.bincount(picks.ravel(), minlength=384)
    missing = sorted((int(counts[e]), e) for e in range(384) if counts[e] and places[e] < 0)
    allowed = [(n, e) for n, e in missing if n <= 64]
    # Measured worker microseconds at 1, 4, 16 and 64 rows. Interpolate
    # in 48ths of a microsecond so a close decision is exact.
    cost = np.interp([n for n, _ in allowed], [1, 4, 16, 64], [393, 463, 1375, 5249])
    times = np.cumsum(np.r_[0, np.rint(cost * 48)]).astype(np.int64)
    best = min((max(t, (len(missing) - k) * link * 48), k) for k, t in enumerate(times))[1]
    mask = np.zeros(386, np.uint32)
    for _, e in allowed[:best]:
        mask[e] = 1
    return mask


def keep_for_card(picks: np.ndarray, places: np.ndarray, scores: np.ndarray,
                  mask: np.ndarray) -> np.ndarray:
    """Save the most card tiles, then prefer frequent and already resident experts."""
    tall = 32 if len(picks) < 1536 else 40
    visits = np.bincount(picks.ravel(), minlength=384)
    tiles = (visits + tall - 1) // tall
    tiles[mask[:384] != 0] = 0
    resident = places >= 0
    order = np.lexsort((np.arange(384), ~resident, -scores.astype(np.int64), ~resident - tiles))
    remain = np.zeros(384, bool)
    remain[order[:resident.sum()]] = True
    after = places.copy()
    after[remain & ~resident] = places[resident & ~remain]
    after[~remain] = -1
    return after


def main() -> None:
    lib, data, layer, path, routes, *options = sys.argv[1:]
    assert options in ([], ["--times"])
    card = Card(0)
    experts = Kind(card, Path(lib), "experts")
    print(card.name, "layer", layer, flush=True)
    if options:
        assert "V100" in card.name
    header, *docs = (Path(routes) / "routes.docs").read_text().splitlines()
    first = next(int(a) for a, b, split, kind in map(str.split, docs)
                 if split == "judge" and kind == "dialogue" and int(b) - int(a) == 4000)
    ids = np.memmap(Path(routes) / "routes.ids", "<u2", "r", shape=(40, int(header.split()[0]), 6))
    picks = ids[int(layer), first:first+4000].astype(np.int32)
    with np.load(Path(data) / f"layer{layer}.npz") as d:
        states = d["hidden"]
    priority = Path(__file__).resolve().parents[1] / "src/priority.bin"
    rank = np.fromfile(priority, "<u2").reshape(40, 384)[int(layer)]
    places, left = divmod(5848 if int(layer) < 20 else 5092, 20)
    hot = np.flatnonzero(rank < places + (int(layer) % 20 < left))
    # The layer's places lie anywhere in the pool. Seven belong to other layers.
    directory, count = np.full(384, -1, np.int32), len(hot) + 7
    directory[hot] = np.random.default_rng(int(layer)).permutation(count)[: len(hot)]
    panel = Host(card, Path(path))
    cache = np.full((count, QUARTER), 0xa5, np.uint8)
    cache[directory[hot]] = records(panel, hot)
    slots = dict(slots=count, places=Room(card, directory), cache=Room(card, cache))

    def zeros(*shape: int, dtype: type = np.float16) -> Room:
        return Room(card, np.zeros(shape, dtype))

    status, history = zeros(1, dtype=np.uint32), zeros(384, dtype=np.uint32)
    moves = zeros(385, 4, dtype=np.uint32)
    times_us = Room(card, np.array([393, 463, 1375, 5249], np.uint32))
    rails = zeros(4, dtype=np.uint32)
    selected = zeros(386, dtype=np.uint32)
    copied = zeros(16 * QUARTER, dtype=np.uint8)
    clock = zeros(1, dtype=np.uint64)
    for lane in range(4):
        experts.door("time_read", rank=lane, source=panel.fields["up"], ticks=clock,
                     copy=copied, times=rails)()
    card.wait()
    assert np.all(rails.get() > 0)
    equal("timed transfer", copied.get(), panel.raw[:copied.bytes])
    copied.free()
    for n in (7, 50, 300, 512, 515, 767, 877, 900, 970, 1500, 1535, 1536, 4000):
        leaves = dict(ids=Room(card, picks[:n]), hidden=Room(card, states[np.arange(n) % len(states)]),
                      plan=zeros(1153, 4, dtype=np.uint32), order=zeros(n, 6, dtype=np.uint16),
                      mid=zeros(n*6, 576), output=zeros(n*6, 5120))
        read = dict(status=status, rows=n, **leaves, gate=panel.fields["up"],
                    gate_scale=panel.fields["up_scale"], down=panel.fields["down"],
                    down_scale=panel.fields["down_scale"])
        experts.door("flash_read", status=status, rows=n, **leaves, gate=panel.resident["up"],
                     gate_scale=panel.resident["up_scale"], down=panel.resident["down"],
                     down_scale=panel.resident["down_scale"])()
        card.wait()
        assert status.get()[0] == 0
        reference = leaves["output"].get()
        assert np.isfinite(reference).all() and np.any(reference)
        keep = experts.door("keep", status=status, rows=n, ids=leaves["ids"], moves=moves,
                            history=history, **slots, **panel.fields)
        use = experts.door("placed_read", **slots, **read)

        def serial() -> None:
            keep()
            use()

        def reset() -> None:
            slots["places"].put(directory)
            slots["cache"].put(cache)
            history.put(np.zeros(384, np.uint32))
            # A missing tile in either multiply must be visible.
            for name in ("mid", "output"):
                leaves[name].put(np.full(leaves[name].shape, np.nan, np.float16))

        reset()
        serial()
        card.wait()
        assert status.get()[0] == 0
        equal(f"serial {n}", leaves["output"].get(), reference)
        expected = slots["places"].get()
        scores = history.get()
        equal("serial ranking", expected, keep_for_card(picks[:n], directory, scores, np.zeros(384)))
        changes = int(np.sum((directory < 0) & (expected >= 0)))
        together = experts.door("prefetch_read", history=history, selected=None, **slots, **read)
        reset()
        together()
        card.wait()
        assert status.get()[0] == 0
        equal(f"overlapped {n}", leaves["output"].get(), reference)
        equal("history", history.get(), scores)
        equal("directory", slots["places"].get(), expected)
        stay = np.flatnonzero(expected >= 0)
        assert len(stay) == len(hot) and set(expected[stay]) == set(directory[hot])
        want = np.full_like(cache, 0xa5)
        want[expected[stay]] = records(panel, stay)
        equal("every byte of the pool", slots["cache"].get(), want)
        print("matched", n, "rows", len(hot), "slots", changes, "transfers", flush=True)
        for link in (709, 1000):
            reset()
            rails.put(np.array([709, 709, link, 709], np.uint32))
            selected.put(np.full(386, 0xffffffff, np.uint32))
            experts.door("split_read", rows=n, ids=leaves["ids"], places=slots["places"],
                         status=status, processor=times_us, links=rails, selected=selected)()
            experts.door("prefetch_read", history=history, selected=selected, **slots, **read)()
            card.wait()
            mask = split(picks[:n], directory, link)
            equal("least time", selected.get(), mask)
            target = reference.copy()
            omitted = mask[picks[:n].ravel()] != 0
            target[omitted] = 0
            equal("no omitted product or stale sum", leaves["output"].get(), target)
            equal("all visits", history.get(), scores)
            after = keep_for_card(picks[:n], directory, scores, mask)
            equal("keeper's choices", slots["places"].get(), after)
            assert np.all(after[mask[:384] != 0] == -1)
            incoming = np.flatnonzero((after >= 0) & (directory < 0))
            for e, want in zip(incoming, records(panel, incoming)):
                equal(f"expert {e}", slots["cache"]._down(slots["cache"].at + int(after[e]) * want.nbytes, np.empty_like(want)), want)
            assert status.get()[0] == 0
            print(n, link, mask.sum(), "experts", omitted.sum(), "omitted routes",
                  len(incoming), "transfers", target.size, "halves checked", flush=True)
        if options:
            times = {serial: [], together: []}
            for i in range(5):
                for method in list(times)[::1 if i % 2 == 0 else -1]:
                    reset()
                    times[method].append(card.microseconds(method, 1) / 1000)
                    assert status.get()[0] == 0
            for tag, values in zip(("serial", "overlap"), times.values()):
                print(tag, n, "ms", np.round(values, 3), "median", round(statistics.median(values), 3), flush=True)
        if n in (7, 1536):
            reset()
            together()
            card.wait()
            assert status.get()[0] == 0
            # The two strips and the mover still launch on rejection. Seed
            # their lists from the real pass, keeping every address valid.
            plan = leaves["plan"].get()
            tiles = plan[1:1+int(plan[0, 0])]
            hit = next(i for i, tile in enumerate(tiles) if expected[tile[0]] >= 0)
            other = (hit + 1) % len(tiles)
            assert other != hit
            prior = moves.get()
            assert prior[0, 0] > 0
            resident, rest = len(prior), len(prior) + len(plan)
            pending = np.zeros(leaves["output"].shape, np.float16).view(np.uint32).reshape(-1, 4)
            pending[:resident] = prior
            pending[[resident, rest], 0] = 1
            pending[resident+1] = tiles[hit]
            pending[resident+1, 0] = expected[tiles[hit, 0]]
            pending[rest+1] = tiles[other]
            leaves["output"].put(pending)
            leaves["mid"].put(np.zeros(leaves["mid"].shape, np.float16))
            bad = picks[:n].copy()
            bad[-1, -1] = -1
            leaves["ids"].put(bad)
            together()
            card.wait()
            assert status.get()[0] == 27  # withdraw rejects the pick first
            remaining = leaves["output"].get().view(np.uint32).reshape(-1, 4)[[0, resident, rest], 0]
            assert not remaining.any(), ("moves, resident, rest", remaining)
            assert not leaves["plan"].get()[0, 0]
            assert not leaves["mid"].get().any()
            equal("rejected history", history.get(), scores)
            equal("rejected directory", slots["places"].get(), expected)
            print("rejected", n, "rows, no moves or gate tiles ran", flush=True)
            status.put(np.zeros(1, np.uint32))
        for item in leaves.values():
            item.free()


if __name__ == "__main__":
    main()
