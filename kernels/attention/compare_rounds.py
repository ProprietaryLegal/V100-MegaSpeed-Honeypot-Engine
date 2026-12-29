# SPDX-License-Identifier: Apache-2.0
"""Compare recorded Muse rounds with the two libraries built before the change.

PYTHONPATH=kernels/test python3 kernels/attention/compare_rounds.py OLD NEW [--small]
On one V100, add --time for alternating laps. Omit NEW for the initial timings.
"""
from __future__ import annotations

import argparse
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from statistics import median

import numpy as np

from beside import HALF, NORM_EPS, SCORE_SCALE, WORD, angles, families, halves
from card import Card, Kind
from edges import Memory


@dataclass(frozen=True)
class Batch:
    counts: tuple[int, ...]
    before: tuple[int, ...]
    split: bool = False  # consecutive pieces of the same prompt

    @property
    def label(self) -> str:
        if len(set(self.counts)) == len(set(self.before)) == 1:
            return f"{len(self.counts)}x{self.counts[0]}@{self.before[0]}"
        return f"{self.counts}@{self.before}"


def cases(small: bool, timing: bool, sweep: bool = False) -> Iterator[Batch]:
    if timing:
        shapes = ((16, 1), (12, 2), (8, 2), (2, 4), (3, 3), (4, 4),
                  (8, 3), (16, 2), (8, 8), (1, 8), (2, 1), (4, 8), (16, 4))
        for history in ((1000,) if small else (1000, 4000, 30000)):
            for chats, rows in shapes:
                yield Batch((rows,) * chats, (history,) * chats)
            if history == 30000 and sweep:
                for chats in range(1, 17):
                    for rows in (1, 2):
                        if (chats, rows) not in shapes:
                            yield Batch((rows,) * chats, (history,) * chats)
        for rows in (1, 2):
            yield Batch((rows,) * 16, (30000,) + (200,) * 15)
        yield Batch((8,) + (1,) * 15, (30000,) + (200,) * 15)
        yield Batch((1,) * 15 + (8,), (200,) * 15 + (30000,))
        return

    yield Batch((1, 3, 0, 8, 2), (32, 15, 0, 2050, 1279))
    yield Batch((1, 8, 0, 0, 0, 2, 3), (31, 2050, 0, 0, 0, 1279, 2047))
    yield Batch((0,) * 31 + (2, 0, 1, 7) + (0,) * 29, (32,) * 64)
    yield Batch((1,), (0,))
    yield Batch((8,) * 8, (2041,) * 8)
    yield Batch((1,) * 16, (1, 15, 16, 17, 31, 32, 33, 63, 1279, 1280, 1281, 2047, 2048, 2049, 4096, 69999))
    if small:
        return
    borders = (0, 1, 15, 16, 17, 31, 32, 33, 1279, 1280, 1281, 2047, 2048, 2049, 2111, 2112, 2560, 4000, 5119)
    for chats in range(1, 17):
        for rows in range(1, 9):
            counts = (rows,) * chats if rows * chats <= 64 else (rows,) + (1,) * (chats - 1)
            yield Batch(counts, tuple(borders[(chats * rows + i) % len(borders)] for i in range(chats)))
    yield Batch((2,) * 16, (30000,) + (200,) * 15)
    yield Batch((8, 0, 5, 2, 1, 0), (69992, 0, 3, 2047, 0, 0))
    for at in range(16):
        yield Batch((1,) * at + (8,) + (1,) * (15 - at), (200,) * at + (30000,) + (200,) * (15 - at))
    yield Batch((8,) * 8, tuple(range(2032, 2096, 8)), True)
    yield Batch((1,) * 64, (31,) * 64)


def inputs(m: Memory, batch: Batch, window: bool, heads: int) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    counts, before = batch.counts, np.array(batch.before, WORD)
    rows, chats, kv = sum(counts), len(counts), 2 if heads == 32 else 1
    lengths = before + np.array(counts, WORD)
    reach = int(max(lengths))
    pages = (reach + 15) // 16
    # The new rows may overwrite expired pages, including a page immediately before the window.
    kept = (2048 + rows + 30) // 16 if window else pages
    rng = np.random.default_rng(71)
    whose = rng.permutation(chats + 2)[:chats].astype(WORD)
    sizes = np.minimum((lengths + 15) // 16, kept)
    pool = rng.permutation(max(sizes) if batch.split else sum(sizes))
    table = np.full((chats + 2, pages), -1, WORD)
    start = 0
    for line, size, length in zip(whose, sizes, lengths):
        if size:
            used = (length + 15) // 16
            table[line, :used] = pool[start + np.arange(used) % size]
            if not batch.split:
                start += size
    trees, positions, places = [], [], []
    for chat, count in enumerate(counts):
        if count:
            family = list(families(count))[0 if batch.split or chat % 2 == 0 else -1][1]
            trees.append(family)
            positions.append(before[chat] + (family >> 8))
            at = np.arange(before[chat], lengths[chat])
            slots = table[whose[chat], at // 16] * 16 + at % 16
            if chat % 3 == 1 and count >= 3 and not batch.split:
                slots[2] = -1
            places.append(slots)
    size = pool.size * 16
    common: dict[str, object] = dict(
        rows=rows, chats=chats, tables=chats + 2, heads=heads, slots=size, pages=pages,
        eps=NORM_EPS, scale=SCORE_SCALE, starts=m.put(np.cumsum((0,) + counts, dtype=WORD)),
        length=m.put(lengths), whose=m.put(whose), table=m.put(table),
        places=m.put(np.concatenate(places).astype(WORD)), family=m.put(np.concatenate(trees)),
        gate=m.put(halves(1, rows, heads, 128)), k=m.put(halves(2, rows, kv, 128)),
        v=m.put(halves(3, rows, kv, 128)))
    if window:
        common.update(reach=reach, positions=m.put(np.concatenate(positions)), angles=m.put(angles(reach)))
    initial = dict(q=halves(4, rows, heads, 128, scale=3), keys=halves(5, size, kv, 128),
                   values=halves(6, size, kv, 128))
    return common, initial


def compare(libs: list[Kind], batch: Batch, window: bool, heads: int, laps: int) -> int:
    rows = sum(batch.counts)
    linked = libs[0].name == "links"
    label = f"{libs[0].name} {heads} {'window' if window else 'all'} {batch.label}"
    with Memory(libs[0]) as m:
        common, initial = inputs(m, batch, window, heads)
        if linked:
            door = "attend"
            common.update(soon_width=0, soon_codes=None, soon_scales=None)
            if not window:
                common.update(reach=0, positions=None, angles=None)
        else:
            door = "rounds_window" if window else "rounds_all"
            common.update(kv_heads=2 if heads == 32 else 1)
        outputs, graphs = [], []
        for lib in libs:
            data = {name: m.put(x) for name, x in initial.items()}
            data["output"] = m.empty(HALF, rows, heads, 128)
            sums = m.empty(np.float32, rows, heads * 40 * 67 if linked else 85760)
            m.fill(sums)
            m.fill(data["output"])
            graphs.append(m.record(lib.door(door, sums=sums, **common, **data)))
            graphs[-1]()
            outputs.append(data)
        checked = 0
        for name, at in outputs[0].items():
            expected = m.get(at)
            if not np.isfinite(expected).all() or not expected.any():
                raise AssertionError(f"{label} uninformative reference {name}")
            if len(libs) == 2:
                got = m.get(outputs[1][name])
                if not np.array_equal(got.view(np.uint16), expected.view(np.uint16)):
                    raise AssertionError(f"{label} changed bytes in {name}")
                checked += expected.nbytes
        if laps:
            samples: list[list[float]] = [[] for _ in libs]
            for graph in graphs:
                for _ in range(8):
                    graph()
            for lap in range(laps):
                for i in (range(len(libs)) if lap % 2 == 0 else reversed(range(len(libs)))):
                    samples[i].append(m.card.microseconds(graphs[i], 52))
            times = " ".join(f"{median(run):.2f}" for run in samples)
            detail = " ".join(",".join(f"{us:.2f}" for us in run) for run in samples)
            print(f"{label} us {times} laps {detail}", flush=True)
        return checked


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old", type=Path)
    parser.add_argument("new", type=Path, nargs="?")
    parser.add_argument("--time", action="store_true")
    parser.add_argument("--small", action="store_true")
    parser.add_argument("--links-only", action="store_true")
    args = parser.parse_args()
    if not args.new and not args.time:
        parser.error("the byte comparison requires both builds")
    if args.new and args.old.samefile(args.new):
        parser.error("the builds must be distinct")
    card = Card(0)
    if args.time and "V100" not in card.name:
        parser.error("timings require a V100")
    print(card.name, args.old, args.new, flush=True)
    for name, widths in (("links", (8, 16)), ("attention", (8, 16, 32))):
        if args.links_only and name != "links":
            continue
        libs = [Kind(card, folder, name) for folder in (args.old, args.new) if folder]
        for heads in widths:
            for window in (False, True):
                count = checked = 0
                for batch in cases(args.small, args.time, name == "links" and heads == 8 and not window):
                    # Long reads heat the card during a lap. Keep every neighbouring pair for comparison.
                    laps = 25 if not window and min(batch.before) == 30000 else 5
                    checked += compare(libs, batch, window, heads, laps if args.time else 0)
                    count += 1
                if not count or (args.new and not checked):
                    raise AssertionError("inconclusive comparison")
                print(name, heads, window, count, "cases,", checked, "bytes compared", flush=True)


if __name__ == "__main__":
    main()
