# SPDX-License-Identifier: Apache-2.0
"""Exercise the expert pair on every prefix of the real routes."""
import argparse
import json
from pathlib import Path

import numpy as np

from doors import Card, Kind, Room, check, prefix


def shard(data: np.ndarray, key: str, cards: int, rank: int) -> np.ndarray:
    # W13 splits output panels. W2 splits groups of sixteen inputs
    # inside each panel. Both keep the lane order from the capture.
    if key in ("w13", "s13"):
        packed = data.reshape(256, 2, 16, 128, 32, -1)
    elif key in ("w2", "s2"):
        packed = data.reshape(256, 64, 32, 32, -1)
    else:
        raise ValueError(key)
    return np.split(packed, cards, axis=2)[rank].reshape(-1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "old", "new"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--time", action="store_true")
    parser.add_argument("--spoiled", action="store_true")
    args = parser.parse_args()
    card = Card(0)
    op = "experts_skinny"
    files = args.root / "capture"
    image = args.root / "cut/rank0.hpk"
    meta = files / (op + ".json")
    check(card, args.new, meta, image, args.spoiled)
    if args.spoiled:
        return
    desc = json.loads(meta.read_text())
    old, new = (Kind(card, directory, "experts") for directory in (args.old, args.new))
    weights = {k: np.memmap(image, np.uint8, "r", pos, (n,)) for k, (pos, n) in desc["weights"].items()}
    for cards in ([1] if args.time else [1, 2, 4]):
        for rank in range(cards):
            rooms = {k: Room(card, shard(v, k, cards, rank)) for k, v in weights.items()}
            try:
                compare(files, op, card, old, new, rooms, desc["buffers"], 512 // cards, args.time)
            finally:
                for room in rooms.values():
                    room.free()
            print(f"TP{cards} rank {rank} matches all eight prefixes and intermediate values", flush=True)


def compare(files: Path, op: str, card: Card, old: Kind, new: Kind, rooms: dict[str, Room],
            buffers: dict[str, tuple[str, int]], width: int, timed: bool) -> None:
    inputs = {}
    for key, (mode, size) in buffers.items():
        if mode == "in":
            inputs[key] = np.fromfile(files / f"{op}.{key}.in", np.uint8)
            rooms[key] = Room(card, inputs[key])
        else:
            if key == "middle":
                size = size * width // 512
            rooms[key] = Room(card, np.full(size, 0xff, np.uint8))
    choices = prefix(inputs, "experts_route", 8, 8)["choices"]
    for rows in range(1, 9):
        slots = rows * 8
        for key, data in [("ids", choices[:slots]), ("perm", np.arange(slots)), ("offsets", np.arange(slots+1))]:
            buf = inputs[key].copy().view(np.int32)
            buf[:len(data)] = data
            rooms[key].put(buf)
        calls = [kind.door("skinny", rows=rows, width=width, **rooms) for kind in (old, new)]
        calls[0]()
        card.wait()
        names = ["middle", "partial", "routed"]
        expected = {k: rooms[k].get() for k in names}
        for k in names:
            rooms[k].put(np.full_like(expected[k], 0xff))
        calls[1]()
        card.wait()
        for k in names:
            n = len(expected[k]) * rows // 8
            np.testing.assert_array_equal(rooms[k].get()[:n], expected[k][:n], err_msg=f"{k} x {rows}")
        if timed:
            print(rows, "old/new us", [[round(card.microseconds(fn, 64), 2) for fn in calls]
                                       for _ in range(3)], flush=True)


if __name__ == "__main__":
    main()
