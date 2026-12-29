# SPDX-License-Identifier: Apache-2.0
"""Exercise indexed attention on the real projections, including ties across warps."""
import argparse
import json
from pathlib import Path

import numpy as np

from doors import Card, Kind, Room, check


def winners(scores: np.ndarray) -> np.ndarray:
    # Scores are descending and ties favour the earlier group. Attention
    # visits the selected groups in causal order.
    return np.sort(np.argsort(-scores, kind="stable")[:512]).astype(np.int32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "old", "new"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--time", action="store_true")
    parser.add_argument("--spoiled", action="store_true")
    args = parser.parse_args()
    card = Card(0)
    op = "attention_indexed"
    capture = args.root / "capture"
    image = args.root / "cut/rank0.hpk"
    path = capture / (op + ".json")
    info = json.loads(path.read_text())
    check(card, args.new, path, image, False)
    old, new = (Kind(card, d, "attention") for d in (args.old, args.new))
    rooms = {k: Room(card, np.memmap(image, np.uint8, "r", at, (size,)))
             for k, (at, size) in info["weights"].items()}
    for key, (mode, size) in info["buffers"].items():
        data = np.fromfile(capture / f"{op}.{key}.in", np.uint8) if mode in ("in", "inout") else np.full(size, 255, np.uint8)
        rooms[key] = Room(card, data)
    old.door("indexed", **info["args"], keep=8, **rooms)()
    card.wait()
    expected = {k: rooms[k].get() for k in ("output", "history", "scores", "chosen")}
    for key, (mode, size) in info["buffers"].items():
        if mode == "inout":
            rooms[key].put(np.fromfile(capture / f"{op}.{key}.in", np.uint8))
        if mode in ("out", "work"):
            rooms[key].put(np.full(size, 255, np.uint8))
    new.door("indexed", **info["args"], keep=8, **rooms)()
    card.wait()
    for key, value in expected.items():
        np.testing.assert_array_equal(rooms[key].get(), value, err_msg=key)
    source = rooms["table"].get().view(np.int32)[0]
    slots = 230400 + 16
    pages = slots // 16
    table = np.arange(pages, dtype=np.int32)[::-1].copy()
    for key, per_page, width in [("keys", 16, 512), ("values", 16, 512), ("index", 4, 128)]:
        # Repeat the captured eight positions. This puts many exact ties
        # on the boundary even when the selected groups span 14,400 pages.
        seen = rooms[key].get().view(np.float16).reshape(-1, per_page, width)[source, :per_page//2]
        rooms[key].free()
        rooms[key] = Room(card, np.tile(seen, (2 * pages, 1)).reshape(pages, per_page, width)[table])
    for key in ("table", "scores"):
        rooms[key].free()
    rooms["table"] = Room(card, table)
    rooms["scores"] = Room(card, np.empty((8, slots//4), np.float32))
    rooms["places"].put(np.full(8, -1, np.int32))
    for start in (1000, 2046, 2108, 60000, 230392):
        rooms["first"].put(np.array([start], np.int32))
        for rows in (1, 2, 4, 8):
            calls = [lib.door("indexed", rows=rows, keep=rows, slots=slots, pages=pages, **rooms) for lib in (old, new)]
            calls[0]()
            card.wait()
            y = rooms["output"].get()
            scores = rooms["scores"].get()
            rooms["output"].put(np.bitwise_not(y))
            rooms["chosen"].put(np.zeros(8*512, np.int32))
            calls[1]()
            card.wait()
            selected = rooms["chosen"].get().view(np.int32).reshape(8, 512)
            current = rooms["scores"].get()
            for row in range(rows):
                n = (start + row + 1) // 4
                if n > 512:
                    np.testing.assert_array_equal(current[row, :n].view(np.uint32), scores[row, :n].view(np.uint32))
                    expect = winners(scores[row, :n])
                    if args.spoiled:
                        expect[0] ^= 1
                    np.testing.assert_array_equal(selected[row], expect, err_msg=f"{start} row {row}")
            np.testing.assert_array_equal(rooms["output"].get()[:rows*8192], y[:rows*8192])
            if args.time and rows >= 4:
                print(start, rows, "old/new us", [[round(card.microseconds(f, 32), 2) for f in calls]
                                                   for _ in range(3)], flush=True)
    if args.spoiled:
        raise RuntimeError("missed wrong selected group")
    for room in rooms.values():
        room.free()
    print("all five histories match stable selection and the original outputs")


if __name__ == "__main__":
    main()
