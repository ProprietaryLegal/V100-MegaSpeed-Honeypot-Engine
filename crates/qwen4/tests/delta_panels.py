# SPDX-License-Identifier: Apache-2.0
"""Check every saved state and time old and new state libraries in neighbouring turns."""
import argparse
import json
from pathlib import Path

import numpy as np

from doors import Card, Kind, Room, check


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("image", "capture", "old", "new"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--time", action="store_true")
    args = parser.parse_args()
    op = "state_delta"
    meta = args.capture / (op + ".json")
    data = json.loads(meta.read_text())
    card = Card(0)
    check(card, args.new, meta, args.image, False)
    old, new = (Kind(card, directory, "state") for directory in (args.old, args.new))
    buffers = {k: Room(card, np.memmap(args.image, np.uint8, "r", offset, (size,)))
               for k, (offset, size) in data["weights"].items()}
    for k, (mode, size) in data["buffers"].items():
        content = np.fromfile(args.capture / f"{op}.{k}.in", np.uint8) if mode == "in" else np.full(size, 0xff, np.uint8)
        assert content.size == size
        buffers[k] = Room(card, content)
    for rows in range(1, 9):
        before, after = [kind.door("delta", rows=rows, keep=rows, **buffers) for kind in (old, new)]
        before()
        card.wait()
        expected = {k: buffers[k].get() for k in data["results"]}
        for k, a in expected.items():
            buffers[k].put(np.bitwise_not(a))
        after()
        card.wait()
        for k, a in expected.items():
            end = len(a) * rows // 8
            np.testing.assert_array_equal(buffers[k].get()[:end], a[:end], err_msg=f"{k} after {rows}")
        if args.time:
            print(rows, "old/new us", [[round(card.microseconds(fn, 64), 2) for fn in (before, after)]
                                       for _ in range(3)], flush=True)
    for room in buffers.values():
        room.free()
    print("all eight prefixes, histories, recurrent matrices and outputs match")


if __name__ == "__main__":
    main()
