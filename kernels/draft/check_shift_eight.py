# SPDX-License-Identifier: Apache-2.0
"""Move overlapping draft rows of the real Muse capture. Compare every byte, including untouched rows."""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "attention"))
from check_muse_ink import Card, Kind, Rooms, N, encode, norm, physical, slots


def check(folder: Path, lib, spoil: bool) -> None:
    for heads in (1, 2):
        k, v = [np.fromfile(folder / name, "f2").reshape(N, 2, 128)[:, :heads] for name in ("k", "v")]
        real = [encode(norm(k)), encode(v)]
        src = np.arange(64, dtype="i4")
        for count in (2, 7, 8, 16, 63, 64):
            dest = np.roll(src[:count], 1)
            # Table reverses the pages. Destinations cross both page and slab boundaries.
            start = np.stack([physical(x, i == 0) for i, x in enumerate(real)])
            want = []
            for i, x in enumerate(real):
                y = x.copy()
                y[dest] = x[:count]
                want.append(physical(y, i == 0))
            assert not np.array_equal(start, want)
            if lib is None:
                got = start.copy()
                for plane in range(2):
                    for head in range(heads):
                        for piece in range(9):
                            def at(s):
                                pos = int(s)*heads + head
                                if piece == 8:
                                    return pos//8 * 72 + 64 + pos%8
                                return pos//8 * 72 + (piece*8 + pos%8 if plane == 0 else pos%8*8 + piece)
                            flat = got[plane].reshape(-1, 16)
                            flat[[at(s) for s in slots[dest]]] = flat[[at(s) for s in slots[:count]]]
                if spoil:
                    got[0, -1, -1] ^= 1
            else:
                with Rooms(lib.card) as room:
                    pool = room(start)
                    lib.door("shift_eight", rows=count, layers=1, slots=N, kv_heads=heads,
                             source=room(slots[:count]), to=room(slots[dest]), pool=pool)()
                    got = pool.get()
            np.testing.assert_array_equal(got, np.stack(want))
            print(heads, "heads", count, "accepted", got.size, "bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--device", type=Path)
    mode.add_argument("--spoil", action="store_true")
    args = parser.parse_args()
    check(args.folder, Kind(Card(0), args.device, "draft") if args.device else None, args.spoil)
