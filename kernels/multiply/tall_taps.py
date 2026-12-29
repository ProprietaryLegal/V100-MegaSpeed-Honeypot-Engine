# SPDX-License-Identifier: Apache-2.0
"""Compare the prompt projection with draft_features, including the bits after rounding."""
import argparse
from pathlib import Path

import numpy as np

from check_tall import projection
from beside import Rooms, halves
from card import Card, Kind


def check(folder: Path, pack: Path, counts: list[int], laps: int) -> None:
    card = Card(0)
    draft, multiply = Kind(card, folder, "draft"), Kind(card, folder, "multiply")
    codes, scales, scale = projection(pack)
    with Rooms(card) as weights:
        matrix = dict(codes=weights(codes), scales=weights(scales), scale=scale)
        for rows in counts:
            with Rooms(card) as room:
                taps = room(halves(33280, rows, 33280, scale=0.2))
                old, new = (room(np.full((rows, 6656), np.nan, np.float16)) for _ in range(2))
                before = draft.door("features", rows=rows, taps=taps, output=old, **matrix)
                after = multiply.door("tall_taps", rows=rows, taps=taps, output=new, **matrix)
                before()
                after()
                card.wait()
                expected = old.get()
                assert np.isfinite(expected).all() and expected.any()
                np.testing.assert_array_equal(new.get().view(np.uint16), expected.view(np.uint16))
                print(f"{rows} rows, {expected.nbytes} bytes equal", flush=True)
                for lap in range(laps):
                    pair = [before, after] if lap % 2 == 0 else [after, before]
                    times = [card.microseconds(call, 4) for call in pair]
                    if lap % 2:
                        times.reverse()
                    print(f"{rows} rows, {times[0]:.1f} > {times[1]:.1f} us", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("pack", type=Path)
    parser.add_argument("--rows", default="81,127,128,129,256,300,1000,1024,2048")
    parser.add_argument("--laps", type=int, default=0)
    args = parser.parse_args()
    check(args.folder, args.pack, list(map(int, args.rows.split(","))), args.laps)
