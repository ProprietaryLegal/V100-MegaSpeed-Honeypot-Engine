# SPDX-License-Identifier: Apache-2.0
"""Exercise the linked multiply doors. Use one visible card and --time only on a V100 at 185 W."""
from __future__ import annotations

import argparse
import ctypes as C
from pathlib import Path

import numpy as np

from lt import Card, Kind, Meter, Rooms, original, paired
from products import Matrix, embeddings, errors, read
from beside import SHAPES, halves, matrix


def check(kind: Kind, m: Matrix, x: np.ndarray, tp: int, timing: bool) -> np.ndarray:
    card, shape, rows = kind.card, m.shape, len(x)
    name = f"tp{tp} {shape.name} {rows}"
    with Rooms(card) as room:
        old, out, w, s, a = original(kind, room, m, x)
        new = [room(np.full(y.shape, np.nan, np.float16)) for y in out]
        door, fields = shape.fields(w, s, a.at, [y.at for y in new])
        n = shape.columns // (3 if shape.silu else 1)
        fields["scale"] = m.scales if len(m.scales) > 1 else m.scales[0]
        fields["expanded"] = room.empty(np.float16, n, shape.width)
        if door != "plain":
            fields["sums"] = room.empty(np.float32, rows, n)
        run = kind.door("lt_" + door, rows=rows, **fields)
        old()
        run()
        card.wait()
        expect = np.concatenate([y.get() for y in out], axis=1)
        got = np.concatenate([y.get() for y in new], axis=1)
        ref = m.reference(x)
        before, after = errors(expect, ref), errors(got, ref)
        different = np.count_nonzero(got.view(np.uint16) != expect.view(np.uint16))
        print("values", name, "FP64 max/rms", before, after, "different", different, flush=True)
        if "V100" in card.name:
            assert after[0] <= before[0] and after[1] <= before[1] and different == 0, name
        else:
            # Ampere chooses another tensor step. Bound its error against FP64 independently.
            rms = np.sqrt(np.mean(ref[2] ** 2))
            assert after[1] < 0.002 * rms, name
        a.put(x[::-1].copy())
        run()
        card.wait()
        back = np.concatenate([y.get() for y in new], axis=1)
        np.testing.assert_array_equal(back[::-1].view(np.uint16), got.view(np.uint16))
        if timing:
            a.put(x)
            paired(card, old, run, name, rows, shape)
        return expect


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("packs", type=Path)
    parser.add_argument("--cases", action="store_true", help="also check all 130 cases of beside.tall")
    parser.add_argument("--time", action="store_true")
    parser.add_argument("--rows", nargs="+", type=int, default=[1024, 2048, 4096])
    args = parser.parse_args()
    if not __debug__ or not all(1 <= n <= 4096 for n in args.rows):
        parser.error("enable assertions and give 1 to 4096 rows")
    card = Card(0)
    count = C.c_int()
    card("cuDeviceGetCount", C.byref(count))
    assert count.value == 1
    if args.time:
        meter = Meter(card)
        try:
            assert "V100" in card.name and meter.number("EnforcedPowerLimit") == 185000
        finally:
            meter.call("nvmlShutdown")
    kind = Kind(card, args.folder, "multiply")
    x = embeddings(args.packs)
    for tp in (1, 2):
        pack = args.packs / f"tp{tp}/rank0.hpk"
        for first, second in (("gate", "down"), ("qgkv", "o")):
            left, right = read(pack, tp, first), read(pack, tp, second)
            for rows in args.rows:
                result = check(kind, left, x[:rows], tp, args.time)
                check(kind, right, result[:, :right.shape.width].copy(), tp, args.time)
    if args.cases:
        for shape in SHAPES:
            scales = shape.scale[:2 if shape.silu else len(shape.outputs)]
            m = Matrix(shape, scales, *matrix(shape.columns + shape.width, shape.columns, shape.width))
            for rows in (*range(1, 17), 64, 127, 128, 129, 300, 512, 513, 1000, 2048, 4096):
                check(kind, m, halves(rows, rows, shape.width), 1, False)


if __name__ == "__main__":
    main()
