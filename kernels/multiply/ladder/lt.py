# SPDX-License-Identifier: Apache-2.0
"""Compare complete layer-zero calls. See lt.cu. Pin one card. On a 3090 use --tile 0 without --time."""
from __future__ import annotations

import argparse
import ctypes as C
import statistics
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from products import Matrix, Shape, embeddings, errors, read
from ladder import Card, Kind, Rooms, Meter
from card import Room


def check(msg: bytes | None) -> None:
    if msg:
        raise RuntimeError(msg.decode())


class Library:
    def __init__(self, path: Path) -> None:
        lib = self.lib = C.CDLL(str(path.resolve()))
        lib.prepare.restype = lib.product.restype = C.c_char_p
        lib.prepare.argtypes = [C.POINTER(C.c_void_p)] + [C.c_int] * 6 + [C.c_bool]
        lib.product.argtypes = [C.c_void_p] * 12
        lib.close_plan.argtypes = [C.c_void_p]
        lib.close_plan.restype = None


def original(base: Kind, room: Rooms, m: Matrix, x: np.ndarray) -> tuple[Callable[[], None], list[Room], Room, Room, Room]:
    w, s, a = room(m.codes), room(m.blocks), room(x)
    out = [room(np.full((len(x), c), np.nan, np.float16)) for c in m.shape.outputs]
    door, fields = m.shape.fields(w, s, a.at, [r.at for r in out])
    fields["scale"] = m.scales if len(m.scales) > 1 else m.scales[0]
    call = base.door("tall_" + door, rows=len(x), **fields)
    return call, out, w, s, a


def paired(card: Card, old: Callable[[], None], run: Callable[[], None], prefix: str, rows: int, shape: Shape) -> None:
    # A lap has at least 0.30 seconds of products even at 125 TFLOP/s.
    count = int(0.30 * 125e12 / (2 * rows * shape.width * shape.columns)) + 1
    times: list[tuple[float, float]] = []
    card.microseconds(old, count)
    card.microseconds(run, count)
    for i, reverse in enumerate((False, True, True, False)):
        if reverse:
            b, a0 = card.microseconds(run, count), card.microseconds(old, count)
        else:
            a0, b = card.microseconds(old, count), card.microseconds(run, count)
        assert a0 > 0 and b > 0
        times.append((a0, b))
        print("lap", prefix, i + 1, count, f"{a0:.3f} {b:.3f}", flush=True)
    left, right = map(statistics.mean, zip(*times))
    print("mean", prefix, f"{left:.2f} {right:.2f} {100*(right/left-1):+.2f}%",
          sum(b < a0 for a0, b in times), "of 4", flush=True)


def compare(card: Card, base: Kind, lt: Library, m: Matrix, x: np.ndarray, tp: int, tile: int,
            slabs: int, wide: bool, timing: bool, repeat: bool) -> np.ndarray:
    shape, rows = m.shape, len(x)
    prefix = f"tp{tp} {shape.name} {rows}"
    kv = -1 if shape.silu else shape.outputs[2] if len(shape.outputs) == 4 else 0
    slabs = slabs if shape.silu else 1
    full = wide and kv != 0
    assert full or len(set(m.scales)) == 1
    n = shape.columns // slabs
    plan = C.c_void_p()
    with Rooms(card) as room:
        old, out, w, s, a = original(base, room, m, x)
        new = [room(np.full(y.shape, np.nan, np.float16)) for y in out]
        expanded = room.empty(np.float16, n, shape.width)
        temp = room.empty(np.float32 if full else np.float16, rows, n) if kv else None
        scale = (C.c_float * len(m.scales))(*m.scales)
        ptrs = [y.at for y in new] + [None] * (4 - len(new))
        check(lt.lib.prepare(C.byref(plan), rows, shape.width, shape.outputs[0], kv, slabs, tile, full))

        def run() -> None:
            check(lt.lib.product(plan, card.queue, w.at, s.at, a.at, expanded.at, temp.at if temp else None, scale, *ptrs))

        try:
            old()
            run()
            card.wait()
            expect = np.concatenate([y.get() for y in out], axis=1)
            got = np.concatenate([y.get() for y in new], axis=1)
            ref = m.reference(x)
            before, after = errors(expect, ref), errors(got, ref)
            mismatch = int(np.count_nonzero(expect.view(np.uint16) != got.view(np.uint16)))
            print("values", prefix, "FP64 max/rms", before, after, "different", mismatch,
                  "scratch", expanded.bytes + (temp.bytes if temp else 0), flush=True)
            if repeat:
                a.put(x[::-1].copy())
                run()
                card.wait()
                back = np.concatenate([y.get() for y in new], axis=1)
                np.testing.assert_array_equal(back[::-1].view(np.uint16), got.view(np.uint16))
                a.put(x)
            if timing:
                paired(card, old, run, prefix, rows, shape)
            return expect
        finally:
            lt.lib.close_plan(plan)


def main() -> None:
    arg = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "lib", "packs"):
        arg.add_argument(name, type=Path)
    arg.add_argument("--cards", type=int, choices=(1, 2), nargs="+", default=[1, 2])
    arg.add_argument("--rows", type=int, nargs="+", default=[1024, 2048, 4096])
    arg.add_argument("--products", nargs="+", choices=("gate", "down", "qgkv", "o"), default=["gate", "down", "qgkv", "o"])
    arg.add_argument("--tile", type=int, default=24)
    arg.add_argument("--slabs", type=int, default=1)
    arg.add_argument("--wide", action="store_true", help="keep the gate and split intermediates in FP32")
    arg.add_argument("--time", action="store_true")
    opts = arg.parse_args()
    if not __debug__ or not all(1 <= n <= 4096 for n in opts.rows):
        arg.error("enable assertions and give 1 to 4096 rows")
    card = Card(0)
    count = C.c_int()
    card("cuDeviceGetCount", C.byref(count))
    assert count.value == 1
    if opts.time:
        meter = Meter(card)
        try:
            assert "V100" in card.name and meter.number("EnforcedPowerLimit") == 185000
        finally:
            meter.call("nvmlShutdown")
    print(time.strftime("%FT%TZ", time.gmtime()), card.name, opts, flush=True)
    base, lt = Kind(card, opts.base, "multiply"), Library(opts.lib)
    x = embeddings(opts.packs)
    for tp in opts.cards:
        pack = opts.packs / f"tp{tp}/rank0.hpk"
        for first, second in (("gate", "down"), ("qgkv", "o")):
            if {first, second}.isdisjoint(opts.products):
                continue
            m = read(pack, tp, first)
            for rows in opts.rows:
                if first in opts.products:
                    source = compare(card, base, lt, m, x[:rows], tp, opts.tile, opts.slabs, opts.wide, opts.time, not opts.time)
                else:
                    with Rooms(card) as room:
                        job, dest, *_ = original(base, room, m, x[:rows])
                        job()
                        card.wait()
                        source = dest[0].get()
                if second in opts.products:
                    other = read(pack, tp, second)
                    # Down uses the original gated activation. For O use the actual Q rows of matching width.
                    z = source[:, :other.shape.width].copy()
                    compare(card, base, lt, other, z, tp, opts.tile, 1, False, opts.time, not opts.time)


if __name__ == "__main__":
    main()
