# SPDX-License-Identifier: Apache-2.0
"""Compare projections on captured rows. Record with the existing V100 library, then test the new doors."""
import argparse
import ctypes as C
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pack/tests"))
from qwen4_panels import Card, Image, Room, compare
from card import Kind
from older import Older


class Projection(C.Structure):
    _fields_ = [
        ("input", C.c_void_p), ("codes", C.c_void_p), ("scales", C.c_void_p),
        ("outputs", C.c_void_p), ("sizes", C.c_void_p), ("count", C.c_int32),
        ("ba", C.c_void_p), ("gates", C.c_void_p), ("a", C.c_void_p),
        ("gate_count", C.c_int32), ("rows", C.c_int32), ("width", C.c_int32),
        ("alpha", C.c_float),
    ]


def external(card: Card, ref: Older, matrix: Room, x: Room, ba: Room | None, n: int) -> np.ndarray:
    rows, width = x.shape
    assert len(matrix.shape) == 1 and matrix.bytes == width * n * 65 // 64
    y = Room(card, np.full((rows, n), np.nan, np.float16))
    gates = Room(card, np.full((rows, 64), np.nan, np.float16))
    try:
        outputs = (C.c_void_p * 1)(y.at)
        sizes = (C.c_int32 * 1)(n)
        call = Projection(x.at, matrix.at, matrix.at + n * width, C.addressof(outputs), C.addressof(sizes), 1,
                          ba.at if ba else None, gates.at if ba else None, None, 64 if ba else 0, rows, width, 1.)
        rc = ref.fn("gemm_int8_qpn8_sm70")(C.byref(call), None)
        if rc:
            raise RuntimeError(f"the reference projection {n} x {width} returned {rc}")
        card("cuCtxSynchronize")
        data = y.get()
        if ba:
            data = np.hstack((data, gates.get()))
        if n == 9856:
            q, k, v, g, idx = np.split(data, [4096, 4608, 5120, 9216], axis=1)
            paired = np.stack((q.reshape(rows, 16, 256), g.reshape(rows, 16, 256)), axis=2)
            data = np.hstack((paired.reshape(rows, 8192), k, v, idx))
        if not np.isfinite(data).all():
            raise ValueError("nonfinite reference")
        return data
    finally:
        gates.free()
        y.free()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("image", type=Path)
    ap.add_argument("capture", type=Path)
    ap.add_argument("expected", type=Path)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--record", type=Path, help="folder with the older build's library")
    mode.add_argument("--test", type=Path, help="directory with staged libraries")
    ap.add_argument("--time", type=Path, help="FP16 pack on the same card")
    args = ap.parse_args()
    h = Image(args.image, False)
    card = Card(0)
    if args.record:
        args.expected.mkdir()
        ref = Older(args.record)
    else:
        doors = Kind(card, args.test, "multiply")
    assert not args.time or args.test
    cases = [
        ("layers.0.linear_attn.in_proj", 2048, 12288),
        ("layers.3.self_attn.in_proj", 2048, 9856),
        ("layers.0.linear_attn.out_proj", 4096, 2048),
        ("dflash2.layers.0.self_attn.q_proj", 2048, 2048),
        ("dflash2.layers.0.mlp.gate_proj", 2048, 6144),
        ("dflash2.layers.0.mlp.down_proj", 6144, 2048),
        ("dflash2.fc", 10240, 2048),
    ]
    raw = np.fromfile(args.capture / "multiply_half_rows.input.in", np.float16).reshape(8, 2048)
    seen = np.fromfile(args.capture / "state_delta.output.out", np.float16).reshape(8, 4096)
    for name, width, n in cases:
        key = name + ".qpn8"
        path = args.expected / key
        matrix = Room(card, h.data(key))
        gates = 64 if n == 12288 else 0
        ba = None
        if gates:
            ba = Room(card, np.concatenate([h.data(name + "_" + part + ".weight") for part in ["b", "a"]]))
        samples = {2048: raw, 4096: seen, 6144: np.hstack((raw, seen)), 10240: np.hstack((raw, seen, seen))}[width]
        if args.record:
            x = Room(card, samples)
            external(card, ref, matrix, x, ba, n).tofile(path)
            x.free()
        else:
            expected = np.fromfile(path, np.float16).reshape(8, n + gates)
            if args.time:
                old = Image(args.time, False)
                base = (name + "_qkv" if gates else "layers.3.self_attn.q_proj" if n == 9856 else name) + ".weight"
                old_matrix = Room(card, np.memmap(args.time, np.float16, "r", old.base + old.items[base]["offset"],
                                                   (n + gates, width)))
            for rows in [1, 2, 3, 4, 5, 6, 7, 8, 9, 64, 256]:
                indices = (np.arange(rows) + rows) % 8
                x = Room(card, samples[indices])
                y = Room(card, np.full((rows, n + gates), np.nan, np.float16))
                run = doors.door("qpn8", rows=rows, width=width, columns=n, gates=gates, indexed=int(n == 9856),
                                 matrix=matrix, ba=ba, input=x, output=y)
                run()
                card.wait()
                got = y.get()
                compare(f"{key} x {rows}", got.view(np.uint8).reshape(-1), expected[indices])
                if args.time and rows in (1, 2, 4, 8, 256):
                    before = doors.door("half_rows", rows=rows, width=width, columns=n + gates,
                                        matrix=old_matrix, input=x, output=y)
                    before()
                    card.wait()
                    fp = y.get().astype(np.float32)
                    delta = np.abs(got.astype(np.float32) - fp)
                    assert np.isfinite(delta).all()
                    reps = 32 if rows <= 8 else 8
                    timings = [[round(card.microseconds(fn, reps), 2) for fn in (before, run)] for _ in range(3)]
                    print(key, rows, "max/mean", float(delta.max()), float(delta.mean()), "old/new us", timings, flush=True)
                x.free()
                y.free()
            if args.time:
                old_matrix.free()
        matrix.free()
        if ba:
            ba.free()
        print("recorded" if args.record else "matched", key, flush=True)


if __name__ == "__main__":
    main()
