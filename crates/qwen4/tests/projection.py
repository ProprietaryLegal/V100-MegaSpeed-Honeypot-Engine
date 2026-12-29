# SPDX-License-Identifier: Apache-2.0
"""Measure a real projection. Check every half against solo and the CPU capture.

projection.py LIB CAPTURE-129 PACK [--spoil]
"""
import json
from pathlib import Path
import struct
import sys

import numpy as np
from doors import Card, Kind, Room, compare


def check(lib, capture, pack, spoil):
    op = "multiply_half_rows"
    meta = json.loads((capture / (op + ".json")).read_text())
    width, columns = (meta["args"][k] for k in ("width", "columns"))
    source = np.fromfile(capture / (op + ".input.in"), np.float16).reshape(-1, width)
    expected = np.fromfile(capture / (op + ".output.out"), np.float16).reshape(-1, columns)
    at, size = meta["weights"]["matrix"]
    image = pack / "rank0.hpk"
    with image.open("rb") as f:
        f.seek(12)
        length, = struct.unpack("<I", f.read(4))
        f.seek(24)
        head = json.loads(f.read(length))
    data = image.stat().st_size - head["data_bytes"]
    tensors = {t["name"]: t for t in head["tensors"]}
    assert data + tensors["layers.1.linear_attn.in_proj_qkv.weight"]["offset"] == at
    device = Card(0)
    multiply = Kind(device, lib, "multiply")
    weights = np.memmap(image, np.float16, "r", at, (columns, width))
    assert weights.nbytes == size
    exercise(device, multiply, source, weights, expected, spoil)
    exercise(device, multiply, source, weights[:columns//4], expected[:, :columns//4], False)
    out = tensors["layers.1.linear_attn.out_proj.weight"]
    weights = np.memmap(image, np.float16, "r", data + out["offset"], tuple(out["shape"]))
    seen = np.fromfile(capture / "state_delta.output.out", np.float16).reshape(-1, 4096)[:64]
    expected = seen.astype(np.float32) @ weights.astype(np.float32).T
    exercise(device, multiply, seen, weights, expected.astype(np.float16), False)
    exercise(device, multiply, seen, weights[:512], expected[:, :512].astype(np.float16), False)
    # Each rank of a four-card sampled head sees a quarter of the vocabulary.
    # Use 64 distinct captured rows to cross the short-kernel boundary.
    head = tensors["lm_head.weight"]
    weights = np.memmap(image, np.float16, "r", data + head["offset"], tuple(head["shape"]))[:62080]
    hidden = np.fromfile(capture / "state_mix.hidden.out", np.float16).reshape(-1, 2048)[:64]
    expected = hidden.astype(np.float32) @ weights.astype(np.float32).T
    exercise(device, multiply, hidden, weights, expected.astype(np.float16), False)


def exercise(device, multiply, source, weights, expected, spoil):
    columns, width = weights.shape
    matrix = Room(device, weights)
    print(device.name, width, columns, flush=True)

    def run(x, laps):
        rows = len(x)
        inp = Room(device, x)
        out = Room(device, np.full((rows, columns), np.nan, np.float16))
        try:
            launch = multiply.door("half_rows", rows=rows, width=width, columns=columns,
                                   matrix=matrix, input=inp, output=out)
            launch()
            device.wait()
            result = out.get()
            if laps:
                print(rows, "rows, us", *(round(device.microseconds(launch, laps), 2) for _ in range(3)), flush=True)
            return result
        finally:
            out.free()
            inp.free()

    try:
        solo = np.concatenate([run(source[i:i+1], 0) for i in range(64)])
        compare("multiply_half_rows", {"output": solo.ravel()}, {"output": expected[:64].ravel()}, 64)
        for rows in (8, 9, 16, 17, 24, 32, 33, 48, 63, 64):
            got = run(source[:rows], 101)
            if spoil and rows == 9:
                got[-1] = got[0]
            delta = np.max(np.abs(got.astype(np.float32) - solo[:rows]))
            print("max change from solo", delta, flush=True)
            np.testing.assert_array_equal(got.view(np.uint16), solo[:rows].view(np.uint16))
    finally:
        matrix.free()


if __name__ == "__main__":
    check(*map(Path, sys.argv[1:4]), sys.argv[4:] == ["--spoil"])
