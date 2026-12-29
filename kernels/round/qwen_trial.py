# SPDX-License-Identifier: Apache-2.0
"""Compare five Qwen steps in one walk with the real doors on the four-layer cut.

Run from a tree containing the walk and Qwen headers together.
nvcc -x cu -std=c++20 -O3 -arch=sm_70 --cubin \
    -Wno-deprecated-gpu-targets -Xptxas=-warn-lmem-usage,-Werror kernels/round/qwen_trial.cuh -o qwalk.cubin
python3 kernels/round/qwen_trial.py LIBRARIES QWEN4_TEST_ROOT qwalk.cubin [--time]

For a 3090 compile with -arch=compute_70 --ptx and use that file.
"""
import argparse
import ctypes as ct
import json
from pathlib import Path
import struct
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "test"))
from card import Card, Kind, Room

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("libraries", type=Path)
parser.add_argument("root", type=Path, help="directory with capture/ and cut/")
parser.add_argument("module", type=Path)
parser.add_argument("--time", action="store_true")
options = parser.parse_args()
card = Card(0)
multiply = Kind(card, options.libraries, "multiply")
state = Kind(card, options.libraries, "state")
module, function = ct.c_void_p(), ct.c_void_p()
card("cuModuleLoad", ct.byref(module), bytes(options.module))
card("cuModuleGetFunction", ct.byref(function), module, b"qwalk")

capture = options.root / "capture"
image = options.root / "cut/rank0.hpk"
with image.open("rb") as source:
    source.seek(12)
    size = int.from_bytes(source.read(4), "little")
    source.seek(24)
    tensors = {t["name"]: t for t in json.loads(source.read(size))["tensors"]}
base = (size + 24 + 2097151) // 2097152 * 2097152


def matrix(name, rows, width):
    item = tensors[name + ".weight"]
    return Room(card, np.memmap(image, np.float16, "r", base + item["offset"], (rows, width)))


mix = json.loads((capture / "state_mix.json").read_bytes())
weights = {k: Room(card, np.memmap(image, np.uint8, "r", at, (length,)))
           for k, (at, length) in mix["weights"].items()}
raw = np.fromfile(capture / "state_mix.wide.in", np.float32).reshape(8, 8192)
seen = np.fromfile(capture / "state_delta.output.out", np.float16).reshape(8, 4096)
pin = matrix("layers.1.linear_attn.in_proj_qkv", 12352, 2048)
pout = matrix("layers.1.linear_attn.out_proj", 2048, 4096)
pnext = matrix("layers.3.self_attn.q_proj", 9856, 2048)


def trial(n):
    order = np.roll(np.arange(8), n)[:n]
    allocated, calls = [], []
    records = np.zeros((5, 192), np.uint8)
    need = 0

    def put(data):
        allocated.append(Room(card, data))
        return allocated[-1]

    def buf(k, dtype=np.float16):
        return put(np.full((n, k), np.nan, dtype))

    original, wide = put(raw[order]), buf(8192, np.float32)
    hidden, gains, scratch = buf(2048), buf(4, np.float32), buf(8448, np.float32)
    attention, first, result, last = put(seen[order]), buf(12352), buf(2048), buf(9856)

    def add(call, kind, blocks, shares, fmt, *payload):
        nonlocal need
        if kind not in (64, 65, 66):
            raise ValueError(f"unknown Qwen trial step {kind}")
        struct.pack_into("<8i" + fmt, records[len(calls)], 0, kind, 0, blocks, n, need, 0, 0, 0, *payload)
        calls.append(call)
        need += shares

    def read(added):
        args = dict(wide=wide, hidden=hidden, gains=gains, scratch=scratch, **weights)
        inputs = [wide, weights["norm"], weights["down"], weights["up"], weights["block"], hidden, gains, scratch]
        if added:
            args["result"] = result
            inputs.insert(0, result)
        call = state.door("add_mix" if added else "mix", rows=n, **args)
        add(call, 66 if added else 65, 160, 160 + n + 128, "i4x" + "Q" * len(inputs), n, *(b.at for b in inputs))

    def product(k, c, x, w, out):
        blocks = min(160, (c + 15) // 16)
        call = multiply.door("half_rows", rows=n, width=k, columns=c, input=x, matrix=w, output=out)
        add(call, 64, blocks, blocks, "3i4xQQQ", n, k, c, x.at, w.at, out.at)

    # Use the captured Delta output in place of the intervening state step.
    read(False)
    product(2048, 12352, hidden, pin, first)
    product(4096, 2048, attention, pout, result)
    read(True)
    product(2048, 9856, hidden, pnext, last)
    steps, counts = put(records), put(np.zeros(256, np.uint32))
    values = [ct.c_uint64(steps.at), ct.c_uint64(counts.at), ct.c_int(len(calls))]
    args = (ct.c_void_p * 3)(*[ct.addressof(i) for i in values])

    def reset():
        card("cuMemcpyDtoDAsync_v2", ct.c_uint64(wide.at), ct.c_uint64(original.at), ct.c_size_t(wide.bytes), card.queue)

    def separate():
        reset()
        for call in calls:
            call()

    def joined():
        reset()
        card("cuLaunchCooperativeKernel", function, 160, 1, 1, 256, 1, 1, 0, card.queue, args)

    separate()
    card.wait()
    outputs = [(b, b.get().copy()) for b in (first, result, last, hidden, wide, gains)]
    assert all(np.isfinite(value).all() for _, value in outputs)
    for _ in range(2):
        for b, value in outputs:
            b.put(np.full_like(value, np.nan))
        joined()
        card.wait()
        for b, value in outputs:
            np.testing.assert_array_equal(b.get().view(np.uint8), value.view(np.uint8))
        assert np.count_nonzero(counts.get()) == 0
    print(n, "rows, five steps, all bytes exact, counts reset", flush=True)
    if options.time and n in (1, 2, 4, 8):
        for work in (separate, joined):
            card.microseconds(work, 256)
        times = [[], []]
        for lap in range(3):
            for pos in ((0, 1) if lap % 2 == 0 else (1, 0)):
                times[pos].append(card.microseconds((separate, joined)[pos], 4096))
        print(n, "separate and joined microseconds", np.round(times, 3).tolist(), flush=True)
    for item in allocated:
        item.free()


for rows in range(1, 9):
    trial(rows)
card("cuModuleUnload", module)
