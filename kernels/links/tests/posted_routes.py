# SPDX-License-Identifier: Apache-2.0
"""Replay the prompt input and router in their shared slots on four queues.

Use CUDA_DEVICE_MAX_CONNECTIONS=32. LIBS must contain links, state,
attention and experts. Each answer is checked against captured layers.
The fourth rank can own no rows and still needs every route.
"""
import argparse
import ctypes as C
from pathlib import Path
import struct
import sys

import numpy as np

from features import Kind, Room, same
from sum_rows import Reader, WIDTH

sys.path.insert(0, str(Path(__file__).parents[2] / "experts/test"))
from streams import span  # noqa: E402

# Three peers, two banks of 1,023 rows, then one complete input.
INPUT = 256 + 6 * 1023 * WIDTH * 2
ROUTES = INPUT + 4092 * WIDTH * 2


def check(args: argparse.Namespace, readers: list[Reader], n: int, layer: int) -> None:
    with np.load(args.captures / f"half{layer}.npz") as data:
        half = dict(data)
    with np.load(args.captures / f"layer{layer}.npz") as data:
        gate = {k: data[k] for k in ("hidden", "gate", "bias", "ids", "weights")}
    same("router consumes this half", half["x"], gate["hidden"])
    boxes = {f"box{i}": r.box for i, r in enumerate(readers)}

    def destinations(offset: int) -> dict[str, int]:
        return {f"dst{i}": r.box.at + offset for i, r in enumerate(readers)}

    quarter = (n + 3) // 4
    graphs: list[tuple[C.c_void_p, C.c_void_p]] = []
    allocations: list[tuple[Reader, Room]] = []
    coefficients: list[tuple[Reader, Room, np.ndarray]] = []
    for rank, r in enumerate(readers):
        r.select()
        r.box._up(r.box.at, np.zeros(256, np.uint8))

        def room(values: np.ndarray) -> Room:
            block = Room(r.card, np.ascontiguousarray(values))
            allocations.append((r, block))
            return block

        state, attention, experts = (Kind(r.card, args.folder, name) for name in ("state", "attention", "experts"))
        meta = room(np.array([1, 0, 0, 0, 0, 0, 0, n], np.int32))
        meeting = dict(rows=n, rank=rank, layer=layer, meta=meta, **boxes)
        first = rank * quarter
        take = np.arange(first, min(n, first + quarter)) % len(half["x"])
        calls = []
        if take.size:
            inputs = dict(rows=take.size, matrix=room(span(half)), wide=room(half["mixed"][take]),
                          dots=room(np.zeros((take.size, 20, 24), np.float32)),
                          squares=room(np.zeros((take.size, 20), np.float32)))
            calls.append(state.door("flash_read_fold", **inputs))
        calls.append(attention.door("latent_prompt_meet", phase=1, **meeting))
        if take.size:
            pre = room(half["collapse"][take])
            coefficients.append((r, pre, take))
            calls.append(state.door("flash_read_post", **inputs, pre=pre,
                                    mix=room(np.full((take.size, 20), np.nan, np.float32)),
                                    **destinations(INPUT + first * WIDTH * 2)))
        calls.append(attention.door("latent_prompt_meet", phase=2, **meeting))
        fields = dict(rank=rank, rows=n, logits=room(np.zeros((quarter, 384), np.float32)))
        calls.append(experts.door("flash_logits", **fields, hidden=r.box.at + INPUT, router=room(gate["gate"])))
        calls.append(experts.door("flash_choose", **fields, bias=room(gate["bias"]), kinds=None, picture_bias=None, **destinations(ROUTES)))
        calls.append(attention.door("latent_prompt_meet", phase=1, **meeting))
        graph, run = C.c_void_p(), C.c_void_p()
        r.card("cuStreamBeginCapture_v2", r.card.queue, 0)
        for call in calls:
            call()
        r.card("cuStreamEndCapture", r.card.queue, C.byref(graph))
        r.card("cuGraphInstantiateWithFlags", C.byref(run), graph, C.c_uint64(0))
        graphs.append((graph, run))

    for epoch in (1, 2, 3):
        # Each post consumes the old coefficients and writes the next ones.
        for r, pre, take in coefficients:
            r.select()
            pre.put(half["collapse"][take])
        for r in readers:
            r.select()
            r.box._up(r.box.at + INPUT, np.full(n * WIDTH * 2, 255, np.uint8))
            r.box._up(r.box.at + ROUTES, np.full(n * 48, 255, np.uint8))
        for r, (_, run) in zip(readers, graphs, strict=True):
            r.select()
            r.card("cuGraphLaunch", run, r.card.queue)
        for rank, r in enumerate(readers):
            r.select()
            r.card.wait()
            status = r.box._down(r.box.at, np.empty(16, np.uint8))
            fault, _, generation = struct.unpack("<IIQ", status)
            assert (fault, generation) == (0, epoch * 3), (rank, epoch, fault, generation)
            x = r.box._down(r.box.at + INPUT, np.empty((n, WIDTH), np.float16))
            y = r.box._down(r.box.at + ROUTES, np.empty((2, n, 6), np.float32))
            same("posted input", x, np.resize(gate["hidden"], x.shape))
            ids = y[1].view(np.int32)
            if args.spoil and rank == 3:
                ids[-1, -1] ^= 1
            same("route IDs", ids, np.resize(gate["ids"], ids.shape))
            error = np.max(abs(y[0] - np.resize(gate["weights"], ids.shape)))
            assert error < 2e-6, (rank, epoch, error)
        for r, pre, take in coefficients:
            r.select()
            same("updated pre", pre.get(), half["pre"][take])
    for r, (graph, run) in zip(readers, graphs, strict=True):
        r.select()
        r.card("cuGraphExecDestroy", run)
        r.card("cuGraphDestroy", graph)
    for r, buf in allocations:
        r.select()
        buf.free()
    print(f"layer {layer}, {n} rows, three replays on four ranks matched the capture")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("captures", type=Path)
    parser.add_argument("--devices", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--spoil", action="store_true")
    args = parser.parse_args()
    readers = [Reader(args.folder, r % args.devices, ROUTES + 4092 * 48) for r in range(4)]
    devices = readers[:args.devices]
    for r in devices:
        r.select()
        for other in devices:
            if other.device != r.device:
                r.card("cuCtxEnablePeerAccess", other.context, 0)
    for layer, n in ((15, 9), (29, 1024), (5, 3623), (15, 4092), (29, 128)):
        check(args, readers, n, layer)
    for r in devices:
        r.select()
        for other in devices:
            if other.device != r.device:
                r.card("cuCtxDisablePeerAccess", other.context)
    for r in readers:
        r.select()
        r.box.free()
