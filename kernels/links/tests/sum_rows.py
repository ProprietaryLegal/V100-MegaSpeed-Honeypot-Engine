# SPDX-License-Identifier: Apache-2.0
"""Test a prompt sum on physical devices or separate queues of one device.

Use CUDA_DEVICE_MAX_CONNECTIONS=32. --full checks the existing all-reduce
against the same arithmetic. Check both banks and their reuse, not just
the rows the caller reads. No speed conclusions from shared devices.
"""
import argparse
import ctypes as C
from pathlib import Path
import struct

import numpy as np

from features import Card, Kind, Room, same

WIDTH = 5120


class Reader:
    def __init__(self, folder: Path, device: int, size: int) -> None:
        self.device = device
        self.card = Card(device)
        self.context = C.c_void_p()
        self.card("cuCtxGetCurrent", C.byref(self.context))
        self.links = Kind(self.card, folder, "links")
        self.box = Room(self.card, np.zeros(size, np.uint8))

    def select(self) -> None:
        self.card("cuCtxSetCurrent", self.context)


def check(args: argparse.Namespace, inputs: np.ndarray, cards: int, rows: int, compact: bool = False) -> None:
    assert cards % args.devices == 0 and rows % cards == 0
    full, part = args.full, rows // cards
    extent = part if compact else rows
    stride = extent * WIDTH * 2
    end = 256 + 2 * (cards-1) * stride
    # The first projection reads this range while a faster rank can
    # already send its answer. It must survive both banks unchanged.
    projected = np.resize(inputs, (rows, WIDTH)).view(np.uint8).ravel() if compact else np.empty(0, np.uint8)
    readers = [Reader(args.folder, i % args.devices, end + len(projected))
               for i in range(cards)]
    if compact:
        for r in readers:
            r.select()
            r.box.put(np.concatenate([np.zeros(end, np.uint8), projected]))
    for r in readers[:args.devices]:
        r.select()
        for other in readers[:args.devices]:
            if r.device != other.device:
                r.card("cuCtxEnablePeerAccess", other.context, 0)

    fields = {f"box{i}": readers[i].box if i < cards else None for i in range(4)}
    name = "sum" if full else "sum_rows"
    positions = np.arange(rows)
    for epoch in (1, 2, 3):
        data = [inputs[(positions + rank + epoch * 4) % len(inputs)] for rank in range(cards)]
        if cards == 4 and rows == 28:
            # These captures distinguish early half rounding. For the
            # addition tree, also place their largest opposite pair around
            # the smallest value. A paired reduction loses a different bit.
            high = np.intersect1d(inputs, -inputs).max()
            small = inputs.ravel()[np.argmin(abs(inputs))]
            for a, v in zip(data, (high, small, -high, small), strict=True):
                a[:, 0] = v
        ref = data[0].astype(np.float32)
        for a in data[1:]:
            ref += a
        total = ref.astype(np.float16)
        if cards == 4 and rows == 28:
            a, b, c, d = (x.astype(np.float32) for x in data)
            assert np.any(total != ((a+b)+(c+d)).astype(np.float16))
        buffers, calls = [], []
        for rank, r in enumerate(readers):
            r.select()
            buf = Room(r.card, data[rank])
            buffers.append(buf)
            calls.append(r.links.door(name, cards=cards, rank=rank, stride=stride, rows=rows,
                                      width=WIDTH, hidden=buf, **fields))
        if not full and epoch == 1:
            readers[0].select()
            uneven = readers[0].links.door(name, cards=cards, rank=0, stride=stride, rows=rows-1,
                                            width=WIDTH, hidden=buffers[0], **fields)
            try:
                uneven()
            except RuntimeError as error:
                assert "equal" in str(error), error
            else:
                raise AssertionError("accepted an uneven row split")
        for r, launch in zip(readers, calls, strict=True):
            r.select()
            launch()
        for rank, r in enumerate(readers):
            r.select()
            r.card.wait()
            box = r.box.get()
            fault, _, generation = struct.unpack_from("<IIQ", box)
            assert (fault, generation) == (0, epoch), (rank, fault, generation)
            take = slice(None) if full else slice(rank*part, (rank+1)*part)
            expected = data[rank].copy()
            expected[take] = total[take]
            actual = buffers[rank].get()
            if args.spoil and rank == cards-1 and epoch == 3:
                actual.view(np.uint16)[-1, -1] ^= 1
            same(f"{name} {rank} result", actual, expected)
            if compact:
                same("live projection input", box[end:], projected)
            slots = box[256:end].view(np.float16).reshape(2, cards-1, extent, WIDTH)
            for sender in range(cards):
                if sender != rank:
                    mail = slots[epoch % 2, sender - (sender > rank)]
                    sent = data[sender][take]
                    same(f"{sender} to {rank}", mail[:len(sent)], sent)
                    assert not mail[len(sent):].view(np.uint16).any(), "sent unowned rows"
            buffers[rank].free()
        sent_rows = rows if full else part
        print(name, cards, rows, "stride", stride, "epoch", epoch, "bytes per sender", (cards-1)*sent_rows*WIDTH*2)
    for r in readers[:args.devices]:
        r.select()
        for other in readers[:args.devices]:
            if r.device != other.device:
                r.card("cuCtxDisablePeerAccess", other.context)
    for r in readers:
        r.select()
        r.box.free()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("captures", type=Path)
    parser.add_argument("--devices", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--spoil", action="store_true")
    args = parser.parse_args()
    inputs = np.concatenate([np.load(args.captures / f"layer{i}.npz")["hidden"] for i in (5, 15, 29)])
    assert inputs.shape == (18, WIDTH) and inputs.dtype == np.float16
    if args.devices <= 2:
        check(args, inputs, 2, 14)
    check(args, inputs, 4, 28)
    check(args, inputs, 4, 4092)
    if not args.full:
        check(args, inputs, 4, 4092, compact=True)
