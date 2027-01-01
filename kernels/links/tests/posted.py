# SPDX-License-Identifier: Apache-2.0
"""Check the four outputs and their sum against ordinary OB and the six-route join.

Use CUDA_DEVICE_MAX_CONNECTIONS=32. A single V100 measures the two
producers separately with local destinations. Peer traffic needs a board.
"""
import argparse
from collections.abc import Callable
from pathlib import Path
import struct
import sys

import numpy as np

from sum_rows import Reader, WIDTH
from features import Kind, Room, same

sys.path.insert(0, str(Path(__file__).parents[2] / "experts/test"))
from product_pairs import pairs  # noqa: E402


def four_queues(readers: list[Reader], produce: list[Callable[[], None]],
                reduce: list[Callable[[], None]]) -> Callable[[], None]:
    """Bracket one complete step across four queues on the same card."""
    assert all(r.device == 0 for r in readers)
    first = readers[0].card

    def step() -> None:
        for send, add in zip(produce, reduce, strict=True):
            send()
            add()
        # All reductions finish before the timer on the first queue stops.
        for r in readers[1:]:
            first("cuEventRecord", r.card.stop, r.card.queue)
            first("cuStreamWaitEvent", first.queue, r.card.stop, 0)

    return step


def check(args: argparse.Namespace, layer: dict[str, np.ndarray], planes: dict[str, np.ndarray],
          rows: int, ob: bool) -> None:
    part = (rows + 3) // 4
    stride = part * WIDTH * 2
    full = args.times and rows in (1024, 3623)
    capacity = rows * WIDTH * 2 if full else stride
    readers = [Reader(args.folder, rank % args.devices, 256 + 6 * capacity) for rank in range(4)]
    for r in readers[:args.devices]:
        r.select()
        for other in readers[:args.devices]:
            if r.device != other.device:
                r.card("cuCtxEnablePeerAccess", other.context, 0)

    boxes = {f"box{i}": r.box for i, r in enumerate(readers)}
    name = "OB" if ob else "six routes plus shared"
    ordinary, posted, finish, outputs, want = [], [], [], [], []
    original, send_rows = [], []
    storage: list[list[Room]] = [[] for _ in readers]
    for rank, r in enumerate(readers):
        r.select()

        def room(values: np.ndarray) -> Room:
            result = Room(r.card, np.ascontiguousarray(values))
            storage[rank].append(result)
            return result

        fields = dict(rank=rank, cards=4, stride=stride, rows=rows, **boxes)
        ref = room(np.full((rows, WIDTH), np.nan, np.float16))
        local = room(np.full((part, WIDTH), np.nan, np.float16))
        outputs.append(local)
        if ob:
            kind = Kind(r.card, args.folder, "attention")
            x = np.resize(np.roll(planes["query"], rank, axis=0), (rows, 2048))
            inputs = dict(input=room(x), matrix=room(np.resize(planes["oa"], (2048, WIDTH))))
            call = kind.door("latent_prompt_product", rows=rows, inner=2048, columns=WIDTH,
                             groups=1, **inputs, output=ref)
            form = "latent_prompt_output"
        else:
            kind = Kind(r.card, args.folder, "experts")
            hidden = np.roll(layer["hidden"], rank, axis=0)
            inputs = dict(routes=room(np.resize(hidden, (rows * 6, WIDTH))),
                          shared=room(np.resize(hidden[::-1], (rows, WIDTH))),
                          gains=room(np.resize(layer["weights"], (rows, 6))),
                          ids=None, places=None)
            call = kind.door("flash_join", rows=rows, **inputs, output=ref)
            form = "flash_join_post"
        call()
        r.card.wait()
        expected = ref.get()
        assert np.isfinite(expected).all() and np.ptp(expected) > 0
        want.append(expected)
        ordinary.append(call)
        original.append(ref)
        if full:
            send_rows.append(r.links.door("sum", **(fields | dict(stride=capacity)), width=WIDTH, hidden=ref))
        elif args.times and rows == 4092:
            send_rows.append(r.links.door("sum_rows", **fields, width=WIDTH, hidden=ref))
        posted.append(kind.door(form, **fields, **inputs, output=local))
        finish.append(r.links.door("sum_posted", **fields, hidden=local))
        if rank == 0:
            for door, extra, lib in ((form, dict(output=local, **inputs), kind),
                                     ("sum_posted", dict(hidden=local), r.links)):
                try:
                    lib.door(door, **(fields | dict(stride=stride-16)), **extra)()
                except RuntimeError as error:
                    assert "slot" in str(error), error
                else:
                    raise AssertionError(f"{door} took a short slot")
    total = want[0].astype(np.float32)
    for a in want[1:]:
        total += a
    total = total.astype(np.float16)
    assert not np.array_equal(want[0], want[1])
    for epoch in (1, 2, 3):
        # An omitted store on reuse must fail even with the same inputs.
        # Leave the other bank and the generation stamps untouched.
        for r, result in zip(readers, outputs, strict=True):
            r.select()
            result.put(np.full((part, WIDTH), np.nan, np.float16))
            r.box._up(r.box.at + 256 + (epoch & 1) * 3 * stride,
                      np.full((3, part, WIDTH), np.nan, np.float16))
        for r, send, reduce in zip(readers, posted, finish, strict=True):
            r.select()
            send()
            reduce()
        for rank, r in enumerate(readers):
            r.select()
            r.card.wait()
            box = r.box.get()
            fault, _, generation = struct.unpack_from("<IIQ", box)
            assert (fault, generation) == (0, epoch), (rank, fault, generation)
            take = slice(rank * part, (rank+1) * part)
            live = len(total[take])
            def check_rows(label: str, values: np.ndarray, expected: np.ndarray) -> None:
                assert np.isnan(values[live:]).all(), f"{label} wrote past the last row"
                if live:
                    same(label, values[:live], expected[take])
            check_rows(f"{name} result {rank}", outputs[rank].get(), total)
            for sender in range(4):
                if sender != rank:
                    offset = 80 + (epoch & 1)*64 + sender*16
                    assert struct.unpack_from("<I", box, offset)[0] == (rows-1) << 16 | WIDTH
            slots = box[256:256 + 6*stride].view(np.float16).reshape(2, 3, part, WIDTH)
            for sender in range(4):
                if sender == rank:
                    continue
                mail = slots[epoch & 1, sender - (sender > rank)]
                if args.spoil and rank == 3 and sender == 2 and epoch == 3:
                    mail.view(np.uint16)[-1, -1] ^= 1
                check_rows(f"{name} {sender} to {rank}", mail, want[sender])
                other = slots[1 - (epoch & 1), sender - (sender > rank)]
                if epoch == 1:
                    assert not other.view(np.uint16).any(), "wrote both banks"
                else:
                    check_rows("previous bank", other, want[sender])
    print(name, rows, "three epochs, four local sums and twelve peer slots exact")
    if args.times and (full or rows == 4092):
        name += f" {rows}"
        readers[0].select()
        pairs(readers[0].card, name + " producer alone, local stores", ordinary[0], posted[0], 4)
        before = four_queues(readers, ordinary, send_rows)
        after = four_queues(readers, posted, finish)
        pairs(readers[0].card, name + " four queues including sum", before, after, 2)
        # One warmup and eight samples of two calls on each side.
        for rank, r in enumerate(readers):
            fault, _, generation = struct.unpack_from("<IIQ", r.box.get())
            assert (fault, generation) == (0, 3 + 2*9*2), (rank, fault, generation)
            take = slice(rank * part, (rank+1) * part)
            same("timed separate", original[rank].get()[take], total[take])
            same("timed posted", outputs[rank].get()[:len(total[take])], total[take])
            if full:
                same("timed full sum", original[rank].get(), total)
    for r in readers[:args.devices]:
        r.select()
        for other in readers[:args.devices]:
            if r.device != other.device:
                r.card("cuCtxDisablePeerAccess", other.context)
    for r, keep in zip(readers, storage, strict=True):
        r.select()
        r.box.free()
        for buf in keep:
            buf.free()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("captures", type=Path)
    parser.add_argument("attention", type=Path)
    parser.add_argument("--devices", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--spoil", action="store_true")
    parser.add_argument("--times", action="store_true")
    args = parser.parse_args()
    if args.times and args.devices != 1:
        parser.error("--times requires one V100 with four queues")
    with np.load(args.captures / "layer5.npz") as layer, np.load(args.attention / "input.npz") as planes:
        data = {k: layer[k] for k in ("hidden", "weights")}
        dense = {k: planes[k] for k in ("oa", "query")}
        for ob in (True, False):
            for rows in (8, 9, 10, 11, 43, 513, 514, 515, 516, 1024, 3623, 4089, 4092):
                check(args, data, dense, rows, ob)
