# SPDX-License-Identifier: Apache-2.0
"""Time a hot Muse gate/up and down, with the card's energy counter over the same launches.

Pin a single, otherwise idle card. Use the complete libraries of two builds and a one-card rank0.hpk.
    python3 -B kernels/multiply/tall_watts.py OLD NEW PACK --rows 1024 2048 4096 --count 200
For a number check alone use --check. Run nvidia-smi at 50 ms alongside a timing.
"""
from __future__ import annotations

import argparse
import ctypes as C
import json
import struct
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "test"))
from beside import MIDDLE, WIDTH, Rooms, halves
from card import Card, Kind, Room


class Energy:
    """The cumulative counter in millijoules for CUDA device zero, even when pinned by UUID."""

    def __init__(self, card: Card) -> None:
        self.lib = C.CDLL("libnvidia-ml.so.1")
        self.call("nvmlInit_v2")
        bus = C.create_string_buffer(32)
        ordinal = C.c_int()
        card("cuDeviceGet", C.byref(ordinal), 0)
        card("cuDeviceGetPCIBusId", bus, len(bus), ordinal)
        self.device = C.c_void_p()
        self.call("nvmlDeviceGetHandleByPciBusId_v2", bus, C.byref(self.device))

    def call(self, name: str, *args: object) -> None:
        code = getattr(self.lib, name)(*args)
        if code:
            raise RuntimeError(f"{name} returned NVML error {code}")

    def read(self) -> int:
        mj = C.c_uint64()
        self.call("nvmlDeviceGetTotalEnergyConsumption", self.device, C.byref(mj))
        return mj.value


def weights(pack: Path, room: Rooms) -> tuple[Room, Room, tuple[float, float], Room, Room, float]:
    with pack.open("rb") as f:
        magic, version, size = struct.unpack("<8sII8x", f.read(24))
        assert magic == b"HONEYPK\0" and version == 1
        header = json.loads(f.read(size))
    assert header["family"] == "muse_glimmer" and header["cards"] == 1
    at = (24 + size + 2097151) & -2097152
    tensors = {t["name"]: t for t in header["tensors"]}
    gate, up, down = (f"layers.0.mlp.{p}_proj.weight" for p in ("gate", "up", "down"))

    def load(*names: str) -> Room:
        arrays = []
        for name in names:
            t = tensors[name]
            values = np.fromfile(pack, np.uint8, t["bytes"], offset=at + t["offset"])
            assert values.size == t["bytes"]
            arrays.append(values)
        return room(np.concatenate(arrays))

    assert tensors[gate]["shape"] == tensors[up]["shape"] == [MIDDLE, WIDTH]
    assert tensors[down]["shape"] == [WIDTH, MIDDLE]
    pair = float(tensors[gate]["global_scale"]), float(tensors[up]["global_scale"])
    return (load(gate, up), load(gate + "_scale", up + "_scale"), pair,
            load(down), load(down + "_scale"), float(tensors[down]["global_scale"]))


def measure(card: Card, power: Energy, work: Callable[[], None], rows: int, count: int) -> None:
    start = time.time()
    before = power.read()
    us = card.microseconds(work, count)
    mj = power.read() - before
    end = time.time()
    if mj <= 0 or us <= 0 or end <= start:
        raise RuntimeError(f"inconclusive counters, {mj} mJ, {us} us per call, {end - start} s elapsed")
    print(f"{start:.6f} {end:.6f} {us:.2f} us {mj / 1000:.3f} J {mj / count / rows:.6f} mJ/row "
          f"{mj / (end - start) / 1000:.2f} W", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("old", "new", "pack"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--rows", type=int, nargs="+", default=[4096])
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--laps", type=int, default=4)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if not all(81 <= r <= 8192 for r in args.rows) or args.laps < 1 or args.count < 1:
        parser.error("need 81..8192 rows and positive count and laps")
    card = Card(0)
    programs = [Kind(card, path.resolve(), "multiply") for path in (args.old, args.new)]
    power = None if args.check else Energy(card)
    print(card.name, args.old, args.new, args.count, "calls per lap", flush=True)
    with Rooms(card) as store:
        g, gs, by, d, ds, factor = weights(args.pack, store)
        for rows in args.rows:
            with Rooms(card) as room:
                x = room(halves(17, rows, WIDTH, scale=0.2))
                # Separate destinations so a missing store cannot inherit the other kernel's result.
                middle = [room(np.full((rows, MIDDLE), np.nan, np.float16)) for _ in programs]
                out = [room(np.full((rows, WIDTH), np.nan, np.float16)) for _ in programs]
                gates = [p.door("tall_silu", rows=rows, width=WIDTH, columns=MIDDLE, input=x, output=y,
                                codes=g, scales=gs, scale=by) for p, y in zip(programs, middle)]
                downs = [p.door("tall_plain", rows=rows, width=MIDDLE, columns=WIDTH, input=y, output=z,
                                codes=d, scales=ds, scale=factor) for p, y, z in zip(programs, middle, out)]
                for name, calls, values in (("gate", gates, middle), ("down", downs, out)):
                    for call in calls:
                        call()
                    card.wait()
                    a, b = (v.get() for v in values)
                    assert np.isfinite(a).all() and a.any()
                    np.testing.assert_array_equal(a.view(np.uint16), b.view(np.uint16))
                    print(name, rows, a.size, "equal halves", flush=True)
                if power:
                    for name, calls in (("gate", gates), ("down", downs)):
                        card.microseconds(calls[0], max(1, args.count // 4))
                        for lap in range(args.laps):
                            for i in (lap % 2, 1 - lap % 2):
                                print(name, rows, lap, i, end=" ", flush=True)
                                measure(card, power, calls[i], rows, args.count)
    if power:
        power.call("nvmlShutdown")


if __name__ == "__main__":
    main()
