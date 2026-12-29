# SPDX-License-Identifier: Apache-2.0
"""Measure Muse gate and up, adding one cost at a time. See ladder.cu for the build.

python3 -B kernels/multiply/ladder/ladder.py MULTIPLY_DIR rank0.hpk ladder.ptx [--tiny]
On a single idle V100 use ladder.cubin and --measure. Redirect stdout to keep the 50 ms samples.
"""
from __future__ import annotations

import argparse
import ctypes as C
import json
import math
import statistics
import struct
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tall_watts import MIDDLE, WIDTH, Card, Energy, Kind, Rooms
from beside import unpacked

STEPS = ("a", "b", "c", "d", "rows", "e", "f")
FORMS = ("packed", "half")
Work = Callable[[], None]


def inputs(pack: Path, rows: int, width: int, columns: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[float, float]]:
    """Real rows of Muse's embedding table and the two layer-zero matrices, in pack order."""
    with pack.open("rb") as f:
        magic, version, size = struct.unpack("<8sII8x", f.read(24))
        assert magic == b"HONEYPK\0" and version == 1
        head = json.loads(f.read(size))
    assert head["family"] == "muse_glimmer" and head["cards"] == 1
    start = (24 + size + 2097151) & -2097152
    tensors = {t["name"]: t for t in head["tensors"]}

    def read(name: str, layout: str, count: int) -> np.ndarray:
        t = tensors[name]
        assert t["layout"] == layout and count <= t["bytes"]
        return np.fromfile(pack, np.uint8, count, offset=start + t["offset"])

    embed = "embed_tokens.weight"
    assert tensors[embed]["shape"][1] == WIDTH
    code = read(embed, "nvfp4_rows", rows * WIDTH // 2).reshape(rows, -1)[:, :width // 2]
    scales = read(embed + "_scale", "nvfp4_rows_scales", rows * WIDTH // 16).reshape(rows, -1)[:, :width // 16]
    assert scales.max() <= 126
    levels = np.array([0., .5, 1., 1.5, 2., 3., 4., 6.])
    levels = np.r_[levels, -levels]
    e, m = np.divmod(np.arange(127), 8)
    scale = np.where(e == 0, m * 2.**-9, (1 + m / 8) * 2.**(e - 7))
    table = (scale[:, None] * float(tensors[embed]["global_scale"]) * levels).astype(np.float16)
    x = np.empty((rows, width), np.float16)
    for side in range(2):
        x[:, side::2] = table[scales.repeat(8, axis=1), code >> (4 * side) & 15]

    def panels(scale_plane: bool) -> np.ndarray:
        parts = []
        for name in names:
            assert tensors[name]["shape"] == [MIDDLE, WIDTH]
            suffix, layout, group = ("_scale", "qpn2_scales", 1) if scale_plane else ("", "qpn2", 8)
            data = read(name + suffix, layout, columns * WIDTH // 16 * group)
            parts.append(data.reshape(columns // 32, WIDTH // 16, 32 * group)[:, :width // 16])
        return np.concatenate(parts).reshape(2 * columns, -1)

    names = ("layers.0.mlp.gate_proj.weight", "layers.0.mlp.up_proj.weight")
    return x, panels(False), panels(True), (float(tensors[names[0]]["global_scale"]), float(tensors[names[1]]["global_scale"]))


class Numbers:
    """Check raw dots before SiLU and the final rounded result independently of the CUDA code."""

    def __init__(self, x: np.ndarray, codes: np.ndarray, scales: np.ndarray, by: tuple[float, float]) -> None:
        height, width = x.shape
        columns = len(codes) // 2
        self.r = np.unique([0, 16, 64, height // 2, height - 16])
        self.c = np.array([0, 16, columns // 2 - 16, columns // 2, columns - 16])
        both = np.r_[self.c, self.c + columns]
        self.at = np.ix_(self.r // 16, both // 16)
        w = unpacked(codes, scales, both)
        self.dots: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for step in STEPS[:-1]:
            left = x[self.r % 128 if step == "d" else self.r].astype(np.float64)
            k = 8 if step == "a" else 32
            if step in ("a", "b", "c"):
                left = np.tile(left[:, :k], width // k)
            right = w if step == "e" else np.tile(w[:, :k], width // k)
            # Each group of four terms contributes a truncation in the FP32 sum.
            dot = left @ right.T
            bound = (width // 4) * 2.**-23 * (abs(left) @ abs(right).T)
            self.dots[step] = dot, bound
        dot, bound = self.dots["e"]
        factors = np.repeat(by, len(self.c))
        gate, up = np.hsplit(dot * factors, 2)
        dg, du = np.hsplit(bound * factors, 2)
        self.exact = gate / (1 + np.exp(-gate)) * up
        # |SiLU'| < 1.1. Allow for the final half rounding and float scale and activation.
        self.limit = 1.1 * dg * (abs(up) + du) + abs(gate) * du + 2.**-20 * abs(gate * up)
        self.limit += abs(np.spacing(self.exact.astype(np.float16)).astype(np.float64)) / 2

    def check(self, step: str, values: np.ndarray) -> None:
        assert np.isfinite(values).all() and np.any(values), f"{step}: missing, nonfinite or all zero"
        if step == "f":
            error = abs(values[np.ix_(self.r, self.c)] - self.exact)
            limit = self.limit
        else:
            dot, limit = self.dots[step]
            error = abs(values[self.at] * 128. - dot)
        assert np.any(limit > 0) and (error <= limit).all(), f"{step}: FP64 error exceeds bound by {(error - limit).max()}"


class Product(C.Structure):
    _fields_ = [(name, C.c_void_p) for name in ("codes", "scales", "input", "expanded", "output", "dots")] + [
        ("gate", C.c_float), ("up", C.c_float), ("height", C.c_int), ("width", C.c_int),
        ("columns", C.c_int), ("slab", C.c_int), ("increment", C.c_uint)]


def launch(card: Card, module: C.c_void_p, name: str, product: Product, blocks: int) -> Work:
    kernel = C.c_void_p()
    card("cuModuleGetFunction", C.byref(kernel), module, name.encode())
    args = (C.c_void_p * 1)(C.addressof(product))

    def run() -> None:
        card("cuLaunchKernel", kernel, blocks, 1, 1, 256, 1, 1, 0, card.queue, args, None)
    return run


class Meter(Energy):
    def number(self, name: str, *args: int) -> int:
        value = C.c_uint()
        self.call("nvmlDeviceGet" + name, self.device, *args, C.byref(value))
        return value.value

    def interval(self, card: Card, work: Work, pieces: int) -> tuple[float, float, float]:
        # Measure the counter strictly inside continuous work. Reading it after the last event can
        # charge idle time to the kernel if this process loses its CPU at the end of a batch.
        # Size the queue from the SXM2 peak in docs/v100/architecture.md. A slow pilot on a
        # busy host would otherwise shorten the measured batch. Only CUDA decides when it ends.
        edge = 5
        minimum = 1.1 / pieces
        flops = 2 * 4096 * WIDTH * (2 * MIDDLE) // pieces
        count = math.ceil((minimum + 2 * edge * .05) * 125.e12 / flops)
        card.microseconds(work, 16)
        card("cuEventRecord", card.start, card.queue)
        for _ in range(count):
            work()
        card("cuEventRecord", card.stop, card.queue)
        card("cuEventSynchronize", card.start)
        start = time.monotonic()
        readings: list[tuple[float, int, int, float, int]] = []
        due = start
        while True:
            time.sleep(max(0., due - time.monotonic()))
            begin = time.monotonic()
            counter = self.read()
            end = time.monotonic()
            # Seconds at the middle of the read, SM MHz, mW, read latency in seconds, cumulative mJ.
            sample = (round((begin + end) / 2 - start, 6), self.number("ClockInfo", 1),
                      self.number("PowerUsage"), round(end - begin, 6), counter)
            status = card.cuda.cuEventQuery(card.stop)
            if status == 0:
                break
            if status != 600:  # CUDA_ERROR_NOT_READY proves this sample was inside the batch.
                raise RuntimeError(f"cuEventQuery returned {status}")
            readings.append(sample)
            due = start + .050 * (1 + math.floor((time.monotonic() - start) / .050))
        if len(readings) < 2 * edge:
            raise RuntimeError(f"inconclusive: only {len(readings)} samples inside the event pair")
        ms = C.c_float()
        card("cuEventElapsedTime", C.byref(ms), card.start, card.stop)
        elapsed = ms.value * 1000 / count
        # NVML can block behind a driver call on a different card. Choose the most precisely
        # timestamped reading at each end, without looking at its energy, clock or power.
        first = min(readings[:edge], key=lambda sample: sample[3])
        last = min(readings[-edge:], key=lambda sample: sample[3])
        wall = last[0] - first[0]
        uncertainty = first[3] + last[3]
        energy = last[4] - first[4]
        print(count, round(elapsed, 3), energy, round(wall, 6), round(uncertainty, 6),
              json.dumps(readings, separators=(",", ":")), flush=True)
        if energy <= 0 or elapsed <= 0 or not minimum <= wall <= ms.value / 1000 or uncertainty > .02 * wall:
            raise RuntimeError("inconclusive energy counter interval")
        # Counter mJ/s in the hot interior × event seconds per launch.
        return elapsed, energy / wall * elapsed * 1.e-6, statistics.mean(sample[1] for sample in readings)


def measure(card: Card, original: Work, expand: list[Work], calls: dict[tuple[str, str], list[Work]]) -> None:
    meter = Meter(card)
    laps: dict[str, list[tuple[float, float, float]]] = {}
    try:
        limit = meter.number("EnforcedPowerLimit")
        if limit != 185000:
            raise RuntimeError(f"inconclusive: expected 185 W, found {limit} mW")
        print("MEASURED", time.strftime("%FT%TZ", time.gmtime()), card.name, limit, "mW limit", flush=True)
        card.microseconds(original, 40)

        def whole() -> None:
            for slab in range(2):
                expand[slab]()
                calls["half", "f"][slab]()

        def lap(name: str, jobs: list[Work]) -> None:
            us = mj = clock = 0.
            for slab, work in enumerate(jobs):
                if name in ("half_e", "half_f"):
                    expand[slab]()
                print("samples", name, len(laps.get(name, [])) + 1, slab, end=" ", flush=True)
                elapsed, energy, mhz = meter.interval(card, work, len(jobs))
                us += elapsed
                mj += energy
                clock += mhz
            mhz = clock / len(jobs)
            laps.setdefault(name, []).append((us, mj, mhz))
            print(f"lap {len(laps[name])} {name} {us:.2f} us {mj:.2f} mJ {mhz:.1f} MHz {1000*mj/us:.2f} W", flush=True)

        for reverse in (False, True, True, False):
            for step in STEPS[::-1] if reverse else STEPS:
                for form in FORMS[::-1] if reverse else FORMS:
                    lap(form + "_" + step, calls[form, step])
            if reverse:
                lap("expanded_pass", [whole])
                lap("door", [original])
            else:
                lap("door", [original])
                lap("expanded_pass", [whole])
    finally:
        meter.call("nvmlShutdown")

    print("mean of four laps, per product: us mJ MHz, increment mJ and % of f")
    for form in FORMS:
        previous = 0.
        total = statistics.mean(mj for _, mj, _ in laps[form + "_f"])
        for step in STEPS:
            name = form + "_" + step
            us, mj, mhz = map(statistics.mean, zip(*laps[name]))
            print(f"{name} {us:.2f} {mj:.2f} {mhz:.1f} {mj - previous:+.2f} {100 * (mj - previous) / total:+.2f}%")
            previous = mj
    for name in ("door", "expanded_pass"):
        us, mj, mhz = map(statistics.mean, zip(*laps[name]))
        print(f"{name} {us:.2f} {mj:.2f} {mhz:.1f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "pack", "module"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--tiny", action="store_true", help="one block per slab for sanitizer checks")
    parser.add_argument("--measure", action="store_true", help="four hot laps per rung, on a V100 at 185 W")
    args = parser.parse_args()
    if args.measure and (args.tiny or args.module.suffix != ".cubin"):
        parser.error("measure the full native cubin only")
    if not __debug__:
        parser.error("run with assertions enabled")
    height, width, columns = (128, 128, 256) if args.tiny else (4096, WIDTH, MIDDLE)
    x, codes, scales, by = inputs(args.pack, height, width, columns)
    numbers = Numbers(x, codes, scales, by)
    card = Card(0)
    devices = C.c_int()
    card("cuDeviceGetCount", C.byref(devices))
    assert devices.value == 1, "pin one card"
    if args.measure and "V100" not in card.name:
        parser.error("timing requires a V100")
    base = Kind(card, args.folder.resolve(), "multiply")
    with Rooms(card) as room:
        g, s, a = room(codes), room(scales), room(x[::-1].copy())
        blank = np.full((height, columns), np.nan, np.float16)
        y = room(blank)
        original = base.door("tall_silu", rows=height, width=width, columns=columns, scale=by,
                             input=a, codes=g, scales=s, output=y)
        original()
        card.wait()
        reference = y.get()[::-1].copy()
        numbers.check("f", reference)
        print(card.name, "original, rows reversed, FP64 checked", flush=True)
        a.put(x)
        module = C.c_void_p()
        card("cuModuleLoad", C.byref(module), bytes(args.module))
        half = room.empty(np.float16, columns, width)
        assert half.bytes <= 300_000_000
        empty = np.full((height // 16, 2 * columns // 16), np.nan, np.float32)
        dots = room(empty)
        pieces = [Product(g.at, s.at, a.at, half.at, y.at, dots.at, *by, height, width, columns, slab, 0)
                  for slab in range(2)]
        blocks = height // 128 * (columns // 256)
        expand = [launch(card, module, "expand", p, columns // 256 * (width // 32)) for p in pieces]
        calls: dict[tuple[str, str], list[Work]] = {}
        for form in FORMS:
            for step in STEPS:
                name = form + "_" + step
                pair = [launch(card, module, name, p, blocks) for p in pieces]
                calls[form, step] = pair
                result, fill = (y, blank) if step == "f" else (dots, empty)
                result.put(fill)
                for slab in range(2):
                    if form == "half" and step in ("e", "f"):
                        expand[slab]()
                    pair[slab]()
                card.wait()
                got = result.get()
                numbers.check(step, got)
                if step == "f":
                    np.testing.assert_array_equal(got.view(np.uint16), reference.view(np.uint16))
                print(name, got.size, "checked", flush=True)
        if args.measure:
            measure(card, original, expand, calls)
        card("cuModuleUnload", module)


if __name__ == "__main__":
    main()
