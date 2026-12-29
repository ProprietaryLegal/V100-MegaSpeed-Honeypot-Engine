# SPDX-License-Identifier: Apache-2.0
"""Exercise both Muse prompt doors on the full GLOBAL rank-zero capture.

PYTHONPATH=kernels/test python3 kernels/attention/compare_prompt.py CAPTURE OLD NEW
Use --time only on a V100. OLD and NEW are separate library directories.
--read follows one rank through 120,000 words in both pass sizes. Its timing
estimate covers the 13 full and 39 window attention calls per pass.
Default compares the first two prompt programs, whose wide passes agree
exactly. For the move to 96 keys use --fixed. All windows and short passes
must then match OLD bit for bit. Wide full attention must keep its bits
across cuts. In both modes neither FP64 error may increase.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from statistics import median

import numpy as np

from beside import NORM_EPS, SCORE_SCALE, angles
from card import Card, Kind
from edges import Memory


@dataclass(frozen=True)
class Pass:
    rows: int
    length: int
    heads: int
    window: bool

    @property
    def start(self) -> int:
        return self.length - self.rows

    @property
    def kind(self) -> str:
        return "window" if self.window else "all"


@dataclass(frozen=True)
class Data:
    q: np.ndarray
    gate: np.ndarray
    k: np.ndarray
    v: np.ndarray

    @classmethod
    def read(cls, folder: Path, case: Pass) -> Data:
        # GLOBAL captured K and V in logical order and Q after norm and turn.
        # Feed those queries through the entire new door, including its own norm.
        def part(name: str, heads: int) -> np.ndarray:
            path = folder / f"0.{0 if case.window else 3}.{name}"
            return np.memmap(path, np.float16, mode="r").reshape(131072, heads, 128)[:case.length]

        return cls(part("q", 8)[case.start:], part("gate", 8)[case.start:], part("k", 1), part("v", 1))

    def truth(self, case: Pass, rows: np.ndarray, turn: np.ndarray | None) -> np.ndarray:
        # Evaluate independently in FP64. Each 8-head set uses the same capture.
        q = self.q[rows].astype(np.float64)
        q /= np.sqrt((q * q).mean(-1, keepdims=True) + NORM_EPS)
        if turn is not None:
            c, s = np.split(turn[case.start + rows, None].astype(np.float64), 2, axis=-1)
            lo, hi = np.split(q, 2, axis=-1)
            q = np.concatenate((lo * c - hi * s, hi * c + lo * s), axis=-1)
        query = q.astype(np.float16).astype(np.float64).reshape(-1, 128)
        keys = self.k[:, 0].astype(np.float64)
        values = self.v[:, 0].astype(np.float64)
        scores = (query @ keys.T).reshape(len(rows), 8, -1) * SCORE_SCALE
        behind = case.start + rows[:, None] - np.arange(case.length)
        sees = (behind >= 0) & (behind < (2048 if case.window else case.length))
        scores = np.where(sees[:, None], scores, -np.inf)
        weights = np.exp(scores - scores.max(-1, keepdims=True))
        output = (weights @ values) / weights.sum(-1, keepdims=True)
        return output / (1 + np.exp(-self.gate[rows].astype(np.float64)))


def across(array: np.ndarray, heads: int, *, values: bool) -> np.ndarray:
    # Rotate heads within each copy of the captured rank. The second V head
    # has its columns reversed, so a mix-up between KV heads is observable.
    return np.concatenate([np.roll(array[:, :, ::-1] if values and i >= 2 else array, i, 1)
                           for i in range(heads // 8)], axis=1)


def compare(libs: list[Kind], folder: Path, case: Pass, laps: int, *, fixed: bool = False) -> tuple[float, float] | None:
    data = Data.read(folder, case)
    n, h, length = case.rows, case.heads, case.length
    kv = 2 if h == 32 else 1
    pages = (length + 15) // 16
    table = np.random.default_rng(length).permutation(pages).astype(np.int32)
    turn = angles(length) if case.window else None
    with Memory(libs[0]) as m:
        def paged(src: np.ndarray, *, values: bool) -> int:
            physical = np.full((pages * 16, kv, 128), np.nan, np.float16)
            at = np.arange(length)
            slots = table[at // 16] * 16 + at % 16
            physical[slots, :1] = src
            if kv == 2:
                physical[slots, 1:] = src[:, :, ::-1] if values else src
            return m.put(physical)

        fields = dict(rows=n, heads=h, kv_heads=kv, slots=pages * 16, pages=pages, expected=length, eps=NORM_EPS,
                      scale=SCORE_SCALE, length=m.put(np.array([length], np.int32)), table=m.put(table),
                      q=m.put(across(data.q, h, values=False)), gate=m.put(across(data.gate, h, values=True)),
                      keys=paged(data.k, values=False), values=paged(data.v, values=True), sums=m.empty(np.float32, 320, 16640))
        if turn is not None:
            fields.update(reach=length, positions=m.put(np.arange(case.start, length, dtype=np.int32)), angles=m.put(turn))
        outputs = [m.empty(np.float16, n, h, 128) for _ in libs]
        launches = [lib.door("prompt_" + case.kind, **fields, output=out) for lib, out in zip(libs, outputs)]
        for launch, out in zip(launches, outputs):
            m.fill(out)
            launch()
        old, new = [m.get(out) for out in outputs]
        if not np.isfinite(old).all() or not old.any():
            raise AssertionError(f"{case} inconclusive reference")
        different = old.view(np.uint16) != new.view(np.uint16)
        exact = (case.window or n <= 80) if fixed else n > 80
        if exact and different.any():
            loc = np.unravel_index(different.argmax(), different.shape)
            raise AssertionError(f"{case} changed {different.sum()} words, first {loc} {old[loc]} -> {new[loc]}")
        if not np.isfinite(new).all() or not new.any():
            raise AssertionError(f"{case} invalid output")
        if laps:
            samples: list[list[float]] = [[], []]
            for launch in launches:
                launch()
            for lap in range(laps):
                for i in ((0, 1) if lap % 2 == 0 else (1, 0)):
                    samples[i].append(m.card.microseconds(launches[i], 1))
            pair = median(samples[0]), median(samples[1])
            times = " ".join(f"{us:.2f}" for us in pair)
            detail = " ".join(",".join(f"{us:.2f}" for us in run) for run in samples)
            print(case.kind, n, h, case.start, "us", times, "laps", detail, flush=True)
            return pair
        else:
            rows = np.unique([0, min(1, n - 1), n // 2, n - 1])
            ref = across(data.truth(case, rows, turn), h, values=True)
            old_error, error = [np.abs(a[rows] - ref) for a in (old, new)]
            if not np.isfinite(error).all():
                raise AssertionError(f"{case} nonfinite output or error")
            if error.max() > old_error.max() or error.mean() > old_error.mean():
                raise AssertionError(f"{case} FP64 max/mean increased from {old_error.max()}, {old_error.mean()} "
                                     f"to {error.max()}, {error.mean()}")
            # Leave the physical pages and absolute positions in place. Move
            # across a whole wave and its remainder, and start inside a pair.
            cuts: set[tuple[int, int]] = set()
            if n <= 80:
                cuts = {(0, 1), (n - 1, n), (0, min(65, n)), (n // 3, n)}
            elif fixed and not case.window:
                cuts = {(0, 81), (n - 81, n), (0, min(n, 300)), (max(0, n - 768), n),
                        (1, min(1001, n)), (13, min(n, 1293)), (n // 2, n)}
            for start, end in sorted(cuts):
                if n <= 80 or 81 <= end - start < n:
                    size = end - start
                    dst = m.empty(np.float16, size, h, 128)
                    use = case.start + end
                    part = dict(fields, rows=size, expected=use, length=m.put(np.array([use], np.int32)))
                    for name in ("q", "gate"):
                        part[name] += start * 2 * h * 128
                    if turn is not None:
                        part["positions"] += start * 4
                    m.fill(dst)
                    libs[1].door("prompt_" + case.kind, **part, output=dst)()
                    if not np.array_equal(new[start:end].view(np.uint16), m.get(dst).view(np.uint16)):
                        raise AssertionError(f"{case} changed across cut {start}..{end}")
            print(case.kind, n, h, length, old.nbytes, "bytes, changes", different.sum(),
                  "FP64 old/new max/mean", old_error.max(), old_error.mean(), error.max(), error.mean(), flush=True)
            return None


def replay(libs: list[Kind], folder: Path, width: int, laps: int, *, fixed: bool = False) -> None:
    print("width", width, flush=True)
    seconds = [0.0, 0.0]
    for start in range(0, 120000, width):
        stop = min(start + width, 120000)
        for window, layers in ((False, 13), (True, 39)):
            times = compare(libs, folder, Pass(stop - start, stop, 8, window), laps, fixed=fixed)
            if times is not None:
                for i, us in enumerate(times):
                    seconds[i] += us * layers / 1e6
    if laps:
        print("ESTIMATE attention seconds for one rank, old and new", *seconds, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("old", type=Path)
    parser.add_argument("new", type=Path)
    parser.add_argument("--time", action="store_true")
    parser.add_argument("--fixed", action="store_true", help="compare the 64-key program with fixed 96-key groups")
    shapes_to_try = parser.add_mutually_exclusive_group()
    shapes_to_try.add_argument("--small", action="store_true")
    shapes_to_try.add_argument("--read", action="store_true")
    args = parser.parse_args()
    if args.old.samefile(args.new):
        parser.error("two different builds required")
    card = Card(0)
    if args.time and "V100" not in card.name:
        parser.error("timings require a V100")
    libs = [Kind(card, path, "attention") for path in (args.old, args.new)]
    laps = 5 if args.time else 0
    if args.read:
        for width in (4096, 8192):
            replay(libs, args.capture, width, laps, fixed=args.fixed)
        return
    for h in (8, 16, 32):
        for window in (False, True):
            if args.time:
                shapes = [(4096, 4096 + n) for n in (30000, 60000, 120000)]
                if not args.small:
                    shapes.extend([(4096, 4096), (2048, 62048), (8192, 124000), (300, 30300), (1000, 31000)])
            elif args.small:
                shapes = [(81, 2048), (1280, 2048), (4096, 34096)]
            else:
                shapes = [(1, 2048), (7, 2049), (9, 2111), (16, 2112), (63, 2113), (80, 4095), (81, 4096),
                          (65, 2048), (65, 30000), (80, 60000), (80, 124000),
                          # Correcting only the largest weights raised the maximum error on these cuts.
                          (32, 34096), (65, 120000), (9, 123999), (80, 16001),
                          (300, 30000), (768, 7679), (1000, 100001), (1280, 2048), (1280, 94000), (2048, 62048),
                          (4096, 4096), (4096, 34096), (4096, 64096), (4096, 124096), (8192, 124000)]
            for n, length in shapes:
                compare(libs, args.capture, Pass(n, length, h, window), laps, fixed=args.fixed)


if __name__ == "__main__":
    main()
