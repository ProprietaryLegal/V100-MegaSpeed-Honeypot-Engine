# SPDX-License-Identifier: Apache-2.0
"""Time the three GDP corrections while checking each saved matrix and raw tap."""
from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
from compare import rows
from proof import gdp

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "kernels/test"))
from card import Card, Kind, Room


def alternating(card: Card, calls: list[Callable[[], None]], count: int, name: str, required: int) -> None:
    times: list[list[float]] = [[], []]
    for lap in range(4):
        for side in (lap % 2, 1 - lap % 2):
            times[side].append(round(card.microseconds(calls[side], 64 if count <= 8 else 4), 3))
    print(f"{name} {count} rows us before {times[0]} after {times[1]}", flush=True)
    if count == required and max(times[1]) >= min(times[0]) - np.ptp(times[0]):
        raise ValueError("INCONCLUSIVE: gain within old spread")


def residual(card: Card, libs: list[Kind], vectors: Path, count: int, spoil: bool) -> None:
    with np.load(vectors / "state_read_three.npz") as witness:
        take = np.arange(count) % len(witness["wide"])
        expected = witness["output"][take]
        data = dict(wide=witness["wide"][take], norm=witness["norm"], read=witness["read"],
                    output=np.full_like(expected, np.nan))
    mem = {k: Room(card, v) for k, v in data.items()}
    try:
        calls = [lib.door("read_three", rows=count, **mem) for lib in libs]
        results = []
        for call in calls:
            mem["output"].put(data["output"])
            call()
            card.wait()
            actual = mem["output"].get()
            rows("shortcut", actual, expected)
            results.append(actual.view(np.uint16))
        if spoil:
            results[1].flat[-1] ^= 1
        np.testing.assert_array_equal(*results)
        alternating(card, calls, count, "shortcut", 4)
        np.testing.assert_array_equal(mem["output"].get().view(np.uint16), results[0])
        for key in ("read", "norm", "wide"):
            np.testing.assert_array_equal(mem[key].get(), data[key])
    finally:
        for room in mem.values():
            room.free()


def replay(card: Card, libs: list[Kind], vectors: Path, count: int, spoil: bool, write: bool) -> None:
    with np.load(vectors / "state_gdp.npz") as witness:
        fields = {key: witness[key] for key in ("taps", "decay", "bias", "norm")}
        raw = witness["projected"]
        fields["projected"] = raw[np.arange(count) % len(raw)]
        state = np.zeros_like(witness["state"])
        tail = np.zeros_like(witness["tail"])
    heads = len(fields["decay"])
    outputs = []
    last = None
    for offset in range(0, count, 8):
        part = fields["projected"][offset:offset+8]
        y, s, t = gdp(**(fields | {"projected": part}), initial=last)
        outputs.append(y)
        last = s[9], t[9]
        if count <= 8:
            state[:], tail[:] = s, t
        else:
            state[1] = state[9] = s[9]
            tail[1] = tail[9] = t[9]
    expected = np.concatenate(outputs)
    saved = dict(state=state, tail=tail, output=expected)
    buffers = dict(state=np.zeros_like(state), tail=np.zeros_like(tail),
                   output=np.full_like(expected, np.nan),
                   conv=np.full((count, heads*704), np.nan, np.float16),
                   gated=np.full(expected.shape, np.nan, np.float32))
    mem = {k: Room(card, v) for k, v in (fields | buffers).items()}
    mem["banked"] = Room(card, np.array([0, count, 0, 1], np.int32))
    try:
        calls = [lib.door("gdp", rows=count, heads=heads, slots=1, groups=1, **mem) for lib in libs]
        baseline = {}
        for i, call in enumerate(calls):
            for name, value in buffers.items():
                mem[name].put(value)
            call()
            card.wait()
            for name in buffers:
                got = mem[name].get()
                if not np.isfinite(got).all():
                    raise ValueError(f"unwritten or nonfinite {name}")
                if name == "tail":
                    np.testing.assert_array_equal(got, tail)
                elif name in saved:
                    rows(name, got, saved[name])
                bits = got.view(np.uint8)
                if i == 0:
                    baseline[name] = bits
                else:
                    if spoil and name == "state":
                        bits[9].flat[-1] ^= 1
                    np.testing.assert_array_equal(bits, baseline[name], err_msg=name)
        alternating(card, calls, count, "GDP", 4 if write else 1024)
        for key, value in baseline.items():
            np.testing.assert_array_equal(mem[key].get().view(np.uint8), value, err_msg="timed " + key)
    finally:
        for room in mem.values():
            room.free()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("before", type=Path)
    cli.add_argument("after", type=Path)
    cli.add_argument("vectors", type=Path)
    cli.add_argument("--spoil", action="store_true")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--residual", action="store_true", help="time the three-stream shortcut")
    mode.add_argument("--write", action="store_true", help="time the short GDP program at four rows")
    args = cli.parse_args()
    gpu = Card(0)
    libraries = [Kind(gpu, path, "state") for path in (args.before, args.after)]
    if args.residual:
        for n in (4, 1, 8, 32, 128, 1024):
            residual(gpu, libraries, args.vectors, n, args.spoil)
    else:
        for n in (4, 1, 2, 3, 5, 6, 7, 8, 9) if args.write else (4, 1, 8, 9, 65, 128, 1024):
            replay(gpu, libraries, args.vectors, n, args.spoil, args.write)
