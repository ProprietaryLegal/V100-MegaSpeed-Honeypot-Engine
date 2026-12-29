# SPDX-License-Identifier: Apache-2.0
"""Replay layer five across expert sharing patterns on the same device."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "kernels/test"))
from card import Card, Kind, Room
sys.path.insert(0, str(root / "crates/nano/tests"))
from compare import rows


def equal(found: np.ndarray, expected: np.ndarray) -> None:
    assert found.size and np.isfinite(found).all()
    np.testing.assert_array_equal(found.view(np.uint16), expected.view(np.uint16))


def spoil(expected: np.ndarray) -> None:
    for j in (0, expected.size // 2, expected.size - 1):
        faulty = expected.copy()
        faulty.view(np.uint16).flat[j] ^= 1
        try:
            equal(faulty, expected)
        except AssertionError:
            continue
        raise AssertionError(f"missed changed value at {j}")


def router(card: Card, arms: list[Kind], vectors: Path) -> None:
    with np.load(vectors / "experts_choose_ten.npz") as data:
        sizes = (9, 12, 15, 16, 17, 24, 25, 31, 32, 48, 63, 64)
        for n, tied in [(n, False) for n in sizes] + [(n, True) for n in (9, 16, 24, 25)]:
            take = np.arange(n)[::-1] % len(data["ids"])
            ids = data["ids"][take]
            gains = data["gains"][take]
            state = dict(shortcut=data["shortcut"][take], gate=data["gate"], bias=data["bias"],
                         ids=np.full_like(ids, -1), gains=np.full_like(gains, np.nan))
            if tied:
                # Repeat a captured expert on either side of the dispatch boundary.
                winner = int(ids[0, 0])
                for name in ("gate", "bias"):
                    state[name] = np.repeat(state[name][winner:winner+1], 512, axis=0)
                ids = np.broadcast_to(np.arange(10), ids.shape)
                gains = np.full_like(gains, 3.16 / 10)
            memory = {k: Room(card, v) for k, v in state.items()}
            try:
                scores = []
                for arm in arms:
                    for name in ("ids", "gains"):
                        memory[name].put(state[name])
                    arm.door("choose_ten", rows=n, **memory)()
                    card.wait()
                    np.testing.assert_array_equal(memory["ids"].get(), ids)
                    values = memory["gains"].get()
                    if tied:
                        np.testing.assert_allclose(values, gains, rtol=1e-6)
                    else:
                        rows(f"router {n}", values, gains)
                    scores.append(values)
                equal(*scores)
            finally:
                for room in memory.values():
                    room.free()
    print("Router IDs and gain bits exact across twelve batch sizes and four all-tie cases", flush=True)


def replay(old: Path, new: Path, data: dict[str, np.ndarray], vectors: Path, time: bool) -> None:
    card = Card(0)
    if time and "V100" not in card.name:
        raise ValueError("timing requires a V100")
    arms = [Kind(card, path, "experts") for path in (old, new)]
    router(card, arms, vectors)
    planes = {}
    for name in ("w1", "s1", "w2", "s2"):
        w = data[name]
        plane = np.zeros((512, *w.shape[1:]), np.uint8)
        plane[data["active"]] = w
        planes[name] = Room(card, plane)

    for n in (4, 8, 9, 12, 16, 24, 31, 32, 33, 48, 63, 64):
        for pattern in ("cycle", "reverse", "same"):
            take = np.arange(n) % len(data["ids"])
            if pattern == "reverse":
                take = take[::-1]
            if pattern == "same":
                take.fill(0)
            inputs = {k: data[k][take] for k in ("ids", "x", "gains")}
            buffers = {"mid": np.full((n, 10, 1024), np.nan, np.float16),
                       "output": np.full((n, 768), np.nan, np.float16)}
            rooms = {k: Room(card, value) for k, value in (inputs | buffers).items()}
            try:
                calls = [lib.door("latent", rows=n, width=1024, **planes, **rooms) for lib in arms]
                baseline = {}
                for i, call in enumerate(calls):
                    for key, value in buffers.items():
                        rooms[key].put(value)
                    call()
                    card.wait()
                    for key in buffers:
                        actual = rooms[key].get()
                        if not i:
                            baseline[key] = actual
                        else:
                            equal(actual, baseline[key])
                    for key, value in inputs.items():
                        np.testing.assert_array_equal(rooms[key].get(), value)
                rows(f"{pattern} {len(np.unique(inputs['ids']))} experts", actual, data["output"][take])
                if time and pattern == "cycle" and n >= 9:
                    times: list[list[float]] = [[], []]
                    for call in calls:
                        for _ in range(16):
                            call()
                    card.wait()
                    for lap in range(4):
                        for side in (lap % 2, 1 - lap % 2):
                            times[side].append(card.microseconds(calls[side], 16))
                    print(f"{n} rows, µs before {times[0]} after {times[1]}", flush=True)
                    if max(times[1]) >= min(times[0]) - np.ptp(times[0]):
                        raise ValueError(f"INCONCLUSIVE: {n} rows within old spread or slower")
            finally:
                for room in rooms.values():
                    room.free()
    for plane in planes.values():
        plane.get()
        plane.free()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("vectors", type=Path)
    parser.add_argument("--compare", type=Path, nargs=2, metavar=("OLD", "NEW"))
    parser.add_argument("--time", action="store_true")
    args = parser.parse_args()
    with np.load(args.vectors / "experts_latent.npz") as archive:
        captured = dict(archive)
    spoil(captured["output"])
    with np.load(args.vectors / "experts_choose_ten.npz") as gate:
        spoil(gate["gains"])
    print("Caught three flipped output bits and three flipped gain bits", flush=True)
    if args.compare:
        replay(*args.compare, captured, args.vectors, args.time)
    elif args.time:
        parser.error("--time requires --compare")
