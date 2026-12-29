# SPDX-License-Identifier: Apache-2.0
"""Replay the real layer 5 router and its selected experts, with guarded allocations."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from compare import rows

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "kernels/test"))
from card import Card, Kind, Room


def ties(card: Card, libraries: list[Kind], vectors: Path, spoil: bool) -> None:
    # Present the same recorded expert 512 times. Even if every score
    # ties, the ten lowest indices win in order, with equal shares.
    with np.load(vectors / "experts_choose_ten.npz") as data:
        first = int(data["ids"][0, 0])
        raw = dict(shortcut=data["shortcut"][:1],
                   gate=np.repeat(data["gate"][first:first+1], 512, axis=0),
                   bias=np.repeat(data["bias"][first:first+1], 512),
                   ids=np.full((1, 10), -1, np.int32), gains=np.full((1, 10), np.nan, np.float32))
    memory = {k: Room(card, v) for k, v in raw.items()}
    try:
        prior = []
        for lib in libraries:
            call = lib.door("choose_ten", rows=1, **memory)
            for _ in range(8):
                memory["ids"].put(raw["ids"])
                memory["gains"].put(raw["gains"])
                call()
                card.wait()
                ids = memory["ids"].get()
                if spoil and prior:
                    ids[0, 8:] = ids[0, 8:][::-1]
                np.testing.assert_array_equal(ids[0], np.arange(10), err_msg="tied ranks")
                gains = memory["gains"].get()
                np.testing.assert_allclose(gains, 3.16 / 10, rtol=1e-6)
                prior.append(gains.view(np.uint32))
                np.testing.assert_array_equal(prior[-1], prior[0])
        print("512 tied scores select IDs 0 through 9 with equal gains", flush=True)
    finally:
        for room in memory.values():
            room.free()


def replay(card: Card, libraries: list[Kind], vectors: Path, count: int, spoil: bool, read: bool, write: bool) -> None:
    with np.load(vectors / "experts_choose_ten.npz") as data:
        take = np.arange(count) % len(data["ids"])
        ids, gains = data["ids"][take], data["gains"][take]
        gate = dict(shortcut=data["shortcut"][take], gate=data["gate"], bias=data["bias"],
                    ids=np.full_like(ids, -1), gains=np.zeros_like(gains))
    with np.load(vectors / "experts_latent.npz") as data:
        width = data["w1"].shape[1]
        expected = data["output"][take]
        product = dict(x=data["x"][take], mid=np.empty((count, 10, width), np.float16),
                       output=np.zeros_like(expected))
        for name in ("w1", "s1", "w2", "s2"):
            matrix = data[name]
            product[name] = np.zeros((512, *matrix.shape[1:]), np.uint8)
            product[name][data["active"]] = matrix
    memory = {k: Room(card, v) for k, v in (gate | product).items()}
    try:
        choose = [lib.door("choose_ten", rows=count, **{k: memory[k] for k in gate}) for lib in libraries]
        work = [lib.door("latent", rows=count, width=width, ids=memory["ids"], gains=memory["gains"],
                         **{k: memory[k] for k in product}) for lib in libraries]
        original = {}
        for i in range(2):
            memory["ids"].put(gate["ids"])
            memory["gains"].put(gate["gains"])
            # Never allow an untouched lane to inherit the previous library's result.
            memory["mid"].put(np.full_like(product["mid"], np.nan))
            memory["output"].put(np.full_like(product["output"], np.nan))
            choose[i]()
            card.wait()
            np.testing.assert_array_equal(memory["ids"].get(), ids)
            rows("gains", memory["gains"].get(), gains)
            work[i]()
            card.wait()
            if not np.isfinite(memory["mid"].get()).all():
                raise ValueError("nonfinite or missing expert activation")
            rows("product", memory["output"].get(), expected)
            for key in ("ids", "gains", "mid", "output"):
                value = memory[key].get().view(np.uint8)
                if i == 0:
                    original[key] = value
                else:
                    if spoil and key == "gains":
                        value.flat[-1] ^= 1
                    np.testing.assert_array_equal(value, original[key], err_msg=key + " bytes")
        def pair(i: int):
            def run() -> None:
                choose[i]()
                work[i]()
            return run

        cases = [("latent", work)] if read or write else [("gate", choose), ("both", [pair(0), pair(1)])]
        for label, arms in cases:
            if write:
                # The first laps after changing kernels can move between
                # clock rates. Give each arm the same untimed work.
                for _ in range(3):
                    for arm in arms:
                        for _ in range(32 if count <= 8 else 4):
                            arm()
                        card.wait()
            times: list[list[float]] = [[], []]
            for lap in range(4):
                for side in (lap % 2, 1 - lap % 2):
                    times[side].append(card.microseconds(arms[side], 32 if count <= 8 else 4))
            print(f"{count} rows {label} us old {times[0]} new {times[1]}", flush=True)
            main = (label, count) in (("both", 4), ("latent", 1024)) or (write and count in (1, 4))
            if main and max(times[1]) >= min(times[0]) - np.ptp(times[0]):
                raise ValueError("INCONCLUSIVE: gain within old spread")
        for key, value in original.items():
            np.testing.assert_array_equal(memory[key].get().view(np.uint8), value, err_msg="timed " + key)
        for block in memory.values():
            block.get()
    finally:
        for block in memory.values():
            block.free()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("original", type=Path)
    cli.add_argument("candidate", type=Path)
    cli.add_argument("vectors", type=Path)
    cli.add_argument("--spoil", action="store_true")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--read", action="store_true", help="time long expert projections without the router")
    mode.add_argument("--write", action="store_true", help="time short expert projections without the router")
    cli.add_argument("--ties", action="store_true", help="also force a tie across all 512 expert scores")
    args = cli.parse_args()
    device = Card(0)
    libs = [Kind(device, folder, "experts") for folder in (args.original, args.candidate)]
    if args.ties:
        ties(device, libs, args.vectors, args.spoil)
    writes = (1, 4, 2, 3, 5, 6, 7, 8, 32, 128)
    counts = (1024, 128, 257, 4096) if args.read else writes if args.write else (4, 1, 2, 5, 8, 32, 128)
    for n in counts:
        replay(device, libs, args.vectors, n, args.spoil, args.read, args.write)
