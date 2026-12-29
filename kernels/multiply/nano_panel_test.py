# SPDX-License-Identifier: Apache-2.0
"""Replay the six packed GDP matrices and the output shards used for sampling."""
from __future__ import annotations

import argparse
import ctypes as c
import json
from pathlib import Path
import sys

import numpy as np

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "kernels/test"))
from card import Card, Kind, Room
sys.path.insert(0, str(root / "crates/nano/tests"))
from compare import rows


def compare(new: Path, vectors: Path, rank: Path, time: bool) -> None:
    card = Card(0)
    if time and "V100" not in card.name:
        raise ValueError("timing requires a V100")
    with rank.open("rb") as f:
        prefix = f.read(24)
        assert prefix[:8] == b"HONEYPK\0"
        image = json.loads(f.read(int.from_bytes(prefix[12:16], "little")))
    start = rank.stat().st_size - image["data_bytes"]
    w = next(t for t in image["tensors"] if t["name"] == "layers.0.attention.wq.weight")
    assert w["shape"] == [768, 3072] and image["rank"] == 0 and image["cards"] == 4
    matrix = np.memmap(rank, mode="r", dtype=np.float16, offset=start + w["offset"], shape=(4632, 3072))
    with np.load(vectors / "state_read_three.npz") as source:
        x = source["output"]
    with np.load(vectors / "state_gdp.npz") as source:
        y = source["projected"]
    take = np.arange(64) % len(x)
    buf = dict(input=Room(card, x[take]), matrix=Room(card, matrix),
               output=Room(card, np.full(y[take].shape, np.nan, np.float16)))
    try:
        lib = Kind(card, new, "multiply")
        for columns in (4632, 3072, 1024, 768, 512):
            def project(door: str, n: int):
                return lib.door(door, rows=n, width=3072, columns=columns, **buf)

            project("half_rows", 1)()
            card.wait()
            first = buf["output"].get().ravel()[:columns].copy()
            for n in (9, 16, 24, 32, 33, 48, 64):
                calls = project("half_rows", n), project("nano_panel", n)
                got = []
                for call in calls:
                    buf["output"].put(np.full(y[take].shape, np.nan, np.float16))
                    call()
                    card.wait()
                    each = buf["output"].get().ravel()
                    assert np.isnan(each[n * columns:]).all()
                    got.append(each[:n * columns].reshape(n, columns))
                np.testing.assert_array_equal(got[0].view(np.uint16), got[1].view(np.uint16))
                np.testing.assert_array_equal(got[1][0].view(np.uint16), first.view(np.uint16))
                rows(f"GDP {columns}", got[1], y[take[:n], :columns])
                if time:
                    for call in calls:
                        for _ in range(16):
                            call()
                    card.wait()
                    laps: list[list[float]] = [[], []]
                    for i in range(4):
                        for side in (i % 2, 1 - i % 2):
                            laps[side].append(card.microseconds(calls[side], 32))
                    print(f"{columns=} {n=} µs old {laps[0]} new {laps[1]}", flush=True)
    finally:
        for room in buf.values():
            room.free()


def sampled(folder: Path, pack: Path, rounds: Path, spoil: bool) -> None:
    record = np.dtype([("ids", "<i4", 8), ("hidden", "<f2", (3, 3072))])
    inputs = np.fromfile(rounds, record, count=22)["hidden"].reshape(66, 3072)[:64]
    card = Card(0)
    lib = Kind(card, folder, "multiply")
    for rank in range(4):
        path = pack / f"rank{rank}.hpk"
        with path.open("rb") as f:
            prefix = f.read(24)
            assert prefix[:8] == b"HONEYPK\0"
            image = json.loads(f.read(int.from_bytes(prefix[12:16], "little")))
        assert image["rank"] == rank and image["cards"] == 4
        weight = next(t for t in image["tensors"] if t["name"] == "output.weight")
        assert weight["shape"] == [65536, 3072]
        offset = path.stat().st_size - image["data_bytes"] + weight["offset"]
        matrix = np.memmap(path, mode="r", dtype=np.float16, offset=offset, shape=(65536, 3072))
        blank = np.full((64, 65536), np.nan, np.float16)
        buf = dict(input=Room(card, inputs), matrix=Room(card, matrix), output=Room(card, blank))
        try:
            def product(name: str, n: int) -> np.ndarray:
                buf["output"].put(blank)
                lib.door(name, rows=n, width=3072, columns=65536, **buf)()
                card.wait()
                scores = buf["output"].get()
                assert np.isnan(scores[n:]).all() and np.isfinite(scores[:n]).all()
                return scores[:n].view(np.uint16)

            solo = product("half_rows", 1)
            reference = product("half_rows", 64)
            np.testing.assert_array_equal(reference[:1], solo)
            for n in (16, 32, 64):
                panel = product("nano_panel", n)
                if spoil:
                    panel[-1, -1] ^= 1
                np.testing.assert_array_equal(panel, reference[:n])
            print(f"rank {rank}: every score bit exact for 16, 32 and 64 rows", flush=True)
        finally:
            for room in buf.values():
                room.free()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("new", type=Path)
    cli.add_argument("--replay", type=Path, nargs=2, metavar=("VECTORS", "RANK0"))
    cli.add_argument("--time", action="store_true")
    cli.add_argument("--sampled", type=Path, nargs=2, metavar=("PACK", "ROUNDS"))
    cli.add_argument("--spoil-score", action="store_true")
    args = cli.parse_args()
    if args.spoil_score and not args.sampled:
        cli.error("--spoil-score needs --sampled")
    getattr(c.CDLL(str(args.new / "libhoneypot_multiply.so")), "multiply_nano_panel")
    if args.replay:
        compare(args.new, *args.replay, args.time)
    if args.sampled:
        sampled(args.new, *args.sampled, args.spoil_score)
