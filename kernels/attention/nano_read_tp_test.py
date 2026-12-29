# SPDX-License-Identifier: Apache-2.0
"""Compare partitioned picks and paired outputs to the local program on every rank."""
from __future__ import annotations

import argparse
import ctypes as C
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "crates/nano/tests"))
from compare import rows as check_rows
from cut import Device, Image, Kind, Room


def identical(actual: np.ndarray, expected: np.ndarray, spoil: bool) -> None:
    if spoil:
        actual.view(np.uint16)[-1, 1] ^= 1
    np.testing.assert_array_equal(actual.view(np.uint8), expected.view(np.uint8))


def inputs(vectors: Path, n: int, history: int, chats: int) -> dict[str, np.ndarray]:
    with np.load(vectors / "attention_sparse_mqa.npz") as data:
        src = {k: data[k][np.arange(n) % len(data[k])] for k in ("q", "iq", "raw")}
    pages = (history + n + 15) // 16
    with np.load(vectors / "attention_index_keys.npz") as data:
        src["cache"] = np.resize(data["cache"], (chats * pages * 16, 640))
    src["table"] = np.arange(chats * pages, dtype=np.int32)[::-1].copy().reshape(chats, pages)
    where = np.zeros((n, 2), np.int32)
    for chat, rows in enumerate(np.array_split(where, chats)):
        rows[:, 0] = chat
        rows[:, 1] = history + np.arange(len(rows))
    src["where_at"] = where
    return src


def trial(devices: list[Device], kernels: Path, vectors: Path, n: int, history: int, chats: int,
          baseline: bool, spoil: bool, bench: bool, projection: Path | None,
          previous: Path | None, ranked: Path | None) -> None:
    if projection is None:
        src = inputs(vectors, n, history, chats)
        if ranked:
            with np.load(ranked) as data:
                src.update(iq=data["iq"][:n], raw=data["raw"][:n],
                           cache=np.resize(data["cache"], src["cache"].shape))
                other = data["input"][:2048]
                assert other.nbytes == 12 << 20
        blank = dict(picked=np.full((n, 2048), -1, np.int32), output=np.full_like(src["q"], np.nan))
    else:
        hp = Image(projection, 0)
        matrix = np.concatenate([hp.get(f"layers.5.attention.indexer.{key}.weight").reshape(-1, 3072)
                                 for key in ("wk", "weights_proj")])
        with np.load(vectors / "attention_index_keys.npz") as data:
            ix = np.arange(n) % len(data["input"])
            src = dict(input=data["input"][ix], matrix=matrix)
            expected = data["raw"][ix]
        blank = dict(output=np.full_like(expected, np.nan))
    stride = ((n + 3) // 4) * 2048 * 4
    boxes, runs, libraries, between = [], [], [], []
    for dev in devices:
        dev.select()
        boxes.append(Room(dev.card, np.zeros(256 + 6 * stride, np.uint8)))
    for dev in devices:
        dev.select()
        hp = Kind(dev.card, kernels, "attention")
        libraries.append(hp)
        if projection is None:
            arrays = dict(**src, **blank, scores=np.zeros((n, 2048), np.float32),
                          scratch=np.zeros((n, 5120), np.int32))
            for key, values in arrays.items():
                dev.temp[key] = Room(dev.card, values)
            fields = dict(rows=n, chats=chats, pages=src["table"].shape[1], slots=len(src["cache"]), **dev.temp)
            local = hp.door("nano_read", **fields)
            peers = dict(rank=dev.index, cards=4, stride=stride,
                         box0=boxes[0], box1=boxes[1], box2=boxes[2], box3=boxes[3])
            split = local if baseline else hp.door("nano_read_tp", **peers, **fields)
        else:
            mul = Kind(dev.card, kernels, "multiply")
            libraries.append(mul)
            for key, values in {**src, **blank}.items():
                dev.temp[key] = Room(dev.card, values)
            local = mul.door("half_rows", rows=n, width=3072, columns=132, **dev.temp)
            split = local if baseline else hp.door(
                "nano_read_raw", rank=dev.index, cards=4, stride=stride, rows=n,
                box0=boxes[0], box1=boxes[1], box2=boxes[2], box3=boxes[3], **dev.temp)
        programs = [local, split]
        if ranked:
            assert n >= 512
            quarter = (n + 3) // 4
            sheet = Room(dev.card, np.zeros((quarter, fields["pages"] * 16), np.uint16))
            dev.temp["sheet"] = sheet
            ranked_pass = hp.door("nano_read_long", **peers, **fields, sheet=sheet)
            programs = [local, ranked_pass, split]
            if bench:
                mul = Kind(dev.card, kernels, "multiply")
                libraries.append(mul)
                dev.temp.update(x=Room(dev.card, other), w=Room(dev.card, other[:132]),
                                y=Room(dev.card, np.zeros((2048, 132), np.float16)))
                between.append(mul.door("half_rows", rows=2048, width=3072, columns=132,
                                        input=dev.temp["x"], matrix=dev.temp["w"], output=dev.temp["y"]))
        if previous is not None:
            prior = Kind(dev.card, previous, "attention")
            libraries.append(prior)
            programs.append(prior.door("nano_read_tp", **peers, **fields))
        runs.append(programs)

    reference: dict[str, np.ndarray] = {}

    def batch(side: int, delay: int | None, laps: int) -> float:
        for dev in devices:
            dev.select()
            for key, values in blank.items():
                dev.temp[key].put(values)
            if projection is None and laps == 1:
                dev.temp["scores"].put(np.full((n, 2048), np.nan, np.float32))
            card = dev.card
            card("cuCtxSynchronize")
            dev.gate.close()
            card("cuEventRecord", card.start, card.queue)
            for _ in range(laps):
                if between and laps > 1:
                    between[dev.index]()
                runs[dev.index][side]()
            card("cuEventRecord", card.stop, card.queue)
        for dev in sorted(devices, key=lambda d: d.index == delay):
            if dev.index == delay:
                time.sleep(.020)
            dev.gate.open()
        times = []
        for dev in devices:
            dev.select()
            card = dev.card
            card.wait()
            assert not boxes[dev.index].get()[:4].any()
            ms = C.c_float()
            card("cuEventElapsedTime", C.byref(ms), card.start, card.stop)
            times.append(ms.value * 1000 / laps)
            if projection is None and laps == 1:
                sparse = src["where_at"][:, 1] >= 2048
                owned = sparse & (np.arange(n) % 4 == dev.index)
                scores = dev.temp["scores"].get()
                observed = scores[owned]
                assert np.isfinite(observed).all()
                if "scores" not in reference:
                    reference["scores"] = scores
                identical(observed, reference["scores"][owned], False)
            for key in blank:
                actual = dev.temp[key].get()
                assert np.isfinite(actual).all()
                if key == "picked":
                    assert (actual[:, 0] >= 0).all()
                if key not in reference:
                    reference[key] = actual
                corrupt = spoil and side == 1 and dev.index == 2
                identical(actual, reference[key], corrupt and key == ("output" if projection else "picked"))
        return max(times)

    batch(0, None, 1)
    if previous is not None or ranked:
        batch(2, None, 1)
    if projection is not None:
        check_rows("index projection", reference["output"], expected)
    for delay in (None, 0, 3):
        batch(1, delay, 1)
    what = "index projection" if projection else f"picks and heads behind {history} in {chats} chats"
    print(f"{n} rows {what} exact on all ranks", flush=True)
    if bench:
        times: list[list[float]] = [[], []]
        for lap in range(4):
            for side in (lap % 2, 1 - lap % 2):
                which = 2 if (previous is not None or ranked) and side == 0 else side
                times[side].append(batch(which, None, 4))
        first = "prior" if previous is not None or ranked else "local"
        print(f"{n} rows x4 us {first} {times[0]} split {times[1]}", flush=True)
        if max(times[1]) >= min(times[0]) - np.ptp(times[0]):
            raise ValueError(f"INCONCLUSIVE: gain within {first} spread")
    for dev in devices:
        dev.finish(blank)
        boxes[dev.index].free()


def replay(kernels: Path, vectors: Path, history: int, sizes: list[int], chats: int, **options: bool | Path | None) -> None:
    assert all(65 <= n <= 4096 for n in sizes)
    devices = [Device(i, 4, kernels, 1) for i in range(4)]
    for dev in devices:
        dev.select()
        for peer in devices:
            if peer is not dev:
                dev.card("cuCtxEnablePeerAccess", peer.ctx, 0)
    for n in sizes:
        trial(devices, kernels, vectors, n, history, chats, **options)
    for dev in devices:
        dev.select()
        for room in [*dev.mail.values(), dev.state]:
            room.get()
            room.free()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kernels", type=Path)
    p.add_argument("vectors", type=Path)
    p.add_argument("--projection", type=Path, help="test the 132-column product from this TP4 pack")
    p.add_argument("--previous", type=Path, help="time the same four-rank calls from this directory")
    p.add_argument("--ranked", type=Path, help="replay layer 32 with the TP4 long search")
    p.add_argument("--history", type=int, default=8000)
    p.add_argument("--sizes", type=int, nargs="+", default=[4096, 1024, 513, 65])
    p.add_argument("--chats", type=int, choices=[1, 2], default=1)
    for option in ("baseline", "spoil", "bench"):
        p.add_argument("--" + option, action="store_true")
    args = p.parse_args()
    if args.ranked and (args.baseline or args.projection or args.previous or min(args.sizes) < 512):
        p.error("--ranked compares both TP4 searches from 512 rows")
    if args.previous is not None and (args.baseline or args.projection is not None or not args.bench):
        p.error("--previous requires --bench for the distributed index")
    replay(**vars(args))
