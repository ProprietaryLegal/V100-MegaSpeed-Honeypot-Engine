# SPDX-License-Identifier: Apache-2.0
"""Qwen4 index sharing. Run with LIB QWEN_TEST_ROOT CARDS on one linked board."""
from __future__ import annotations

import argparse
import ctypes as C
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "links"))
from qwen_check import columns, read_weights
from qwen_peers import Peer
from doors import Kind, Room, compare


class Index(Peer):
    def prepare_index(self, lib: Path, image: Path, cap: Path, n: int, prior: int) -> None:
        self.select()
        self.api = Kind(self.card, lib, "attention")
        meta = json.loads((cap / "attention_indexed.json").read_bytes())
        data = read_weights(image, meta)

        def load(key: str, width: int, suffix: str = "in", dtype: type = np.float16) -> np.ndarray:
            return np.fromfile(cap / f"attention_indexed.{key}.{suffix}", dtype).reshape(-1, width)

        # Repeat complete, captured pages. This creates real ties across the
        # cutoff. Reverse the table so logical and physical addresses differ.
        slots = (prior + n + 15) // 16 * 16
        pages = slots // 16
        table = np.arange(pages - 1, -1, -1, dtype=np.int32)
        old = load("table", 1, dtype=np.int32).ravel()[:8]
        pos = prior + np.arange(n, dtype=np.int32)
        rows = np.arange(n) % 129
        for key in ("keys", "values", "index"):
            width, height = (128, 4) if key == "index" else (512, 16)
            x = load(key, width, "out").reshape(-1, height, width)[old[np.arange(pages) % 8]]
            if key != "index":
                x = np.split(x, 2, axis=-1)[self.rank * 2 // self.count]
            data[key] = x[table]
        data.update(first=np.array([prior], np.int32), places=table[pos // 16] * 16 + pos % 16,
                    table=table, projected=load("projected", 9856)[rows][:, columns(True, self.rank, self.count)],
                    angles=load("angles", 128, dtype=np.float32)[rows], past=load("past", 128),
                    history=np.zeros(384, np.float16), chosen=np.zeros((n, 512), np.int32),
                    sums=np.zeros((n, 4608), np.float32), output=np.zeros((n, 4096 // self.count), np.float16))
        self.work = {k: Room(self.card, x) for k, x in data.items()}
        self.initial = {k: data[k] for k in ("keys", "values", "index", "history", "sums")}
        self.dimensions = dict(rows=n, keep=1, pages=pages, slots=slots, cards=self.count)
        self.stripe = (n + self.count - 1) // self.count
        self.full = Room(self.card, np.zeros((n, slots // 4), np.float32))
        self.small = Room(self.card, np.zeros((self.stripe, slots // 4), np.float32))

    def plan(self, peers: list[Index], split: bool) -> None:
        self.select()
        if split:
            rest = [p.work["chosen"] for p in peers if p != self]
            mail = {f"mail{i}": peers[i].mail if i < self.count else None for i in range(4)}
            self.launch = self.api.door("qwen_long_index", **self.dimensions, **self.work, scores=self.small,
                                        stripe=self.stripe, rank=self.rank, state=self.box, **mail, peer0=rest[0],
                                        peer1=rest[1] if self.count == 4 else None, peer2=rest[2] if self.count == 4 else None)
        else:
            self.launch = self.api.door("indexed_part", **self.dimensions, **self.work, scores=self.full)

    def snapshot(self) -> dict[str, np.ndarray]:
        self.select()
        assert self.box.get().view(np.uint32)[0] == 0
        return {k: self.work[k].get() for k in ("history", "keys", "values", "index", "output", "chosen")}


def run(peers: list[Index], split: bool, laps: int = 1) -> float:
    for p in peers:
        p.plan(peers, split)
        # Erase prior results with a valid group, including on late readers.
        n = p.dimensions["rows"]
        p.work["chosen"].put(np.zeros((n, 512), np.int32))
        p.work["output"].put(np.full((n, 4096 // p.count), np.nan, np.float16))
        p.gate.close()
    try:
        for p in peers:
            p.select()
            p.card("cuEventRecord", p.card.start, p.card.queue)
            for _ in range(laps):
                p.launch()
            p.card("cuEventRecord", p.card.stop, p.card.queue)
    finally:
        for p in peers:
            p.gate.open()
    times = []
    for p in peers:
        p.select()
        p.card.wait()
        ms = C.c_float()
        p.card("cuEventElapsedTime", C.byref(ms), p.card.start, p.card.stop)
        assert p.box.get().view(np.uint32)[0] == 0
        times.append(ms.value / laps)
    return max(times)


def check(lib: Path, root: Path, count: int, spoil: bool, spoil_choices: bool, time: bool) -> None:
    image, cap = root / "cut/rank0.hpk", root / "capture-129"
    expected = np.fromfile(cap / "attention_indexed.output.out", np.float16)
    peers = [Index(i, count, lib, image, cap) for i in range(count)]
    for p in peers:
        p.connect(peers)
    # On four cards 2049 is the first pass with space to realign all keys.
    for n, prior in ((4096, 0), (512, 0), (513, 30000), (900, 30000), (1023, 2049),
                     (1024, 1000), (1025, 2052), (2048, 1000), (2049, 1000),
                     (4095, 1000), (4096, 1000), (1024, 100000), (4096, 100000), (513, 65537)):
        for p in peers:
            p.prepare_index(lib, image, cap, n, prior)
            if prior == 65537:
                # Equal scores across several candidate pools and a partial
                # page. The first 512 logical groups must win every tie.
                p.work["iqnorm"].put(np.full(128, -1, np.float16))
        run(peers, False)
        ref = [p.snapshot() for p in peers]
        if not prior:
            assembled = np.concatenate([part["output"][:129] for part in ref], axis=1)
            compare("index", {"output": assembled.ravel()}, {"output": expected}, 129)
        if prior + n >= 2052:
            assert np.all(np.diff(ref[0]["chosen"][-1]) > 0)
        if prior == 65537:
            first = np.broadcast_to(np.arange(512, dtype=np.int32), (n, 512))
            np.testing.assert_array_equal(ref[0]["chosen"], first)
        for part in ref[1:]:
            np.testing.assert_array_equal(part["chosen"], ref[0]["chosen"])
        for p in peers:
            p.select()
            for key, original in p.initial.items():
                p.work[key].put(original)
            if spoil_choices:
                p.work["iqnorm"].put(np.full(128, -1, np.float16))
        if spoil:
            peers[0].select()
            peers[0].work["qnorm"].put(np.zeros(256, np.float16))
        run(peers, True)
        for p, want in zip(peers, ref, strict=True):
            for key, v in p.snapshot().items():
                np.testing.assert_array_equal(v.view(np.uint8), want[key].view(np.uint8), err_msg=key)
        if time:
            ms: dict[bool, list[float]] = {True: [], False: []}
            for mode in (False, True, True, False, False, True):
                ms[mode].append(run(peers, mode, 4))
            print(n, prior, "index full", ms[False], "split", ms[True], flush=True)
        for p in peers:
            p.select()
            for room in [*p.work.values(), p.full, p.small]:
                room.get()
                room.free()
        print(count, "ranks", n, "rows behind", prior, "matched", flush=True)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("lib", type=Path)
    args.add_argument("root", type=Path)
    args.add_argument("count", type=int, choices=(2, 4))
    args.add_argument("--spoil", action="store_true")
    args.add_argument("--spoil-choices", action="store_true")
    args.add_argument("--time", action="store_true")
    check(**vars(args.parse_args()))
