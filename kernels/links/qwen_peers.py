# SPDX-License-Identifier: Apache-2.0
"""Run qwen_peers.py LIB QWEN_TEST_ROOT CARDS with two or four visible cards."""
from __future__ import annotations

import ctypes as C
import json
import sys
import time
from pathlib import Path

import numpy as np
from qwen_check import matrix, read_weights
from doors import Card, Gate, Kind, Room, compare


class Peer:
    def __init__(self, rank: int, count: int, lib: Path, image: Path, path: Path, card: int | None = None) -> None:
        """`card`: the card that plays this rank, the one with its number if none is named."""
        self.card = Card(rank if card is None else card)
        self.context = C.c_void_p()
        self.card("cuCtxGetCurrent", C.byref(self.context))
        self.gate = Gate(self.card)
        self.links, self.state = Kind(self.card, lib, "links"), Kind(self.card, lib, "state")
        self.box = Room(self.card, np.zeros(256, np.uint8))
        self.rank, self.count = rank, count
        self.most = 8 * 64
        self.mail = Room(self.card, np.zeros(self.most * (768 + count * 4096), np.uint8))
        meta = json.loads((path / "state_mix.json").read_text())
        self.weights = {k: Room(self.card, x) for k, x in read_weights(image, meta).items()}
        self.matrix = Room(self.card, matrix(image, "layers.1.linear_attn.out_proj.weight", (2048, 4096)))

    def select(self) -> None:
        self.card("cuCtxSetCurrent", self.context)

    def connect(self, peers: list[Peer]) -> None:
        self.select()
        self.fields = dict(rank=self.rank, cards=self.count, most=self.most, columns=1024, state=self.box)
        for i in range(4):
            self.fields[f"mail{i}"] = peers[i].mail if i < self.count else None
            if i < self.count and peers[i].context.value != self.context.value:
                self.card("cuCtxEnablePeerAccess", peers[i].context, 0)

    def prepare(self, x: np.ndarray, wide: np.ndarray, gains: np.ndarray) -> None:
        self.select()
        n = len(x)
        data = dict(input=np.split(x, self.count, axis=1)[self.rank], wide=wide, gains=gains,
                    hidden=np.empty((n, 2048), np.float16), scratch=np.empty((n, 8448), np.float32))
        self.buffers = {k: Room(self.card, v) for k, v in data.items()}
        self.post = self.links.door("qwen_out", **self.fields, rows=n, input=self.buffers["input"], matrix=self.matrix)
        work = {k: p for k, p in self.buffers.items() if k != "input"}
        self.take = self.state.door("qwen_mix", **self.fields, rows=n, **self.weights, **work)

    def result(self, fault: int = 0) -> list[np.ndarray]:
        self.select()
        self.card.wait()
        actual = self.box.get().view(np.uint32)[0]
        assert actual == fault, (self.rank, actual, fault)
        result = [self.buffers[k].get() for k in ("wide", "hidden", "gains")]
        for place in self.buffers.values():
            place.get()
            place.free()
        return result


def exchanged(lib: Path, path: Path, image: Path, count: int) -> None:
    assert count in (2, 4)
    peers = [Peer(i, count, lib, image, path) for i in range(count)]
    for p in peers:
        p.connect(peers)
    x = np.fromfile(path / "state_delta.output.out", np.float16).reshape(-1, 4096)[:64]
    wide = np.fromfile(path / "state_inject.wide.in", np.float32).reshape(-1, 4, 2048)[:64]
    gains = np.fromfile(path / "state_inject.gains.in", np.float32).reshape(-1, 4)[:64]
    projection = matrix(image, "layers.1.linear_attn.out_proj.weight", (2048, 4096))
    y = x.astype(np.float64) @ projection.astype(np.float64).T
    want = wide + gains[..., None] * y[:, None]
    reference: list[np.ndarray] = []
    for n in (64, *range(1, 64), 8):
        for p in peers:
            p.prepare(x[:n], wide[:n], gains[:n])
        if n == 8:
            peers[-1].gate.close()
        try:
            for p in peers:
                p.select()
                p.post()
                p.take()
            if n == 8:
                time.sleep(.01)
        finally:
            if n == 8:
                peers[-1].gate.open()
        for p in peers:
            got = p.result()
            if not reference:
                compare("residual", {"wide": got[0].ravel()}, {"wide": want.astype(np.float32).ravel()}, n)
                reference = got
            for data, ref in zip(got, reference, strict=True):
                np.testing.assert_array_equal(data.view(np.uint8), ref[:n].view(np.uint8))
    # One turn with the last writer absent. No other writer may be named.
    for p in peers[:-1]:
        p.prepare(x[:1], wide[:1], gains[:1])
        p.post()
    start = time.monotonic()
    peers[0].select()
    peers[0].take()
    peers[0].result(4 + count - 1)
    elapsed = time.monotonic() - start
    assert .09 <= elapsed < .5, elapsed
    print(f"{count} cards, FP64 residual, same bits through 64, 10 ms late, absent peer fault in {elapsed:.4f} s")


if __name__ == "__main__":
    folder, data = map(Path, sys.argv[1:3])
    exchanged(folder, data / "capture-129", data / "cut/rank0.hpk", int(sys.argv[3]))
