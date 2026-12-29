# SPDX-License-Identifier: Apache-2.0
"""Check every expert ID, slot, weight and shared gate on captured Qwen4 rows.

--cards 0,0,0,0 plays all ranks on one card."""
from __future__ import annotations

import argparse
import ctypes as C
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "links"))
from qwen_check import read_weights
from qwen_peers import Peer
from doors import Kind, Room, compare


class Router(Peer):
    def prepare_route(self, lib: Path, image: Path, cap: Path, n: int, spoil: bool) -> None:
        self.select()
        self.api = Kind(self.card, lib, "experts")
        data = read_weights(image, json.loads((cap / "experts_route.json").read_bytes()))
        shared = read_weights(image, json.loads((cap / "experts_shared.json").read_bytes()))
        for k in ("gate", "up"):
            data[k] = np.split(shared[k], self.count)[self.rank]
        inputs = np.fromfile(cap / "experts_route.hidden.in", np.float16).reshape(-1, 2048)
        data.update(bypass=shared["bypass"], hidden=inputs[np.arange(n) % len(inputs)],
                    middle=np.empty((n, 512 // self.count), np.float16), gain=np.empty(n, np.float32),
                    weights=np.empty(8 * n, np.float32), ids=np.empty(8 * n, np.int32),
                    offsets=np.empty(8 * n + 1, np.int32), perm=np.empty(8 * n, np.int32),
                    scores=np.empty((n, 256), np.float32))
        self.work = {k: Room(self.card, v) for k, v in data.items()}
        fields = dict(rank=self.rank, cards=self.count, rows=n, **self.work)
        self.old = self.api.door("qwen_route", **fields)
        if spoil:
            self.work["router"].put(np.roll(data["router"], 2048))

    def stripe(self, peers: list[Router], n: int) -> None:
        self.select()
        mail = {k: self.fields[k] for k in ("mail0", "mail1", "mail2", "mail3")}
        rest = [p.work["scores"] for p in peers if p != self]
        self.proposed = self.api.door("qwen_long_route", rows=n, rank=self.rank, cards=self.count,
                                       state=self.box, **mail, peer0=rest[0], peer1=rest[1] if self.count == 4 else None,
                                       peer2=rest[2] if self.count == 4 else None, **self.work)


def launch(peers: list[Router], split: bool, late: bool) -> float:
    for p in peers:
        p.select()
        p.gate.close()
    try:
        for p in peers:
            p.select()
            p.card("cuEventRecord", p.card.start, p.card.queue)
            (p.proposed if split else p.old)()
            p.card("cuEventRecord", p.card.stop, p.card.queue)
    finally:
        for p in peers[:-1]:
            p.gate.open()
        if late:
            time.sleep(.01)
        peers[-1].gate.open()
    times = []
    for p in peers:
        p.select()
        p.card.wait()
        ms = C.c_float()
        p.card("cuEventElapsedTime", C.byref(ms), p.card.start, p.card.stop)
        times.append(ms.value)
    return max(times)


def check(lib: Path, root: Path, count: int, original: bool, spoil: bool, cards: str | None) -> None:
    image, cap = root / "cut/rank0.hpk", root / "capture-129"
    peers = [Router(i, count, lib, image, cap, int(card)) for i, card in enumerate(cards.split(",") if cards else range(count))]
    assert len(peers) == count
    for p in peers:
        p.connect(peers)
    expect = {k: np.fromfile(cap / f"experts_route.{k}.out", np.int32) for k in ("ids", "offsets", "perm")}
    chosen = np.empty_like(expect["perm"])
    chosen[expect["perm"]] = np.repeat(expect["ids"], np.diff(expect["offsets"]))
    weights = np.fromfile(cap / "experts_route.weights.out", np.float32)
    for n in (1024, 1025, 2048, 4096, 4095):
        for p in peers:
            p.prepare_route(lib, image, cap, n, spoil)
        launch(peers, False, False)
        for p in peers:
            p.select()
            p.answer = {k: p.work[k].get() for k in ("gain", "middle", "weights", "perm", "ids", "offsets")}
            result = p.answer
            picked = np.empty_like(result["perm"])
            picked[result["perm"]] = np.repeat(result["ids"], np.diff(result["offsets"]))
            np.testing.assert_array_equal(picked, np.resize(chosen, 8 * n))
            compare("route", dict(weights=result["weights"]), dict(weights=np.resize(weights, 8 * n)), n)
            np.testing.assert_array_equal(result["perm"], np.argsort(picked, kind="stable"))
            if not original:
                p.stripe(peers, n)
                for k, v in p.answer.items():
                    p.work[k].put(np.full_like(v, -1))
        if not original:
            launch(peers, True, True)
            for p in peers:
                p.select()
                assert not p.box.get().view(np.uint32)[0]
                for k, old in p.answer.items():
                    np.testing.assert_array_equal(p.work[k].get().view(np.uint8), old.view(np.uint8), err_msg=k)
            times: dict[bool, list[float]] = {False: [], True: []}
            for split in (False, True, True, False, False, True):
                times[split].append(launch(peers, split, False))
            print(n, "router ms full", times[False], "split", times[True], flush=True)
            if n == 4095:
                ms = launch(peers[:-1], True, False)
                assert 90 <= ms < 500, ms
                for p in peers[:-1]:
                    p.select()
                    assert p.box.get().view(np.uint32)[0] == 4 + count - 1
                    assert np.isnan(p.work["weights"].get()).all()
                    np.testing.assert_array_equal(p.work["perm"].get(), np.arange(8 * n))
                print("Missing router fault in", ms, "ms", flush=True)
        for p in peers:
            p.select()
            for room in p.work.values():
                room.get()
                room.free()
        print(n, "rows checked", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lib", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("count", type=int, choices=(2, 4))
    parser.add_argument("--original", action="store_true")
    parser.add_argument("--spoil", action="store_true")
    parser.add_argument("--cards", help="which card plays each rank, as in 0,0,0,0")
    check(**vars(parser.parse_args()))
