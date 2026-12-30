# SPDX-License-Identifier: Apache-2.0
"""queries_live.py TWO DATA PLANES ONE [ONE ...] [--times] [--waits] [--peers]

Use captured layer{5,15,29}.npz hidden rows and PLANES/<rank>/<layer>.six.latent
from the corresponding pack. On one card the other three ranks send first.
Check every byte against latent_split and latent_query. Both timing graphs
restore the same incoming mail, so no link time is inferred from the result.
--peers also exercises layer 15 in pairs on two linked devices.
Some packets never come: build with MORE=-DPATIENCE=100000000ull (common/patience.cuh).
"""
from __future__ import annotations

import argparse
from collections.abc import Callable
import ctypes as C
from pathlib import Path
import statistics
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "test"), str(ROOT / "experts/test")]
from card import Card, Kind, Room
from six import same

EMPTY = np.uint32(0x7f7f7f7f)
REPEATS = 8


class Graph:
    def __init__(self, card: Card, inbox: Room, saved: Room, calls: tuple[Callable[[], None], ...]) -> None:
        self.card = card
        self.g, self.run = C.c_void_p(), C.c_void_p()
        card("cuStreamBeginCapture_v2", card.queue, 0)
        for _ in range(REPEATS):
            card("cuMemcpyDtoDAsync_v2", C.c_uint64(inbox.at), C.c_uint64(saved.at), C.c_size_t(saved.bytes), card.queue)
            for call in calls:
                call()
        card("cuStreamEndCapture", card.queue, C.byref(self.g))
        card("cuGraphInstantiateWithFlags", C.byref(self.run), self.g, C.c_uint64(0))

    def __call__(self) -> None:
        self.card("cuGraphLaunch", self.run, self.card.queue)

    def close(self) -> None:
        self.card("cuGraphExecDestroy", self.run)
        self.card("cuGraphDestroy", self.g)


def compare(card: Card, old: Graph, new: Graph, tag: str) -> None:
    a, b = [], []
    for turn in range(8):
        order = ((old, a), (new, b))
        for graph, samples in (order if turn % 2 == 0 else reversed(order)):
            samples.append(card.microseconds(graph, 5) / REPEATS)
    print(tag, f"{statistics.median(a):.3f} -> {statistics.median(b):.3f} us gains",
          *(f"{u - v:+.3f}" for u, v in zip(a, b, strict=True)), flush=True)


Fields = dict[str, Room | int]


class Peer:
    """A second physical sender. Only the other two ranks have already written."""

    def __init__(self, card: Card, paths: list[Path]) -> None:
        self.card, self.home, self.away = card, C.c_void_p(), C.c_void_p()
        card("cuCtxGetCurrent", C.byref(self.home))
        self.other = Card(1)
        self.other("cuCtxGetCurrent", C.byref(self.away))
        self.other("cuCtxEnablePeerAccess", self.home, 0)
        self.versions = [Kind(self.other, p, "attention") for p in paths]
        self.copies: dict[Room, Room] = {}
        self.select(card)
        card("cuCtxEnablePeerAccess", self.away, 0)

    def select(self, side: Card) -> None:
        side("cuCtxSetCurrent", self.home if side is self.card else self.away)

    def copy(self, value: Room | int) -> Room | int:
        if isinstance(value, int):
            return value
        if value not in self.copies:
            self.select(self.card)
            data = value.get()
            self.select(self.other)
            self.copies[value] = Room(self.other, data)
        return self.copies[value]

    def check(self, first: int, local: Fields, remote: Fields, parts: np.ndarray, versions: list[tuple[str, Kind]],
              outputs: dict[str, Room], expected: list[dict[str, np.ndarray]]) -> None:
        second = first + 1
        a, b = f"box{first}", f"box{second}"
        other = {k: self.copy(v) for k, v in remote.items()}
        mail = parts.copy()
        mail[:, first * 224:(second + 1) * 224] = EMPTY

        def buffer(fields: Fields, key: str) -> Room:
            value = fields[key]
            assert isinstance(value, Room)
            return value

        sides = [(self.card, local, a, b), (self.other, other, b, a)]

        def reset() -> None:
            for side, fields, inbox, _ in sides:
                self.select(side)
                for key in ("status", "work"):
                    room = buffer(fields, key)
                    room.put(np.zeros(room.shape, room.kind))
                for key in outputs:
                    room = buffer(fields, "output" if key == "query" else key)
                    room.put(mail if key == inbox else np.full(room.shape, EMPTY if key.startswith("box") else np.nan, room.kind))
                # The copy may finish after the host call returns. A remote
                # store cannot race the initialization of this mailbox.
                side("cuCtxSynchronize")

        for (name, left), right in zip(versions, self.versions, strict=True):
            self.select(self.card)
            send = left.door("latent_queries", **(local | {b: other[b]}))
            self.select(self.other)
            reply = right.door("latent_queries", **(other | {a: local[a]}))
            for early in (0, 1):
                reset()
                for i in (early, early ^ 1):
                    self.select(sides[i][0])
                    (send, reply)[i]()
                    if i == early:
                        time.sleep(0.002)
                for i, (side, fields, _, peer) in enumerate(sides):
                    self.select(side)
                    side.wait()
                    assert not buffer(fields, "status").get().any() and not buffer(fields, "work").get().any()
                    for key, want in expected[first + i].items():
                        if key != peer:  # the live receiver has cleared its own inbox
                            got = buffer(fields, "output" if key == "query" else key).get()
                            same(f"{name} late rank {first + (early ^ 1)} {key}", got, want)
                if local["rows"] == 6:
                    reset()
                    side, fields, _, _ = sides[early]
                    self.select(side)
                    before = time.monotonic()
                    (send, reply)[early]()
                    side.wait()
                    elapsed = time.monotonic() - before
                    fault = buffer(fields, "status").get()[0]
                    assert fault == 4 + first + (early ^ 1) and 0.09 <= elapsed < 1, (name, fault, elapsed)
        self.select(self.card)

    def close(self) -> None:
        self.select(self.other)
        for room in self.copies.values():
            room.get()
            room.free()
        self.other("cuCtxDisablePeerAccess", self.home)
        self.select(self.card)
        self.card("cuCtxDisablePeerAccess", self.away)


def check(card: Card, layer: int, args: argparse.Namespace, two: Kind, versions: list[tuple[str, Kind]]) -> None:
    rooms: list[Room] = []

    def put(value: np.ndarray) -> Room:
        room = Room(card, value)
        rooms.append(room)
        return room

    with np.load(args.data / f"layer{layer}.npz") as capture:
        hidden = capture["hidden"]
    assert hidden.shape == (6, 5120) and hidden.dtype == np.float16
    x = put(hidden)
    boxes = [put(np.full((6, 896), EMPTY, np.uint32)) for _ in range(4)]
    status, work = put(np.zeros(1, np.uint32)), put(np.zeros(4, np.uint32))
    low, raw, query = [put(np.zeros((6, width), np.float16)) for width in (1280, 512, 8192)]
    observed = dict(low=low, raw=raw, query=query, **{f"box{i}": box for i, box in enumerate(boxes)})
    weights = []
    for rank in range(4):
        file = args.planes / str(rank) / f"{layer}.six.latent"
        with file.open("rb") as f:
            def take(n: int) -> Room:
                data = np.fromfile(f, dtype=np.uint8, count=n)
                assert len(data) == n, file
                return put(data)

            first = dict(qa=take(1280 * 5120), qa_scale=take(1280 * 640), kv=take(512 * 5120),
                         kv_scale=take(512 * 640), norm=take(1280 * 4))
            f.seek(512 * 4, 1)  # key norm, for the read
            last = dict(codes0=take(8192 * 640), high0=take(8192 * 160), scale0=take(8192 * 160))
            assert not f.read(1), file
        weights.append((first, last))

    def result() -> dict[str, np.ndarray]:
        card.wait()
        assert not status.get().any() and not work.get().any(), (status.get(), work.get())
        return {name: r.get() for name, r in observed.items()}

    def fill(rank: int, parts: np.ndarray) -> np.ndarray:
        mail = parts.copy()
        mail[:, rank * 224:(rank + 1) * 224] = EMPTY
        boxes[rank].put(mail)
        return mail

    pair = Peer(card, args.joined) if args.peers and layer == 15 else None
    full = {}
    for rows in (6, 5, 4, 3, 2, 1, 6):
        reverse = rows == 6 and bool(full)
        x.put(hidden[::-1] if reverse else hidden)
        parts = np.zeros((6, 896), np.uint32)
        calls = []
        for rank, (first, last) in enumerate(weights):
            share = dict(rows=rows, rank=rank, hidden=x, status=status, low=low, raw=raw,
                         **first, **{f"box{i}": box for i, box in enumerate(boxes)})
            start = two.door("latent_split", **share)
            end = two.door("latent_query", hidden=low, output=query, **last)
            calls.append((start, end, dict(**share, **last, output=query, work=work)))
            fill(rank, parts)
            start()
            card.wait()
            own = slice(rank * 224, (rank + 1) * 224)
            parts[:, own] = boxes[rank ^ 1].get()[:, own]
        assert not (parts == EMPTY).any()
        references = []
        for rank, (start, end, combined) in enumerate(calls):
            def reset() -> np.ndarray:
                for name, r in observed.items():
                    r.put(np.full(r.shape, EMPTY if name.startswith("box") else np.nan, r.kind))
                return fill(rank, parts)

            mail = reset()
            start()
            end()
            want = result()
            references.append(want)
            assert np.isfinite(want["query"]).all() and np.ptp(want["query"]) > 0
            if rank not in full:
                full[rank] = want
            else:
                for key in ("low", "raw", "query"):
                    ref = full[rank][key]
                    same(f"neighbours {key}", want[key][:rows], ref[::-1].copy() if reverse else ref[:rows])
            timed = args.times and rows in (1, 6) and not reverse
            if timed:
                ready = Room(card, mail)
                old = Graph(card, boxes[rank], ready, (start, end))
                old()
                for key, got in result().items():
                    same(f"two launches {key}", got, want[key])
            for name, library in versions:
                tag = f"{name} layer {layer} rank {rank} rows {rows}"
                one = library.door("latent_queries", **combined)
                reset()
                one()
                for key, got in result().items():
                    same(f"{tag} {key}", got, want[key])
                if timed:
                    new = Graph(card, boxes[rank], ready, (one,))
                    new()
                    for key, got in result().items():
                        same(f"{tag} graph {key}", got, want[key])
                    compare(card, old, new, tag)
                    assert not status.get().any() and not work.get().any()
                    new.close()
                if args.waits and rows == 6 and not reverse and layer == 15:
                    peer = rank ^ 1
                    position = peer * 224
                    for late in (True, False):
                        value = reset()
                        value[0, position] = EMPTY
                        boxes[rank].put(value)
                        stream = C.c_void_p()
                        card("cuStreamCreate", C.byref(stream), 1)
                        before = time.monotonic()
                        one()
                        if late:
                            time.sleep(0.002)
                            card("cuStreamWriteValue32_v2", stream, C.c_uint64(boxes[rank].at + 4 * position),
                                 C.c_uint32(mail[0, position]), 0)
                            card.wait(stream)
                            for key, got in result().items():
                                same(f"{tag} late {key}", got, want[key])
                        else:
                            card.wait()
                            elapsed = time.monotonic() - before
                            assert status.get()[0] == 4 + peer and 0.09 <= elapsed < 1, (tag, status.get(), elapsed)
                            status.put(np.zeros(1, np.uint32))
                        card("cuStreamDestroy_v2", stream)
            if timed:
                old.close()
                ready.free()
        if pair and not reverse:
            for first in (0, 2):
                pair.check(first, calls[first][2], calls[first + 1][2], parts, versions, observed, references)
            print(f"PASS layer {layer} physical peers 0/1 and 2/3, {rows} rows", flush=True)
    if pair:
        pair.close()
    for room in rooms:
        room.get()
        room.free()
    print(f"PASS layer {layer}, all ranks, 6 through 1 and reversed", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("singles", "data", "planes"):
        parser.add_argument(name, type=Path)
    parser.add_argument("joined", type=Path, nargs="+")
    parser.add_argument("--times", action="store_true")
    parser.add_argument("--waits", action="store_true")
    parser.add_argument("--peers", action="store_true")
    args = parser.parse_args()
    card = Card(0)
    if args.times and "V100" not in card.name:
        parser.error("only a V100 can give these times")
    print(card.name, flush=True)
    two = Kind(card, args.singles, "attention")
    versions = [(path.name, Kind(card, path, "attention")) for path in args.joined]
    for layer in (5, 15, 29):
        check(card, layer, args, two, versions)


if __name__ == "__main__":
    main()
