# SPDX-License-Identifier: Apache-2.0
"""Against the runner's other doors on the actual Muse panels and codebook."""
from __future__ import annotations

import ctypes as C
import json
import struct
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "test"))
from card import Card, Kind, Room

WIDTH, WORDS, STRIDE = 6656, 202048, 4096 * 6656 * 2
HALF = np.dtype("<f2")


def same(name: str, got: np.ndarray, expected: np.ndarray) -> None:
    if got.size == 0 or got.shape != expected.shape or got.dtype != expected.dtype:
        raise AssertionError(f"{name}: incompatible results {got.shape} {expected.shape}")
    if not np.array_equal(got.view(np.uint8), expected.view(np.uint8)):
        wrong = np.flatnonzero(got.view(np.uint8).ravel() != expected.view(np.uint8).ravel())
        raise AssertionError(f"{name}: {wrong.size} bad bytes, first at {wrong[0]}")


class Rank:
    def __init__(self, rank: int, count: int, folder: Path, pack: Path) -> None:
        self.rank, self.count = rank, count
        self.card = Card(rank)
        self.context = C.c_void_p()
        self.card("cuCtxGetCurrent", C.byref(self.context))
        self.links = Kind(self.card, folder, "links")
        self.norm = Kind(self.card, folder, "norm")
        self.mul = Kind(self.card, folder, "multiply")
        self.box = Room(self.card, np.zeros(256 + 2 * (count-1) * STRIDE, np.uint8))
        self.generation = 0
        self.temps: list[Room] = []
        self.fields: dict[str, object] = dict(rank=rank, cards=count, stride=STRIDE)
        self.path = pack / f"rank{rank}.hpk"
        with self.path.open("rb") as file:
            head = file.read(24)
            assert head[:8] == b"HONEYPK\0"
            length, = struct.unpack_from("<I", head, 12)
            data = json.loads(file.read(length))
            assert (data["cards"], data["rank"]) == (count, rank)
            self.cap = data["sizes"]["final_logit_softcapping"]
            self.output = data["sizes"]["output_multiplier"]
            self.base = (24 + length + 2097151) // 2097152 * 2097152
            self.tensors = {t["name"]: t for t in data["tensors"]}
        self.table = self.load("dflash2.candidate_selector.predecessor_codebook", HALF)
        self.entries = self.table.shape[0]
        assert self.table.shape == (202240 // count, 256)
        self.shard = Room(self.card, self.table)
        self.post = Room(self.card, self.load("layers.0.post_attention_layernorm.weight", HALF))
        self.next = Room(self.card, self.load("layers.0.pre_feedforward_layernorm.weight", HALF))

    def load(self, name: str, dtype: np.dtype) -> np.ndarray:
        t = self.tensors[name]
        data = np.fromfile(self.path, dtype, t["bytes"] // dtype.itemsize, offset=self.base + t["offset"])
        assert data.nbytes == t["bytes"]
        return data.reshape(t["shape"]) if dtype == HALF else data

    def select(self) -> None:
        self.card("cuCtxSetCurrent", self.context)

    def room(self, x: np.ndarray) -> Room:
        self.temps.append(Room(self.card, np.ascontiguousarray(x)))
        return self.temps[-1]

    def check(self) -> None:
        self.select()
        self.card.wait()
        header = self.box._down(self.box.at, np.empty(16, np.uint8))
        fault, _, generation = struct.unpack("<IIQ", header)
        self.generation += 1
        assert (fault, generation) == (0, self.generation), (self.rank, fault, generation)

    def release(self) -> None:
        self.select()
        for r in self.temps:
            r.free()
        self.temps.clear()


def exchange(ranks: list[Rank], work: list[Callable[[], None]]) -> None:
    for rank, launch in zip(ranks, work, strict=True):
        rank.select()
        launch()
    for rank in ranks:
        rank.check()


def rounding(ranks: list[Rank]) -> None:
    # In FP32, 2^-12 disappears beside 32768. A paired tree also loses
    # 2^-11 beside -32768. The second column catches premature half rounding.
    parts = ((32768, 1), (2**-12, 2**-11), (-32768, 2**-11), (2**-11, 0))
    # Two inputs round to 32768 and 1. Four give 2^-11 and 1 + 2^-10.
    bits = (0x7800, 0x3c00) if len(ranks) == 2 else (0x1000, 0x3c01)
    expected = np.tile(np.array(bits, np.uint16), WIDTH // 2)
    calls, outputs = [], []
    for r in ranks:
        r.select()
        x = r.room(np.tile(np.array(parts[r.rank], HALF), WIDTH // 2))
        outputs.append(x)
        calls.append(r.links.door("sum", **r.fields, rows=1, width=WIDTH, hidden=x))
    exchange(ranks, calls)
    for r, x in zip(ranks, outputs, strict=True):
        r.select()
        same("rounded sum", x.get().view(np.uint16), expected)
        r.release()
    print(f"rank-ordered FP32 then half rounding on {len(ranks)} cards")


def mismatched_table(ranks: list[Rank]) -> None:
    # Last rank calls a valid ID padding. Nobody may consume an unwritten slot.
    last = len(ranks) - 1
    for r in ranks:
        r.select()
        r.links.door("table", **r.fields, rows=1, width=256, entries=r.entries,
                     words=WORDS - int(r.rank == last), word=r.room(np.array([WORDS-1], np.int32)),
                     shard=r.shard, output=r.room(np.zeros((1, 256), HALF)))()
    for r in ranks:
        r.select()
        r.card.wait()
        header = r.box._down(r.box.at, np.empty(16, np.uint8))
        fault, _, generation = struct.unpack("<IIQ", header)
        expected = 8 + (0 if r.rank == last else last)
        if (fault, generation) != (expected, r.generation):
            raise AssertionError(f"rank {r.rank} table mismatch gave {fault} at {generation}, expected fault {expected}")
        r.release()
    print("disagreeing table limits faulted on every card")


def vocabulary(ranks: list[Rank], tiles_first: bool) -> None:
    count = len(ranks)
    columns = ranks[0].entries
    for rows in (1, 8, 160):
        scores = np.full((count, rows, columns), -3, HALF)
        scores[-1, :, WORDS - (count-1)*columns:] = -np.inf
        for row in range(rows):
            scores[row % count, row, row + 1] = 1
            if row % 5 == 0:
                scores[0, row, 19] = 1
            if row % 7 == 4:
                scores[0, row, 18] = -0.
                scores[-1, row, row + 1] = 0.
                scores[row % count, row, row + 1] = 0.
        local = np.argmax(scores, axis=2).astype(np.int32)
        expected = np.argmax(scores.transpose(1, 0, 2).reshape(rows, -1), axis=1).astype(np.int32)
        if rows > 1:
            local[-1, -1] = -1
            expected[-1] = -1
            local[-1, -2] = columns - 1
            expected[-2] = -1
        calls, results = [], []
        for r in ranks:
            r.select()
            best = r.room(np.full(rows, -77, np.int32))
            results.append(best)
            calls.append(r.links.door("best", **r.fields, rows=rows, columns=columns, words=WORDS,
                                      scores=r.room(scores[r.rank]), local=r.room(local[r.rank]), best=best))
        exchange(ranks, calls)
        for r, best in zip(ranks, results, strict=True):
            r.select()
            same("best", best.get(), expected)
            r.release()
        tiles = np.arange(count*rows*((columns+4095)//4096)*64, dtype=np.uint64).reshape(count, rows, -1)
        tiles |= np.uint64(0xC000000000000000)
        gathers = [("scores", scores), ("tiles", tiles)]
        if tiles_first:
            gathers.reverse()
        for name, inputs in gathers:
            calls, results = [], []
            for r in ranks:
                r.select()
                out = r.room(np.zeros_like(inputs))
                results.append(out)
                calls.append(r.links.door(name, **r.fields, rows=rows, columns=columns,
                                          input=r.room(inputs[r.rank]), output=out))
            exchange(ranks, calls)
            for r, out in zip(ranks, results, strict=True):
                r.select()
                same(name, out.get(), inputs)
                r.release()
    for rows in (1, 8, 64, 4096):
        ids = np.arange(rows, dtype=np.int32) * 137 % WORDS
        if rows > 1:
            ids[:8] = [-1, 0, columns-1, columns, WORDS-1, WORDS, 202239, 42]
        reference = np.zeros((rows, 256), HALF)
        calls, results = [], []
        for r in ranks:
            r.select()
            mine = (ids >= 0) & (ids < WORDS) & (ids // columns == r.rank)
            reference[mine] = r.table[ids[mine] % columns]
            out = r.room(np.full_like(reference, np.nan))
            results.append(out)
            calls.append(r.links.door("table", **r.fields, rows=rows, width=256, entries=columns, words=WORDS,
                                      word=r.room(ids), shard=r.shard, output=out))
        exchange(ranks, calls)
        for r, out in zip(ranks, results, strict=True):
            r.select()
            same("table", out.get(), reference)
            r.release()
    print("best including ties, faults and padding, rank-major scores and tiles, real FP16 codebook through 4096 rows")


def open_group(folder: Path, pack: Path) -> list[Rank]:
    count = len(list(pack.glob("rank*.hpk")))
    assert count in (2, 4)
    ranks = [Rank(i, count, folder, pack) for i in range(count)]
    for r in ranks:
        r.select()
        for n in range(4):
            r.fields[f"box{n}"] = ranks[n].box if n < count else None
            if n < count and n != r.rank:
                r.card("cuCtxEnablePeerAccess", ranks[n].context, 0)
    return ranks


def main() -> None:
    folder, pack = map(Path, sys.argv[1:3])
    if sys.argv[3:] not in ([], ["--tiles-first"]):
        raise ValueError("features.py DIR PACK [--tiles-first]")
    ranks = open_group(folder, pack)
    rounding(ranks)
    vocabulary(ranks, sys.argv[3:] == ["--tiles-first"])
    mismatched_table(ranks)
    for r in ranks:
        r.select()
        r.box.get()  # guard check


if __name__ == "__main__":
    main()
