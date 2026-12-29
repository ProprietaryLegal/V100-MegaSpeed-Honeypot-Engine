# SPDX-License-Identifier: Apache-2.0
"""The rows of a round on two and four cards: finish and sandwich on Muse's own O and down, and the matrix that a sandwich multiplies behind its norm.

    rounds.py LIBRARIES PACK [--speed | --layer]

What is right comes from sums in FP64 over the unpacked weights of all cards and from the norms worked out here. Then: every card holds the same bits; a row's bits do not
depend on how many stand beside it nor on how often something was sent before; a late neighbour changes nothing; a missing one is a fault with its number, and nobody writes
after that. What the matrix behind the norm gives is bit for bit what the round's own multiply (kernels/multiply) makes of the same rows.
"""
from __future__ import annotations

import ctypes as C
import struct
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from features import HALF, WIDTH, Rank, Room, open_group, same
from beside import unpacked
from card import Gate

MOST = 160
SIZES = (1, 8, 3, 16, 2, 9, 1, 33, 5, 64, 80, 7, 160, 4, 81, 6, 128, 1, 8)
EPS = (1e-8, 1e-5)
GATES: dict[int, Gate] = {}


class Matrix:
    """O or down: each card's share, and all shares as numbers."""

    def __init__(self, ranks: list[Rank], name: str) -> None:
        self.scale = ranks[0].tensors[name]["global_scale"]
        self.shares: list[dict[str, Room]] = []
        numbers = []
        for r in ranks:
            r.select()
            codes, scales = r.load(name, np.dtype("u1")), r.load(name + "_scale", np.dtype("u1"))
            self.shares.append(dict(codes=Room(r.card, codes), scales=Room(r.card, scales)))
            numbers.append(unpacked(codes.reshape(WIDTH, -1), scales.reshape(WIDTH, -1), np.arange(WIDTH)).astype(np.float32))  # exact: 4 bits times 4 bits
        self.numbers = np.concatenate(numbers, axis=1)
        self.width = self.numbers.shape[1]

    def soon(self, r: Rank) -> dict[str, object]:
        """For the program before the one that multiplies this."""
        return dict(soon_width=self.width // r.count, **{f"soon_{name}": room for name, room in self.shares[r.rank].items()})


class Behind:
    """The first matrix of the next part: Q, gate, K and V for `split`, gate and up for `silu`; each card's own share of the columns."""

    def __init__(self, ranks: list[Rank], what: str) -> None:
        self.what, self.outputs = what, ("q", "gate", "k", "v") if what == "split" else ("q",)
        names = [f"layers.0.{part}_proj.weight" for part in (("self_attn.q", "self_attn.gate", "self_attn.k", "self_attn.v") if what == "split" else ("mlp.gate", "mlp.up"))]
        tensors = ranks[0].tensors
        self.scale = tuple(tensors[name]["global_scale"] for name in names)
        self.columns, self.kv = tensors[names[0]]["shape"][0], tensors[names[-1]]["shape"][0] if what == "split" else 0
        self.places = []
        for r in ranks:
            r.select()
            self.places.append([Room(r.card, np.concatenate([r.load(name + more, np.dtype("u1")) for name in names])) for more in ("", "_scale")])

    def cuts(self) -> list[int]:
        """In so many parts of the width it can stand behind a sandwich: the 160 blocks of that program have eight warps each."""
        units = (self.columns + self.kv) // (32 if self.what == "silu" else 16)
        return [parts for parts in (8, 4, 2, 1) if units * parts <= 8 * 160]

    def rooms(self, r: Rank, rows: int) -> dict[str, Room]:
        return {name: r.room(np.full((rows, self.columns if name in ("q", "gate") else self.kv), np.nan, HALF)) for name in self.outputs}

    def fields(self, r: Rank, parts: int, out: dict[str, Room], soon: Matrix | None = None) -> dict[str, object]:
        """The fields of a sandwich. `soon`: what the program after it multiplies, whose first codes it asks for."""
        codes, scales = self.places[r.rank]
        return dict(what=1 if self.what == "split" else 2, next_columns=2 * (self.columns + self.kv), more_columns=self.columns, kv_columns=self.kv, parts=parts,
                    next_scale=(*self.scale, 0., 0.)[:4],
                    next_codes=codes, next_scales=scales, **{name: out.get(name) for name in ("q", "gate", "k", "v")}, **(soon.soon(r) if soon else NOT_SOON))

    def alone(self, r: Rank, rows: int, parts: int, hidden: Room, out: dict[str, Room]) -> Callable[[], None]:
        """The round's own multiply."""
        codes, scales = self.places[r.rank]
        pairs = (self.columns + self.kv) // 32 if self.what == "split" else self.columns // 32
        rest = dict(rows=rows, width=WIDTH, columns=self.columns, parts=parts, codes=codes, scales=scales, input=hidden,
                    sums=r.room(np.zeros((pairs * 64 * parts * 8 * -(-rows // 8)), np.float32)), met=r.room(np.zeros((pairs + 1) * 2, np.uint32)))
        if self.what == "split":
            return r.mul.door("split", **rest, kv_columns=self.kv, scale=self.scale, **out)
        return r.mul.door("silu", **rest, scale=self.scale, output=out["q"])


NOT_SOON = dict(soon_width=0, soon_codes=None, soon_scales=None)
NOTHING = dict(what=0, next_columns=0, more_columns=0, kv_columns=0, parts=0, next_scale=(0., 0., 0., 0.), next_codes=None, next_scales=None, q=None, gate=None, k=None, v=None,
               **NOT_SOON)


def mails(ranks: list[Rank], columns: int = WIDTH) -> list[dict[str, object]]:
    """Gives every card a mail for rows of so many columns, all zeros; for each card the fields that say where all of them are."""
    rooms = []
    for r in ranks:
        r.select()
        rooms.append(Room(r.card, np.zeros(768 * MOST + 4 * len(ranks) * MOST * columns, np.uint8)))
    return [dict(rank=r.rank, cards=r.count, most=MOST, state=r.box, columns=columns, **{f"mail{n}": rooms[n] if n < len(rooms) else None for n in range(4)}) for r in ranks]


def together(ranks: list[Rank], work: dict[int, list[Callable[[], None]]], late: int | None = None, laps: int = 1) -> None:
    """Launches on every card behind a closed gate, then lets all cards go at once, one of them 20 ms later: a host that is slow to launch is no late neighbour."""
    closed: list[Gate] = []
    try:
        for r in ranks:
            r.select()
            if r.rank not in GATES:
                GATES[r.rank] = Gate(r.card)
            GATES[r.rank].close()
            closed.append(GATES[r.rank])
            r.card("cuEventRecord", r.card.start, r.card.queue)
            for _ in range(laps):
                for launch in work[r.rank]:
                    launch()
            r.card("cuEventRecord", r.card.stop, r.card.queue)
    except BaseException:
        for gate in closed:  # or whoever tidies up waits behind them for ever
            gate.open()
        raise
    for r in sorted(ranks, key=lambda r: r.rank == late):
        if r.rank == late:
            time.sleep(0.02)
        GATES[r.rank].open()


def fault_of(r: Rank) -> int:
    r.select()
    r.card.wait()
    return struct.unpack("<I", r.box._down(r.box.at, np.empty(4, np.uint8)))[0]


def steps(x: np.ndarray) -> np.ndarray:
    """The distance to the next half."""
    return np.spacing(np.maximum(np.abs(x), 2.0**-14).astype(HALF)).astype(np.float64)


def norms(x: np.ndarray, past: np.ndarray, weights: tuple[np.ndarray, np.ndarray], gemma: bool) -> list[tuple[np.ndarray, np.ndarray]]:
    """Hidden and past after the norm behind the part, the residual and the norm before the next, in FP64 between the roundings to halves; and how far off each number may be:
    the card works in FP32, so each number that it rounds may fall to the other side, a step of what is rounded there."""
    after, before = (w.astype(np.float64) for w in weights)
    x = x.astype(np.float64)
    first = 1 / np.sqrt((x**2).mean(axis=1, keepdims=True) + EPS[0])
    part = (x * first * (1 + after)).astype(HALF).astype(np.float64)
    r = (part + past).astype(HALF).astype(np.float64)
    off = (steps(part) + steps(r)) * 1.01
    by = 1 / np.sqrt((r**2).mean(axis=1, keepdims=True) + EPS[1]) * (1 + before if gemma else before)
    return [(r * by, off * np.abs(by) + steps(r * by) * 1.01), (r, off)]


def near(what: str, got: np.ndarray, wanted: np.ndarray, off: np.ndarray) -> None:
    assert np.isfinite(got).all() and got.any(), what
    worst = (np.abs(got.astype(np.float64) - wanted) / off).max()
    assert worst <= 1, f"{what}: {worst:.2f} times as far off as it may be"


class Round:
    """One matrix, and rows that stay the same however many of them go."""

    def __init__(self, ranks: list[Rank], mail: list[dict[str, object]], suffix: str, seed: int) -> None:
        self.ranks, self.mail, self.suffix, self.matrix = ranks, mail, suffix, Matrix(ranks, f"layers.0.{suffix}.weight")
        rng = np.random.default_rng(seed)
        self.x = rng.standard_normal((MOST, self.matrix.width)).astype(HALF)
        self.past = rng.standard_normal((MOST, WIDTH)).astype(HALF)
        local, self.parts = self.matrix.width // len(ranks), []
        for k in range(len(ranks)):
            part, mine = np.empty((MOST, WIDTH)), slice(k * local, (k + 1) * local)
            for first in range(0, WIDTH, 832):
                part[:, first:first + 832] = self.x[:, mine].astype(np.float64) @ self.matrix.numbers[first:first + 832, mine].T.astype(np.float64)
            self.parts.append(part * self.matrix.scale)
        self.exact = sum(self.parts)
        self.known: dict[str, np.ndarray] = {}

    def door(self, r: Rank, rows: int, how: str, behind: dict[str, object] = NOTHING) -> tuple[Callable[[], None], tuple[Room, ...]]:
        local = self.matrix.width // r.count
        fields = dict(**self.mail[r.rank], **self.matrix.shares[r.rank], rows=rows, width=local, factor=self.matrix.scale,
                      input=r.room(self.x[:rows, r.rank * local:(r.rank + 1) * local]))
        out = r.room(np.full((rows, WIDTH), np.nan, HALF))
        if how == "finish":
            return r.links.door("finish", **fields, shares=1, output=out, eps=0., weight=None), (out,)
        past = r.room(self.past[:rows])
        return r.links.door("sandwich", **fields, post_eps=EPS[0], next_eps=EPS[1], next_gemma=how == "gemma", hidden=out, past=past, post=r.post, next=r.next, **behind), (out, past)

    def all(self, ranks: list[Rank], rows: int, how: str, late: int | None = None, laps: int = 1) -> dict[int, tuple[Room, ...]]:
        """On these cards. What each of them wrote."""
        work, outs = {}, {}
        for r in ranks:
            r.select()
            launch, outs[r.rank] = self.door(r, rows, how)
            work[r.rank] = [launch]
        together(ranks, work, late, laps)
        return outs

    def go(self, rows: int, how: str, late: int | None = None) -> None:
        outs = self.all(self.ranks, rows, how, late)
        what = f"{self.suffix} {rows} rows {how}"
        for r in self.ranks:
            assert fault_of(r) == 0, (what, r.rank, fault_of(r))
            for part, out in zip(("out", "past"), outs[r.rank]):
                got = out.get()
                known = self.known.setdefault(f"{how} {part}", np.full((MOST, WIDTH), np.nan, HALF))
                new = np.isnan(known[:rows, 0])
                known[:rows][new] = got[new]
                same(f"{what} rank {r.rank} {part}", got, known[:rows])  # the same on all cards and beside any number of rows
            r.release()

    def right(self) -> None:
        sums = self.known["finish out"]
        # Half a step for the last rounding; for each card's share half a step, a whole one in the columns whose last bit is the mark; and what an FP32 sum of so many
        # products may lose.
        limit = (steps(self.exact) / 2 + sum(steps(part) for part in self.parts) * np.where(np.arange(WIDTH) % 2, 0.5, 1)
                 + self.matrix.width / 4 * 2.0**-23 * np.sqrt((self.exact**2).mean()))
        off = np.abs(sums - self.exact)
        assert np.isfinite(sums).all() and (off <= limit).all(), f"{self.suffix}: {(off / limit).max():.2f} times the error allowed"
        one = self.ranks[0]
        one.select()
        for how in ("gemma", "plain"):
            for part, (wanted, off_by) in zip(("out", "past"), norms(sums, self.past, (one.post.get(), one.next.get()), how == "gemma")):
                near(f"{self.suffix} {how} {part}", self.known[f"{how} {part}"], wanted, off_by)
        print(f"{len(self.ranks)} cards, {self.suffix}: right against FP64 (largest error {(off / limit).max():.2f} of what is allowed), "
              f"the same bits on all cards and beside 1 to {MOST} rows", flush=True)


def followed(round_: Round, behind: Behind, soon: Matrix) -> None:
    """A sandwich with the next matrix behind it: the sandwich's own bits, and those of the round's multiply."""
    for rows in (8, 1, 16, 5, 3, 9, 8, 2, 7, 12, 4, 6):
        for parts in behind.cuts():
            how, work, outs = "plain" if rows == 3 else "gemma", {}, {}
            for r in round_.ranks:
                r.select()
                got = behind.rooms(r, rows)
                launch, (out, past) = round_.door(r, rows, how, behind.fields(r, parts, got, soon if rows % 2 else None))
                work[r.rank], outs[r.rank] = [launch], (out, past, got)
            together(round_.ranks, work, late=rows % len(round_.ranks) if parts == behind.cuts()[0] else None)
            what = f"{round_.suffix} {rows} rows {how}, then {behind.what} in {parts} parts"
            for r in round_.ranks:
                assert fault_of(r) == 0, (what, r.rank, fault_of(r))
                out, past, got = outs[r.rank]
                same(f"{what} rank {r.rank} out", out.get(), round_.known[f"{how} out"][:rows])
                same(f"{what} rank {r.rank} past", past.get(), round_.known[f"{how} past"][:rows])
                wanted = behind.rooms(r, rows)
                behind.alone(r, rows, parts, out, wanted)()
                r.card.wait()
                for name in behind.outputs:
                    assert np.isfinite(wanted[name].get()).all()
                    same(f"{what} rank {r.rank} {name}", got[name].get(), wanted[name].get())
                r.release()
    print(f"{len(round_.ranks)} cards, {round_.suffix} with {behind.what} behind it: the bits of the round's own multiply, 1 to 16 rows, {'/'.join(map(str, behind.cuts()))} parts", flush=True)


def missing(round_: Round) -> None:
    *there, gone = round_.ranks
    round_.all(there, 8, "gemma")
    start = time.monotonic()
    for r in there:
        assert fault_of(r) == 4 + gone.rank, (r.rank, fault_of(r))
    assert time.monotonic() - start < 1
    later = round_.all(there, 8, "finish")
    for r in there:
        r.select()
        r.card.wait()
        assert np.isnan(later[r.rank][0].get()).all()
        r.release()
    print(f"card {gone.rank} missing: a fault on every other card in time, and nothing written after it", flush=True)


def speed(round_: Round) -> None:
    """A sandwich a hundred times in line on every card."""
    for rows in (1, 2, 4, 8, 16, 32, 64):
        round_.all(round_.ranks, rows, "gemma", laps=100)
        took = [elapsed(r) for r in round_.ranks]
        for r in round_.ranks:
            assert fault_of(r) == 0
            r.release()
        print(f"{len(round_.ranks)} cards, {round_.suffix}, {rows} rows: {max(took):.1f} us", flush=True)


def layer(o: Round, down: Round, silu: Behind, split: Behind) -> None:
    """O, norm, gate and up, down, norm, Q gate K V: a hundred times in line, each matrix by itself, and for up to sixteen rows as two programs."""
    for rows in (1, 4, 8, 12, 16, 24, 32, 40, 48, 64):
        for joined in (False, True)[:1 if rows > 16 else 2]:
            work = {}
            for r in o.ranks:
                r.select()
                work[r.rank] = []
                for one, behind in ((o, silu), (down, split)):
                    parts = behind.cuts()[0]
                    out = behind.rooms(r, rows)
                    if joined:
                        work[r.rank].append(one.door(r, rows, "gemma", behind.fields(r, parts, out, (down if one is o else o).matrix))[0])
                    else:
                        launch, (hidden, _) = one.door(r, rows, "gemma")
                        work[r.rank] += [launch, behind.alone(r, rows, parts, hidden, out)]
            together(o.ranks, work, laps=100)
            took = max(elapsed(r) for r in o.ranks)
            for r in o.ranks:
                assert fault_of(r) == 0
                r.release()
            print(f"{len(o.ranks)} cards, {rows} rows, O > gate and up > down > Q gate K V, {'joined' if joined else 'one by one'}: {took:.1f} us", flush=True)


def elapsed(r: Rank) -> float:
    r.select()
    r.card("cuEventSynchronize", r.card.stop)
    ms = C.c_float()
    r.card("cuEventElapsedTime", C.byref(ms), r.card.start, r.card.stop)
    return ms.value * 10


def main(folder: Path, pack: Path, fast: bool) -> None:
    ranks = open_group(folder, pack)
    mail = mails(ranks)
    rounds = [Round(ranks, mail, "self_attn.o_proj", 1), Round(ranks, mail, "mlp.down_proj", 2)]
    silu, split = Behind(ranks, "silu"), Behind(ranks, "split")
    if fast:
        layer(*rounds, silu, split)
        for one in rounds if "--speed" in sys.argv else []:
            speed(one)
        return
    for one in rounds:
        for rows in SIZES:
            for how in ("finish", "gemma", "plain"):
                one.go(rows, how)
        one.right()
        followed(one, *((silu, rounds[1].matrix) if one is rounds[0] else (split, rounds[0].matrix)))
        for late in range(len(ranks)):
            one.go(8, "gemma", late)
            one.go(64, "finish", late)
    print("a neighbour that comes 20 ms late changes nothing", flush=True)
    missing(rounds[0])


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), bool({"--speed", "--layer"} & set(sys.argv)))
