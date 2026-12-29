# SPDX-License-Identifier: Apache-2.0
"""What stands before and behind each part of the drafter on two and four cards, inlet and outlet, and the matrix of its five taps, on Muse's own weights.

    blocks.py LIBRARIES PACK [--speed]

What is right is worked out here in FP64 from the unpacked weights and the same roundings; how far a number may be off follows from the roundings on the way. Then: the same
bits on every card, and for a chat alone as among others, in any sequence of sizes; a late neighbour changes nothing.
"""
from __future__ import annotations

import ctypes as C
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np

from features import HALF, WIDTH, Rank, Room, open_group, same
from beside import unpacked
from rounds import MOST, NOTHING, NOT_SOON, Matrix, fault_of, mails, near, steps, together
from card import Kind

DELTAS, GROUPS = 1664, 416
SHAPES = ((1, 8), (3, 5), (1, 8), (16, 8), (2, 4), (1, 2), (16, 2), (1, 3), (5, 8), (1, 8), (8, 8), (4, 16), (1, 5), (3, 3))  # chats, rows of each
CHATS, BLOCK = 16, 16


def bf(x: np.ndarray) -> np.ndarray:
    """To the nearest BF16, ties to even."""
    bits = np.asarray(x, np.float32).view(np.uint32)
    return ((bits + 32767 + ((bits >> 16) & 1)) & 0xffff0000).astype(np.uint32).view(np.float32).astype(np.float64)


def wide(x: np.ndarray) -> np.ndarray:
    """A number for each sixteen columns, for every column."""
    return np.repeat(x, 16, axis=-1)


class Part:
    """The first layer's attention or MLP of the drafter: its filter, its last matrix, the norm behind it; and rows of 16 chats of 16 rows."""

    def __init__(self, ranks: list[Rank], big: list[dict[str, object]], small: list[dict[str, object]], name: str, last: str, norm: str, seed: int) -> None:
        self.ranks, self.big, self.small, self.name = ranks, big, small, name
        one, at = ranks[0], "dflash2.layers.0."
        self.projection, self.base, self.norm = (one.load(at + part, HALF) for part in (f"{name}_conv.kernel_projection.weight", f"{name}_conv.base_kernel", norm))
        self.rooms = []
        for r in ranks:
            r.select()
            self.rooms.append([Room(r.card, x) for x in (self.projection, self.base, self.norm)])
        self.matrix, rng = Matrix(ranks, at + last), np.random.default_rng(seed)
        shape = (CHATS, BLOCK)
        self.scale = 1. if name == "attention" else 1 / 32
        self.hidden = rng.standard_normal((*shape, WIDTH)).astype(HALF)
        self.x = (rng.standard_normal((*shape, self.matrix.width)) * (4 if name == "attention" else 1)).astype(HALF)
        self.past = bf(rng.standard_normal((*shape, WIDTH)) * 60).astype(np.float32)
        self.delta = rng.standard_normal((*shape, DELTAS)).astype(HALF)
        self.known: dict[tuple[str, int], np.ndarray] = {}

    def inlet(self, r: Rank, chats: int, block: int, behind: dict[str, object] = NOTHING) -> tuple[Callable[[], None], dict[str, Room]]:
        rows = chats * block
        out = dict(delta=r.room(np.full((rows, DELTAS), np.nan, HALF)), output=r.room(np.full((rows, WIDTH), np.nan, HALF)))
        projection, base, _ = self.rooms[r.rank]
        return r.links.door("inlet", **self.small[r.rank], chats=chats, block=block, scale=self.scale, input=r.room(self.hidden[:chats, :block].reshape(rows, WIDTH)),
                            weight=projection, base=base, **out, **behind), out

    def outlet(self, r: Rank, chats: int, block: int) -> tuple[Callable[[], None], dict[str, Room]]:
        rows, local = chats * block, self.matrix.width // r.count
        part = lambda x: r.room(x[:chats, :block].reshape(rows, *x.shape[2:]))
        out = dict(past=part(self.past), hidden=r.room(np.full((rows, WIDTH), np.nan, HALF)))
        _, base, norm = self.rooms[r.rank]
        return r.links.door("outlet", **self.big[r.rank], chats=chats, block=block, width=local, factor=self.matrix.scale / 256, **self.matrix.shares[r.rank],
                            input=part(self.x[..., r.rank * local:(r.rank + 1) * local]),
                            delta=part(self.delta), base=base, weight=norm, **out), out

    def go(self, which: str, chats: int, block: int, late: int | None = None, laps: int = 1) -> None:
        work, outs = {}, {}
        for r in self.ranks:
            r.select()
            launch, outs[r.rank] = getattr(self, which)(r, chats, block)
            work[r.rank] = [launch]
        together(self.ranks, work, late, laps)
        for r in self.ranks:
            assert fault_of(r) == 0, (self.name, which, chats, block, r.rank, fault_of(r))
            if laps > 1:
                continue
            for part, room in outs[r.rank].items():
                got = room.get()
                got = got.reshape(chats, block, -1)
                known = self.known.setdefault((part, block if part in ("past", "hidden", "output") else 0), np.full((CHATS, BLOCK, got.shape[-1]), np.nan, got.dtype))
                new = np.isnan(known[:chats, :block, 0])
                known[:chats, :block][new] = got[new]
                same(f"{self.name} {which} {chats} chats of {block} rank {r.rank} {part}", got, known[:chats, :block])
            r.release()

    def filtered(self, side: int, delta: np.ndarray, x: np.ndarray, off: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
        """One side of the filter over [chat][row][column], and how far it may be off when x may be."""
        k = [self.base[side, tap].astype(np.float64) + wide(delta[..., (2 * side + tap) * GROUPS:(2 * side + tap + 1) * GROUPS].astype(np.float64)) for tap in range(2)]
        before, less = np.zeros_like(x), np.zeros_like(x)
        before[:, 1:], less[:, 1:] = x[:, :-1], np.broadcast_to(off, x.shape)[:, :-1]
        return k[0] * x + k[1] * before, np.abs(k[0]) * off + np.abs(k[1]) * less

    def right(self) -> None:
        cards, rounding = len(self.ranks), np.where(np.arange(WIDTH) % 2, 0.5, 1)  # a share loses half a step, a whole one in the columns whose last bit is the mark
        # The filter's matrix.
        local = WIDTH // cards
        parts = [self.hidden[..., k * local:(k + 1) * local].astype(np.float64) @ self.projection[:, k * local:(k + 1) * local].T.astype(np.float64) for k in range(cards)]
        exact, delta = sum(parts), self.known["delta", 0]
        there = ~np.isnan(delta[..., 0])
        near(f"{self.name} deltas", delta[there], exact[there], (steps(exact) * 0.51 + sum(steps(p) for p in parts) * rounding[:DELTAS] + 2e-6 * np.abs(exact).max())[there])
        # Its first side, from the deltas that came.
        for (part, block), got in self.known.items():
            if part == "output":
                some = ~np.isnan(got[:, 0, 0])
                y, _ = self.filtered(0, delta[some][:, :block], self.hidden[some][:, :block].astype(np.float64), 0.)
                near(f"{self.name} first side, blocks of {block}", got[some][:, :block], y * self.scale, (steps(y) * self.scale + steps(y * self.scale)) * 0.51 + 1e-6)
            if part == "past":
                some = ~np.isnan(got[:, 0, 0])
                local, shares = self.matrix.width // cards, []
                for k in range(cards):
                    x = self.x[some][:, :block, k * local:(k + 1) * local].astype(np.float64)
                    share = np.concatenate([x @ self.matrix.numbers[c:c + 832, k * local:(k + 1) * local].T.astype(np.float64) for c in range(0, WIDTH, 832)], axis=-1)
                    shares.append(share * self.matrix.scale / 256)
                x = sum(shares)
                y, off = self.filtered(1, self.delta[some][:, :block], x, steps(x) * 0.51 + sum(steps(s) for s in shares) * rounding + 1e-6)
                r = y * 256 + self.past[some][:, :block]
                past = got[some][:, :block].astype(np.float64)
                near(f"{self.name} residual, blocks of {block}", past, r, (off + steps(y) * 0.51) * 256 + np.abs(r) * 2.0**-8 + 1e-6)
                hidden = past / np.sqrt((past**2).mean(axis=-1, keepdims=True) + 1e-5) * bf(self.norm)
                near(f"{self.name} norm, blocks of {block}", self.known["hidden", block][some][:, :block], hidden, np.abs(hidden) * 2.0**-8 * 1.01 + steps(hidden))
        print(f"{cards} cards, {self.name}: filter, residual and norm right against FP64, the same bits on all cards and alone as among others", flush=True)


class Behind:
    """What gets the filter's first side: Q, K and V, or gate and up with the drafter's activation. Each card has its share of the columns."""

    def __init__(self, ranks: list[Rank], folder: Path, part: Part) -> None:
        self.part, self.ranks = part, ranks
        names = [f"dflash2.layers.0.{name}_proj.weight" for name in (("self_attn.q", "self_attn.k", "self_attn.v") if part.name == "attention" else ("mlp.gate", "mlp.up"))]
        tensors = ranks[0].tensors
        self.scale, self.columns = [tensors[name]["global_scale"] for name in names], [tensors[name]["shape"][0] for name in names]
        self.alone, self.whole, self.draft = [], [], []
        for r in ranks:
            r.select()
            codes, scales = ([r.load(name + more, np.dtype("u1")) for name in names] for more in ("", "_scale"))
            self.alone.append([(Room(r.card, c), Room(r.card, s)) for c, s in zip(codes, scales)])
            self.whole.append([Room(r.card, np.concatenate(x)) for x in (codes, scales)])
            self.draft.append(Kind(r.card, folder, "draft"))

    def go(self, chats: int, block: int, parts: int, late: int | None) -> None:
        """In the program of the filter, and as programs of their own: the same bits."""
        part, rows, work, outs = self.part, chats * block, {}, {}
        q, more = self.columns[0], self.columns[1:]
        for r in self.ranks:
            r.select()
            rooms = [r.room(np.full((rows, n), np.nan, HALF)) for n in (self.columns if part.name == "attention" else self.columns[:1])]
            codes, scales = self.whole[r.rank]
            fields = dict(parts=parts, next_columns=sum(self.columns), more_columns=q, next_codes=codes, next_scales=scales, gate=None, q=rooms[0],
                          **(part.matrix.soon(r) if block % 2 else NOT_SOON))
            if part.name == "attention":
                fields |= dict(what=1, kv_columns=more[0], k=rooms[1], v=rooms[2], next_scale=(self.scale[0], 0., *self.scale[1:]))
            else:
                fields |= dict(what=3, kv_columns=0, k=None, v=None, next_scale=(*self.scale, 0., 0.))
            launch, out = part.inlet(r, chats, block, fields)
            work[r.rank], outs[r.rank] = [launch], (out["output"], rooms)
        together(self.ranks, work, late)
        for r in self.ranks:
            assert fault_of(r) == 0, (part.name, chats, block, r.rank, fault_of(r))
            first, rooms = outs[r.rank]
            same(f"{part.name} {chats} chats of {block} rank {r.rank} first side", first.get().reshape(chats, block, -1), part.known["output", block][:chats, :block])
            wanted = [r.room(np.full((rows, n), np.nan, HALF)) for n in self.columns]
            for (codes, scales), scale, n, out in zip(self.alone[r.rank], self.scale, self.columns, wanted):
                r.mul.door("plain", rows=rows, width=WIDTH, columns=n, parts=parts, scale=scale, codes=codes, scales=scales, input=first,
                           sums=r.room(np.zeros(2 * n * parts * 8, np.float32)), met=r.room(np.zeros(n // 32 + 1, np.uint32)), output=out)()
            if part.name == "mlp":
                gate, up = wanted
                wanted = [r.room(np.full((rows, q), np.nan, HALF))]
                self.draft[r.rank].door("product", rows=rows, columns=q, gate=gate, up=up, output=wanted[0], restore=None)()
            r.card.wait()
            for k, (got, right) in enumerate(zip(rooms, wanted)):
                assert np.isfinite(right.get()).all()
                same(f"{part.name} {chats} chats of {block} in {parts} parts, rank {r.rank}, matrix {k} behind the filter", got.get(), right.get())
            r.release()

    def all(self) -> None:
        for chats, block in ((1, 8), (2, 4), (2, 8), (1, 2), (3, 5), (1, 5), (8, 2), (1, 3), (3, 3)):
            for parts in (8, 4, 2, 1):
                self.go(chats, block, parts, block % len(self.ranks) if parts == 8 else None)
        print(f"{len(self.ranks)} cards, {self.part.name}: what gets the first side has the bits of the round's own multiply, 1 to 8 parts", flush=True)


def taps(ranks: list[Rank], big: list[dict[str, object]]) -> None:
    """The five taps' matrix, 33,280 wide, lies whole on every card; each takes its share."""
    name, rows, width = "dflash2.fc.weight", 80, 5 * WIDTH
    x = np.random.default_rng(5).standard_normal((rows, width)).astype(HALF)
    codes, scales = ranks[0].load(name, np.dtype("u1")), ranks[0].load(name + "_scale", np.dtype("u1"))
    some = np.unique(np.r_[np.arange(0, WIDTH, 61), 0, 1, 31, 32, WIDTH - 1])
    numbers, scale, local = unpacked(codes.reshape(WIDTH, -1), scales.reshape(WIDTH, -1), some), ranks[0].tensors[name]["global_scale"], width // len(ranks)
    shares = [x[:, k * local:(k + 1) * local].astype(np.float64) @ numbers[:, k * local:(k + 1) * local].T * scale for k in range(len(ranks))]
    rooms = {}
    for r in ranks:
        r.select()
        rooms[r.rank] = Room(r.card, codes), Room(r.card, scales)
    known = None
    for n in (1, 5, 8, 33, 80):
        work, outs = {}, {}
        for r in ranks:
            r.select()
            outs[r.rank] = r.room(np.full((n, WIDTH), np.nan, HALF))
            work[r.rank] = [r.links.door("finish", **big[r.rank], rows=n, width=local, shares=r.count, factor=scale, codes=rooms[r.rank][0], scales=rooms[r.rank][1],
                                         input=r.room(x[:n]), output=outs[r.rank], eps=0., weight=None)]
        together(ranks, work)
        for r in ranks:
            assert fault_of(r) == 0
            got = outs[r.rank].get()
            if n == 1 and known is None:
                known = np.full((rows, WIDTH), np.nan, HALF)
            new = np.isnan(known[:n, 0])
            known[:n][new] = got[new]
            same(f"taps {n} rows rank {r.rank}", got, known[:n])
            r.release()
    exact = sum(shares)
    near("taps", known[:, some], exact, steps(exact) * 0.51 + sum(steps(s) for s in shares) * np.where(some % 2, 0.5, 1) + 4e-6 * np.abs(exact).max())
    print(f"{len(ranks)} cards, the five taps' matrix: right against FP64, the same bits on all cards and for 1 to {rows} rows", flush=True)


def kept(ranks: list[Rank], big: list[dict[str, object]]) -> None:
    """What the drafter keeps of up to sixteen rows, in one program and in seventeen: the same bits in every slot, and no other slot touched."""
    fc, width, slots = "dflash2.fc.weight", 5 * WIDTH, 64
    rng = np.random.default_rng(8)
    x, norm = rng.standard_normal((16, width)).astype(HALF), ranks[0].load("dflash2.hidden_norm.weight", HALF)
    angles = rng.uniform(-3, 3, (16, 64))
    angles = np.concatenate([np.cos(angles), np.sin(angles)], axis=1).astype(np.float32)
    names = [f"dflash2.layers.{k}.self_attn." for k in range(5)]
    tensors, columns, heads = ranks[0].tensors, 1024 // len(ranks), 8 // len(ranks)
    factors = tuple(tensors[name + part]["global_scale"] for name in names for part in ("k_proj.weight", "v_proj.weight"))
    rooms = []
    for r in ranks:
        r.select()
        load = lambda name: r.load(name, np.dtype("u1"))
        rooms.append(dict(codes=Room(r.card, load(fc)), scales=Room(r.card, load(fc + "_scale")), weight=Room(r.card, norm),
                          k=[[Room(r.card, load(f"{name}k_proj.weight{more}")) for more in ("", "_scale")] for name in names],
                          v=[[Room(r.card, load(f"{name}v_proj.weight{more}")) for more in ("", "_scale")] for name in names],
                          both=[[Room(r.card, np.concatenate([load(f"{name}{part}_proj.weight{more}") for part in "kv"])) for more in ("", "_scale")] for name in names],
                          norms=[Room(r.card, r.load(name + "k_norm.weight", HALF)) for name in names]))
    old = rng.standard_normal((2, 5, slots, heads, 128)).astype(HALF)
    for rows, late in ((8, None), (16, None), (1, None), (5, 1), (9, 0), (3, None), (8, 0), (2, None), (13, 1), (7, None)):
        path, places = rng.permutation(rows).astype(np.int32), rng.permutation(slots)[:rows].astype(np.int32)
        if rows > 2:
            places[1] = -1
        work, outs = {}, {}
        for r in ranks:
            r.select()
            here = rooms[r.rank]
            fields = dict(**big[r.rank], rows=rows, width=width // r.count, factor=tensors[fc]["global_scale"], codes=here["codes"], scales=here["scales"], input=r.room(x[:rows]), eps=1e-5,
                          weight=here["weight"])
            where = dict(rows=rows, slots=slots, path=r.room(path) if rows != 3 else None, places=r.room(places), angles=r.room(angles[:rows]))
            keys, values, normed = r.room(old[0]), r.room(old[1]), r.room(np.full((rows, WIDTH), np.nan, HALF))
            outs[r.rank] = keys, values, normed, fields, where
            work[r.rank] = [r.links.door("keep", **fields, normed=normed, parts=8, factors=factors, kv=r.room(np.zeros((10, rows, columns), HALF)), keys=keys, values=values,
                                         **{k: v for k, v in where.items() if k != "rows"}, **{f"codes{k}": here["both"][k][0] for k in range(5)},
                                         **{f"scales{k}": here["both"][k][1] for k in range(5)}, **{f"norm{k}": here["norms"][k] for k in range(5)})]
        together(ranks, work, late)
        plain, work = {}, {}
        for r in ranks:
            assert fault_of(r) == 0, (rows, r.rank, fault_of(r))
            *_, fields, _ = outs[r.rank]
            plain[r.rank] = r.room(np.full((rows, WIDTH), np.nan, HALF)), r.room(np.full((rows, WIDTH), np.nan, HALF))
            work[r.rank] = [r.links.door("finish", **fields | dict(weight=weight), shares=r.count, output=out) for weight, out in zip((None, fields["weight"]), plain[r.rank])]
        together(ranks, work)
        for r in ranks:
            assert fault_of(r) == 0
            here, (keys, values, normed, _, where) = rooms[r.rank], outs[r.rank]
            sums, wanted = (room.get() for room in plain[r.rank])
            exact = sums.astype(np.float64)
            exact = exact / np.sqrt((exact**2).mean(axis=1, keepdims=True) + 1e-5) * norm
            near("the taps' norm", wanted, exact, steps(exact) * 0.51 + np.abs(exact) * 2.0**-20)
            same(f"kept {rows} rows, rank {r.rank}, norm", normed.get(), wanted)
            for layer in range(5):
                both = []
                for part in "kv":
                    both.append(r.room(np.zeros((rows, columns), HALF)))
                    r.mul.door("plain", rows=rows, width=WIDTH, columns=columns, parts=8, scale=factors[2 * layer + (part == "v")], codes=here[part][layer][0], scales=here[part][layer][1],
                               input=plain[r.rank][1], sums=r.room(np.zeros(2 * columns * 8 * 8, np.float32)), met=r.room(np.zeros(columns // 32 + 1, np.uint32)), output=both[-1])()
                own = [r.room(old[k, layer]) for k in range(2)]
                r.links.door("remember", cards=r.count, **where, weight=here["norms"][layer], k=both[0], v=both[1], keys=own[0], values=own[1])()
                r.card.wait()
                same(f"kept {rows} rows, rank {r.rank}, layer {layer}, keys", keys.get()[layer], own[0].get())
                same(f"kept {rows} rows, rank {r.rank}, layer {layer}, values", values.get()[layer], own[1].get())
                assert (own[0].get() != old[0, layer]).any(axis=(1, 2)).sum() == (places >= 0).sum()
            r.release()
    print(f"{len(ranks)} cards, what the drafter keeps of 1 to 16 rows: the bits of the single programs, and nothing else changed", flush=True)


def speed(part: Part) -> None:
    for chats, block in ((1, 8), (4, 5), (16, 8)):
        for which in ("inlet", "outlet"):
            part.go(which, chats, block, laps=100)
            took = []
            for r in part.ranks:
                r.select()
                ms = C.c_float()
                r.card("cuEventElapsedTime", C.byref(ms), r.card.start, r.card.stop)
                took.append(ms.value * 10)
                r.release()
            print(f"{len(part.ranks)} cards, {part.name}, {chats} chats of {block}: {which} {max(took):.1f} us", flush=True)


def main(folder: Path, pack: Path, fast: bool) -> None:
    ranks = open_group(folder, pack)
    big, small = mails(ranks), mails(ranks, DELTAS)
    parts = [Part(ranks, big, small, "attention", "self_attn.o_proj.weight", "post_attention_layernorm.weight", 1),
             Part(ranks, big, small, "mlp", "mlp.down_proj.weight", "input_layernorm.weight", 2)]
    if fast:
        for part in parts:
            speed(part)
        return
    for chats, block in SHAPES:
        assert chats * block <= MOST
        for part in parts:
            part.go("inlet", chats, block)
            part.go("outlet", chats, block)
    for part in parts:
        part.right()
        Behind(ranks, folder, part).all()
        for late in range(len(ranks)):
            part.go("inlet", 2, 4, late)
            part.go("outlet", 2, 4, late)
    print("a neighbour that comes 20 ms late changes nothing", flush=True)
    taps(ranks, big)
    kept(ranks, big)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), "--speed" in sys.argv)
