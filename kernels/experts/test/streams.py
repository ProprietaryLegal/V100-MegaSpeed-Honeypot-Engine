# SPDX-License-Identifier: Apache-2.0
"""streams.py OURS OLD DATA [--times]: the exchange that ends a half of a DeepSeek layer, and the coefficients that the exchange leaves to be
made, beside the twelve-card build's programs and beside what that build served. An attention that makes them on the way makes the same,
and reads as it does without.

OURS holds libhoneypot_{links,experts,attention}.so, OLD v41unit6_evict.so, DATA the files of streams_inputs.py and
six_inputs.py. One card plays each of the four: the other three have already written. Every byte must be equal, the mails too. --times: old and new by turns, only on a V100; --times-only leaves the bytes out, for a look at a variant."""
from __future__ import annotations

import ctypes as C
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[2] / "test"))
from card import Card, Kind, Room  # noqa: E402
from six import HALF, good, laps, pieces, pointers, same, span  # noqa: E402

HIDDEN, ROWS = 5120, 6
SLOT, COUNTS = HIDDEN // 2 * ROWS, 64  # words; the reference's mail begins with a count for each of its blocks
EMPTY = 0x7F7F7F7F
WORD = np.int32


class Mails:
    """The four cards' mails, all on this one. `fill` writes what the others have sent for the next launch of card `rank`."""

    def __init__(self, card: Card, parts: np.ndarray, counts: int = 0) -> None:
        self.card, self.parts, self.counts = card, parts.reshape(4, -1).view(np.uint32), counts
        self.rooms = [Room(card, np.zeros(counts + 8 * SLOT, np.uint32)) for _ in range(4)]
        self.ready = Room(card, np.zeros(counts + 8 * SLOT, np.uint32))

    def fill(self, rank: int, bank: int) -> None:
        for room in self.rooms:
            room.put(self.content(rank, bank, True) if room is self.rooms[rank] else self.content(rank, bank, False))

    def content(self, rank: int, bank: int, own: bool) -> np.ndarray:
        words = np.full(self.counts + 8 * SLOT, EMPTY, np.uint32)
        words[: self.counts] = bank
        if own:
            slots = words[self.counts :].reshape(2, 4, SLOT)[bank]
            for r in range(4):
                if r != rank:
                    slots[r] = self.parts[r]
        return words


class Reading:
    """An attention that reads, on made-up queries and keys, with or without the coefficients of its half."""

    ALONE = {"late": 0, "sums": None, "half": None, "pre": None, "mix": None}

    def __init__(self, card: Card, ours: Path) -> None:
        self.card, self.kind = card, Kind(card, ours, "attention")
        rng, groups, first = np.random.default_rng(60), 2000, 3994
        self.ring = rng.normal(0, 1, (256, 512)).astype(HALF)
        turn = rng.uniform(0, 6.28, (6, 32)).astype(np.float32)
        cache = rng.integers(0, 256, (groups, 356), np.uint8)
        cache[:, 256:288] = rng.integers(0x20, 0x48, (groups, 32), np.uint8)  # scales in E4M3
        self.rooms = {
            "query": rng.normal(0, 1, (6, 16, 512)).astype(HALF), "raw": rng.normal(0, 1, (6, 512)).astype(HALF), "norm": rng.uniform(0.5, 1.5, 512).astype(np.float32),
            "ring": self.ring, "positions": np.arange(first, first + 6, dtype=np.uint64), "valid": np.ones(6, np.uint8), "sink": rng.normal(0, 1, 16).astype(np.float32),
            "angles": np.concatenate((np.cos(turn), np.sin(turn)), 1), "output": np.zeros((6, 16, 512), HALF),
            "chosen": np.sort(np.stack([rng.permutation(1990)[:512] for _ in range(6)]), 1).astype(WORD), "cache": cache,
            "scores": np.full((6, 16, 640), 0xFFFFFFFF, np.uint32), "taken": np.zeros((6, 2, 4), np.uint32), "made": np.zeros((7, 512), HALF), "status": np.zeros(1, np.uint32),
        }
        self.rooms = {name: Room(card, content) for name, content in self.rooms.items()}
        self.numbers = {"groups": groups, "ratio": 2}
        self.right = {door: self.run(door, self.ALONE) for door in ("latent_near", "latent_mixed")}
        assert all(np.isfinite(out).all() and np.abs(out).max() > 0.1 for out, _ in self.right.values()) and (self.right["latent_near"][0] != self.right["latent_mixed"][0]).any()

    def launch(self, door: str, late: dict[str, object]) -> Callable[[], None]:
        near = ("query", "raw", "norm", "ring", "positions", "valid", "sink", "angles", "output", "status")
        return self.kind.door(door, **({n: self.rooms[n] for n in near} if door == "latent_near" else self.rooms | self.numbers), **late)

    def run(self, door: str, late: dict[str, object]) -> tuple[np.ndarray, np.ndarray]:
        self.rooms["ring"].put(self.ring)
        self.launch(door, late)()
        self.card.wait()
        assert not self.rooms["status"].get().any(), f"{door} reports a fault"
        return self.rooms["output"].get(), self.rooms["ring"].get()

    def check(self, what: str, late: dict[str, object]) -> None:
        for door, right in self.right.items():
            for name, got, want in zip(("its output", "its ring"), self.run(door, late), right):
                same(f"{what}, {door} with the coefficients, {name}", got, want)


def main() -> None:
    ours, stock, data = map(Path, sys.argv[1:4])
    card = Card(0)
    print(card.name)
    links, experts, reading = Kind(card, ours, "links"), Kind(card, ours, "experts"), Reading(card, ours)
    old = C.CDLL(str(stock / "v41unit6_evict.so"))
    old.settle6.argtypes = [C.c_int, C.c_void_p, C.c_void_p, C.c_uint64, C.c_void_p]
    wait = 10_000_000_000
    rng = np.random.default_rng(6)
    files = sorted(data.glob("half*.npz"), key=lambda f: int(f.stem[4:]))
    assert files, "no data, no test"
    for file in files:
        d = dict(np.load(file))
        router = dict(np.load(data / f"layer{int(file.stem[4:]) or 5}.npz"))
        half, norm, scale, base, fn = (Room(card, x) for x in (span(d), d["norm"], d["scale"], d["base"], d["fn"]))
        joined = np.concatenate([d["post"], d["comb"].reshape(6, 16)], 1)
        post, comb, collapse = (Room(card, d[n]) for n in ("post", "comb", "collapse"))
        # First what was served: this card has the whole sum, the others nothing. Then four parts that round differently in another order.
        served = np.stack([d["y"], *np.zeros((3, 6, HIDDEN), HALF)])
        mixed = np.stack([d["y"] * np.float32(k) + rng.normal(0, 0.01, d["y"].shape) for k in (0.6, -0.4, 0.3, 0.5)]).astype(HALF)
        # Two parts that cancel and two of a 65,000th of them: only here does the order of the four show in FP32.
        large, small, last = (rng.normal(0, k, d["y"].shape).astype(HALF) for k in (100, 100 / 65536, 100 / 65536))
        cancel = np.stack([large, small, -large, last])
        routes, weights = Room(card, (rng.normal(0, 1, (36, HIDDEN)) * np.abs(d["y"]).mean()).astype(HALF)), Room(card, router["weights"])
        gate, bias, x = Room(card, router["gate"]), Room(card, router["bias"]), Room(card, router["hidden"])

        def run(which: str, rank: int, bank: int, rows: int, after_experts: bool, parts: np.ndarray) -> dict[str, np.ndarray]:
            mails, own = Mails(card, parts, COUNTS if which == "old" else 0), Room(card, parts[rank])
            mails.fill(rank, bank)
            wide = Room(card, d["residual"])
            hidden, arrived = Room(card, np.full((6, HIDDEN), 77, HALF)), Room(card, np.zeros(3, np.uint32))
            sums = Room(card, np.zeros((6, 20, 26) if which == "old" else (6, 80, 32), np.float32))
            told = Room(card, np.full((60, 64), bank << 31, np.uint32))  # as the launch before left it: its sign says which bank comes
            p, status = Room(card, np.full((6, 4), 77, np.float32)), Room(card, np.zeros(256, np.uint8))
            rooms = [own, wide, hidden, sums, arrived, told, p, status, *mails.rooms, mails.ready]
            if which == "old":
                a, b = Room(card, np.full((6, 4), 77, np.float32)), Room(card, np.full((6, 4, 4), 77, np.float32))
                work, w, ids = Room(card, np.zeros((5, 6, 384), np.uint32)), Room(card, np.zeros((6, 6), np.float32)), Room(card, np.zeros((6, 6), WORD))
                rooms += [a, b, work, w, ids]
                at = [own, routes if after_experts else None, weights if after_experts else None, wide, post, comb, fn, collapse, norm, hidden, sums, arrived]
                good(old.settle6(rank, pointers(*mails.rooms), (C.c_void_p * 12)(*(r.at if r else None for r in at)), wait, card.queue))
                at = [x, gate, bias, None, None, work, w, ids, sums, scale, base, p, a, b]
                good(old.choose6((C.c_void_p * 14)(*(r.at if r else None for r in at)), 0, card.queue))
            else:
                m = Room(card, joined)
                rooms.append(m)
                p.put(d["collapse"])
                links.door("six_settle", rows=rows, rank=rank, status=status, **{f"mail{i}": r for i, r in enumerate(mails.rooms)}, part=own,
                           routes=routes if after_experts else 0, weights=weights if after_experts else 0, mix=m, pre=p, next=half, wide=wide, hidden=hidden, sums=sums,
                           told=told)()
                experts.door("six_balance", rows=rows, sums=sums, half=half, pre=p, mix=m)()
                for who in reading.right:
                    alone = Room(card, d["collapse"]), Room(card, joined)
                    given = {"sums": sums, "half": half, "pre": alone[0], "mix": alone[1]}
                    reading.launch(who, {"late": rows, **given})()
                    card.wait()
                    for name, one, two in zip(("pre", "mix"), alone, (p, m)):
                        same(f"{file.stem}, card {rank}, {rows} rows, {name} from {who}", one.get(), two.get())
                    if rank == 1:
                        reading.check(f"{file.stem}, {rows} rows", {"late": rows, **given})
                    rooms += alone
            card.wait()
            out = {n: r.get() for n, r in (("wide", wide), ("hidden", hidden), ("pre", p))}
            if which == "new":
                words, between = np.split(told.get(), [8], 1)  # eight words lie together, the next eight 256 bytes on
                assert (words >> 31 == bank ^ 1).all(), "the squares' signs are not those of this launch"
                assert (between == bank << 31).all(), "something was written between the squares"
                squares = pieces((words & 0x7FFFFFFF).reshape(6, 80, 1).view(np.float32))
                out["sums"] = np.concatenate((pieces(sums.get())[..., :25], squares), -1)
            else:
                out["sums"] = sums.get()
                assert (arrived.get() == 20).all(), "a pair of rows was not counted"
            out["mix"] = m.get() if which == "new" else np.concatenate([a.get(), b.get().reshape(6, 16)], 1)
            out["mails"] = np.stack([r.get()[mails.counts :] for r in mails.rooms])
            assert not status.get().any(), "it reports a fault"
            for r in rooms:
                r.free()
            return out

        right = run("old", 0, 0, 6, False, served)
        for name, want in (("wide", d["mixed"]), ("hidden", d["x"]), ("pre", d["pre"]), ("mix", np.concatenate([d["after_post"], d["after_comb"].reshape(6, 16)], 1))):
            same(f"{file.stem}, the reference now and when it served, {name}", right[name], want)
        cases = 0
        for rank in range(0 if "--times-only" in sys.argv else 4):
            for bank, after_experts, parts in ((0, False, served), (1, False, cancel), (0, True, mixed)):
                want = run("old", rank, bank, 6, after_experts, parts)
                assert all(np.isfinite(want[n]).all() for n in ("wide", "hidden", "mix"))
                for rows in range(6, 0, -1) if rank == 1 else (6,):
                    got = run("new", rank, bank, rows, after_experts, parts)
                    for name in ("wide", "hidden", "sums", "pre", "mix"):
                        same(f"{file.stem}, card {rank}, {rows} rows, {name}", got[name][:rows], want[name][:rows])
                    untouched = {"wide": d["residual"], "hidden": 77, "pre": d["collapse"], "mix": joined}
                    for name, was in untouched.items():
                        assert (got[name][rows:] == (was[rows:] if isinstance(was, np.ndarray) else was)).all(), f"{file.stem}, {rows} rows, {name}: a missing row was written"
                    if rows == 6:
                        same(f"{file.stem}, card {rank}, mails", got["mails"], want["mails"])
                    cases += 1
        print(f"PASS  {file.stem}: {cases} cases, every byte the reference's, and what it served")
        if {"--times", "--times-only"} & set(sys.argv):
            times(card, links, old, d, half, (norm, fn, post, comb, collapse, routes, weights), joined, mixed, file.stem)
            sums, pre, mix = Room(card, np.ones((6, 80, 32), np.float32)), Room(card, d["collapse"]), Room(card, joined)
            given = {"sums": sums, "half": half, "pre": pre, "mix": mix}
            before = experts.door("six_balance", rows=6, **given)
            for door in reading.right:
                read = reading.launch(door, reading.ALONE)
                laps(card, f"{file.stem} {door}, the coefficients before it and on the way", lambda: (before(), read()), reading.launch(door, {"late": 6, **given}))
                laps(card, f"{file.stem} {door}, without the coefficients and with them", read, reading.launch(door, {"late": 6, **given}))
            for r in (sums, pre, mix):
                r.free()
        for r in (half, norm, scale, base, fn, post, comb, collapse, routes, weights, gate, bias, x):
            r.free()
    print("ALL HELD")


def times(card: Card, links: Kind, old: C.CDLL, d: dict, half: Room, own: tuple[Room, ...], joined: np.ndarray, parts: np.ndarray, name: str) -> None:
    norm, fn, post, comb, collapse, routes, weights = own
    sides = {}
    for which, counts in (("old", COUNTS), ("new", 0)):
        mails = Mails(card, parts, counts)
        mails.fill(0, 0)
        both = mails.content(0, 0, True)
        both[counts:].reshape(2, 4, SLOT)[1] = both[counts:].reshape(2, 4, SLOT)[0]
        mails.ready.put(both)
        sides[which] = mails
    part, wide, m, p = Room(card, parts[0]), Room(card, d["residual"]), Room(card, joined), Room(card, d["collapse"])
    hidden, sums, arrived = Room(card, np.zeros((6, HIDDEN), HALF)), Room(card, np.zeros((6, 20, 26), np.float32)), Room(card, np.zeros(3, np.uint32))
    strips, told = Room(card, np.zeros((6, 80, 32), np.float32)), Room(card, np.zeros((60, 64), np.uint32))
    status = Room(card, np.zeros(256, np.uint8))

    def refill(which: str) -> Callable[[], None]:  # the words, not the reference's counts: a launch turns what says which bank is its own
        mails = sides[which]
        at = 4 * mails.counts
        return lambda: card("cuMemcpyDtoDAsync_v2", C.c_uint64(mails.rooms[0].at + at), C.c_uint64(mails.ready.at + at), C.c_size_t(32 * SLOT), card.queue)

    alone = min(card.microseconds(refill("old"), 40) for _ in range(5))
    for after in (False, True):
        at = (C.c_void_p * 12)(*(r.at if r else None for r in (part, routes if after else None, weights if after else None, wide, post, comb, fn, collapse, norm, hidden, sums, arrived)))
        boxes = pointers(*sides["old"].rooms)
        new = links.door("six_settle", rows=6, rank=0, status=status, **{f"mail{i}": r for i, r in enumerate(sides["new"].rooms)}, part=part, routes=routes if after else 0,
                         weights=weights if after else 0, mix=m, pre=p, next=half, wide=wide, hidden=hidden, sums=strips, told=told)

        def lap(which: str, settle: Callable[[], None]) -> Callable[[], None]:
            fill = refill(which)
            return lambda: (fill(), settle())

        laps(card, f"{name} settle after the {'experts' if after else 'attention'}, with {alone:.2f} us that fill the mail",
             lap("old", lambda: good(old.settle6(0, boxes, at, 10_000_000_000, card.queue))), lap("new", new))
    for r in (part, wide, m, p, hidden, sums, arrived, strips, told, status, *(r for mails in sides.values() for r in (*mails.rooms, mails.ready))):
        r.free()


if __name__ == "__main__":
    main()
