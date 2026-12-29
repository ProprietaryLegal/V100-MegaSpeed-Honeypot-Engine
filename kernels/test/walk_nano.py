# SPDX-License-Identifier: Apache-2.0
"""A walk through Nano's layers beside the single launches, on one card that plays all four.

  walk_nano.py PRESENT [--round OTHER] [--card 0] [--only list,exact,whole,look,experts,alone,sick] [--quick] [--pack PACK --recorded FOLDER]

PRESENT is a folder with all of our own libraries, --round one with another library of the kind round. The mails lie so that what the card sends to a neighbour comes back as the neighbour's own
word. Weights and rows are made up; with a pack for four cards and recorded rows the router and the experts are tried with those too.

list     what goes into a walk and what does not.
exact    the recurrent layers have the sums of the single launches: every byte must be the same.
whole    layers of both other kinds, one behind the other, from end to end: near to what the single launches leave.
look     the layers that look back: keys, cache and what a search finds must be the same. The attention has sums of its own: against FP64 it must be as near as the single launches are.
experts  the router and the experts have sums of their own: the same choice as in FP64, and as near to that as the single launches are.
alone    a chat has the same bits alone and beside others.
sick     a chat whose rows are no numbers changes nothing of the others, and what it chooses exists.

Ends with 0 if every case held, 1 if one did not."""
from __future__ import annotations

import argparse
import ctypes as C
import json
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np

from card import Card, Kind, Room

CARDS, RANK, WIDTH, MOST, HEADS = 4, 3, 3072, 224, 6  # MOST: rows of a mail, as many as the drafter's walk has lines
KEYS, SLOT, CHOICES, LATENT, EXPERTS = 2048, 640, 10, 768, 512  # keys that a head looks at, halves of a row in the cache
# As crates/doors/src/walk.rs numbers them, from one on.
DOORS = ("multiply_half_rows", "state_read_three", "state_gdp", "links_nano_wide", "experts_choose_ten", "experts_latent", "links_nano_latent", "experts_squared", "attention_index_keys",
         "attention_sparse_mqa", "draft_prior", "links_table", "norm_rms", "draft_pair", "draft_nano_keys", "draft_branch", "draft_nano_search", "head_guess", "links_tiles", "head_winner")
WALKED, MIDDLE, SCORES = 32, 25600, 4 * KEYS + 64  # rows of a walk, and what it has for a row: halves of `mid`, numbers of `scores`, these for all rows that it may have; crates/doors/src/walk.rs
THIRD = 6  # the number of the third count, kernels/round/nano_list.cuh
Call = tuple[str, C.Structure]


class Launch(C.Structure):
    _fields_ = [("kind", C.c_int32), ("door", C.c_void_p)]


class Taken(C.Structure):
    _fields_ = [(name, C.c_int32) for name in ("launches", "steps", "heads", "cards", "several", "rows")]


def halves(random: np.random.Generator, shape: int | tuple[int, ...], scale: float = 1.0) -> np.ndarray:
    return (random.standard_normal(shape, np.float32) * scale).astype(np.float16)


def join(library: C.CDLL, calls: list[Call], room: int | None = None) -> tuple[int, np.ndarray, int]:
    """How many of these launches a walk does, its steps, and the rows of the program that goes through them."""
    make = library.round_nano_list
    make.argtypes, make.restype = (C.c_void_p, C.c_int32, C.c_void_p, C.c_int32), Taken
    plan = (Launch * len(calls))(*(Launch(DOORS.index(name) + 1, C.addressof(given)) for name, given in calls))
    room = 4 * len(calls) if room is None else room
    steps = np.full((room + 1, 192), 0xA5, np.uint8)
    taken = make(plan, len(calls), steps.ctypes.data, room)
    assert taken.steps <= room and (steps[taken.steps:] == 0xA5).all(), "the list wrote behind its room"
    return taken.launches, steps[: taken.steps].copy(), taken.rows


class Side:
    """The card, and what it says to its neighbours: every one of them says the same to it."""

    def __init__(self, number: int, present: Path, other: Path | None) -> None:
        self.card = Card(number)
        self.kinds = {name: Kind(self.card, present, name) for name in ("multiply", "state", "links", "experts", "attention")}
        self.walk = Kind(self.card, other or present, "round")
        self.box = Room(self.card, np.zeros(256, np.uint8))
        self.mails = {width: Room(self.card, np.zeros(768 * MOST + 4 * CARDS * MOST * width, np.uint8)) for width in (WIDTH, LATENT)}

    def mail(self, width: int) -> dict[str, int]:
        at = self.mails[width].at
        return dict(columns=width, rank=RANK, cards=CARDS, most=MOST, state=self.box.at, **{f"mail{i}": at + (i - RANK) * MOST * width * 2 for i in range(CARDS)})

    def form(self, name: str, **fields: Room | int | None) -> Call:
        form = self.kinds[name.split("_", 1)[0]].forms[name]
        assert {field for field, _ in form._fields_} == set(fields), (name, {field for field, _ in form._fields_} ^ set(fields))
        given = form()
        for field, value in fields.items():
            setattr(given, field, value.at if isinstance(value, Room) else value)
        return name, given

    def alone(self, calls: list[Call]) -> Callable[[], None]:
        """The single launches, one behind the other."""

        def go() -> None:
            for name, given in calls:
                kind = self.kinds[name.split("_", 1)[0]]
                door = getattr(kind.lib, name)
                door.argtypes = [C.c_void_p, C.c_void_p]
                kind.said(door(C.byref(given), self.card.queue))

        return go


class Weights:
    """The matrices of one layer. Kinds of layers: n the recurrent mixer alone, d with a dense part, g with experts; a looks back and has experts."""

    codes: dict[str, np.ndarray] = {}  # of the experts, the same for all layers
    rooms: dict[str, Room] = {}

    def __init__(self, side: Side, seed: int, kind: str) -> None:
        random, unit = np.random.default_rng(seed), 1 / np.sqrt(WIDTH)
        host: dict[str, np.ndarray] = {}
        norm = lambda n: (0.5 + random.random(n, np.float32)).astype(np.float16)
        self.kind, self.wide = kind, 3072 if kind == "d" else 1024
        for part in ("_a", "_f", "_s"):
            host["read" + part], host["norm" + part], host["write" + part], host["keep" + part] = halves(random, 3), norm(WIDTH), halves(random, 3), halves(random, 3)
        if kind in "gdn":
            host |= dict(project=halves(random, (HEADS * 772, WIDTH), unit), taps=halves(random, (HEADS * 704, 4), 0.5), decay=halves(random, HEADS, 0.5) - np.float16(3), bias=halves(random, HEADS),
                         o_norm=norm(HEADS * 64), wo=halves(random, (WIDTH, 384), 1 / np.sqrt(384 * 4)))
        else:
            host |= dict(q=halves(random, (1024, WIDTH), 4 * unit), kv=halves(random, (512, WIDTH), 4 * unit), raw=halves(random, (132, WIDTH), unit), iq=halves(random, (512, WIDTH), unit),
                         wo=halves(random, (WIDTH, 1024), 1 / np.sqrt(1024 * 4)), qw=norm(WIDTH), qb=halves(random, WIDTH, 0.1), kw=norm(128), kb=halves(random, 128, 0.1))
        if kind in "gad":
            host |= dict(w1=halves(random, (self.wide, WIDTH), unit), w2=halves(random, (WIDTH, self.wide), 1 / np.sqrt(self.wide * 4)))
        if kind in "ga":
            host |= dict(gate=halves(random, (EXPERTS, WIDTH), unit), pick=random.standard_normal(EXPERTS, np.float32) * 0.1, down=halves(random, (LATENT, WIDTH), unit),
                         up=halves(random, (WIDTH, LATENT), 1 / np.sqrt(LATENT)), norm_l=norm(LATENT))
            if not Weights.codes:
                some = np.random.default_rng(77)
                for name, outputs, inputs in (("1", 1024, 768), ("2", 768, 1024)):
                    Weights.codes["w" + name] = some.integers(0, 256, (EXPERTS, outputs, inputs // 2), np.uint8)
                    Weights.codes["s" + name] = some.integers(119, 123, (EXPERTS, outputs, inputs // 32), np.uint8)
                Weights.rooms = {name: Room(side.card, value) for name, value in Weights.codes.items()}
        self.host, self.of = host, {name: Room(side.card, value) for name, value in host.items()}


def bank_of(chat: int) -> int:
    """The bank that a chat of a test begins in: another one for each of nine."""
    return (7 * chat + 3) % 9


class Layers:
    """The launches of a round as the engine makes them, and the rooms that they write."""

    WRITTEN = ("wide", "input", "shortcut", "ids", "gains", "latent", "routed", "tail", "state", "cache")

    def __init__(self, side: Side, weights: list[Weights], spots: np.ndarray, pages: int = 128, alike: bool = False, number: int = 0) -> None:
        # spots: of each row its chat and its number in that chat's text; the rows of a chat stand behind each other. `number`: of the first chat, where it is one of several.
        self.side, self.spots, n = side, spots, len(spots)
        self.rooms: list[Room] = []
        self.calls: list[Call] = []
        random, chats = np.random.default_rng(5), int(spots[:, 0].max()) + 1
        looks = [layer for layer in weights if layer.kind == "a"]
        self.pages = np.stack([random.permutation(pages) + chat * pages for chat in range(chats)]).astype(np.int32)
        self.start = dict(wide=halves(random, (n, 3, WIDTH)), tail=halves(random, (len(weights), chats, 10, 3, HEADS * 704)),
                          state=random.standard_normal((len(weights), chats, 10, HEADS, 128, 64), np.float32) * 0.1, cache=self.texts(random, len(looks), chats * pages, alike))
        # Each chat begins in another of its nine banks, and only there is anything.
        begins = [bank_of(number + chat) for chat in range(chats)]
        for name in ("tail", "state"):
            for chat, bank in enumerate(begins):
                began = self.start[name][:, chat, 0].copy()
                self.start[name][:, chat] = 0
                self.start[name][:, chat, bank] = began
        empty = lambda *shape, kind=np.float16: self.put(np.zeros(shape, kind))
        a = self.room = {name: self.put(value) for name, value in self.start.items()} | dict(
            input=empty(n, WIDTH), shortcut=empty(n, WIDTH), projected=empty(n, 6144), conv=empty(n, HEADS * 704), gated=empty(n, HEADS, 64, kind=np.float32), mixed=empty(n, 1024),
            latent=empty(n, LATENT), ids=empty(n, CHOICES, kind=np.int32), gains=empty(n, CHOICES, kind=np.float32), mid=empty(n, MIDDLE), totals=empty(n, LATENT), normed=empty(n, LATENT),
            routed=empty(n, WIDTH), kv=empty(n, 512), raw=empty(n, 132), iq=empty(n, 512), picked=empty(n, KEYS, kind=np.int32), scores=empty(max(n, WALKED), SCORES, kind=np.float32))
        first = {int(chat): i for i, (chat, _) in reversed(list(enumerate(spots)))}
        # The first chat keeps the state behind its last row as well, the next one not, and so on.
        spans = self.put(np.array([[row, int((spots[:, 0] == chat).sum()), chat, 16 * begins[chat] + (number + chat + 1) % 2] for chat, row in sorted(first.items())], np.int32))
        table, where = self.put(self.pages), self.put(spots.astype(np.int32))
        places = self.put(np.array([self.lies(chat, number) if chat >= 0 else -2 for chat, number in spots], np.int32))
        rows: dict[str, Room | int | None] = dict(rows=n)

        def dense(x: str, width: int, matrix: Room, columns: int, y: str) -> None:
            self.calls.append(side.form("multiply_half_rows", **rows, width=width, columns=columns, input=a[x], matrix=matrix, output=a[y]))

        def read(w: dict[str, Room], part: str, to: str) -> None:
            self.calls.append(side.form("state_read_three", **rows, wide=a["wide"], read=w["read" + part], norm=w["norm" + part], output=a[to]))

        def send(width: int, x: str, matrix: Room, w: dict[str, Room], part: str, routed: Room | None, following: tuple[Room | None, Room | None, Room | None]) -> None:
            self.calls.append(side.form("links_nano_wide", **side.mail(WIDTH), **rows, width=width, streams=3, input=a[x], matrix=matrix, wide=a["wide"], write=w["write" + part],
                                        retention=w["keep" + part], routed=routed, read=following[0], norm=following[1], output=following[2]))

        looked = 0
        for i, layer in enumerate(weights):
            w, kind = layer.of, layer.kind
            behind = weights[i + 1] if i + 1 < len(weights) else None
            nothing: tuple[Room | None, Room | None, Room | None] = (None, None, None)
            soon = nothing if not behind else (behind.of["read_s"], behind.of["norm_s"], a["shortcut"]) if behind.kind in "ga" else (behind.of["read_a"], behind.of["norm_a"], a["input"])
            if i == 0 and kind in "ga":
                read(w, "_s", "shortcut")
            if i == 0 or kind in "ga":
                read(w, "_a", "input")
            if kind == "a":
                cache = a["cache"].at + looked * self.start["cache"][0].nbytes
                looked += 1
                dense("input", WIDTH, w["kv"], 512, "kv")
                dense("input", WIDTH, w["raw"], 132, "raw")
                self.calls.append(side.form("attention_index_keys", **rows, slots=chats * pages * 16, places=places, input=a["input"], kv=a["kv"], raw=a["raw"], qw=w["qw"], qb=w["qb"], kw=w["kw"],
                                            kb=w["kb"], normalized=a["conv"], cache=cache))
                dense("input", WIDTH, w["q"], 1024, "projected")
                dense("conv", WIDTH, w["iq"], 512, "iq")
                self.calls.append(side.form("attention_sparse_mqa", **rows, heads=4, pages=pages, slots=chats * pages * 16, chats=chats, where_at=where, table=table, q=a["projected"], iq=a["iq"],
                                            raw=a["raw"], cache=cache, picked=a["picked"], scores=a["scores"], output=a["mixed"]))
            else:
                dense("input", WIDTH, w["project"], HEADS * 772, "projected")
                self.calls.append(side.form("state_gdp", **rows, heads=HEADS, slots=chats, groups=len(first), banked=spans, projected=a["projected"], taps=w["taps"], decay=w["decay"], bias=w["bias"],
                                            norm=w["o_norm"], tail=a["tail"].at + i * self.start["tail"][0].nbytes, state=a["state"].at + i * self.start["state"][0].nbytes, output=a["mixed"],
                                            conv=a["conv"], gated=a["gated"]))
            fed = kind in "gad"
            send(1024 if kind == "a" else 384, "mixed", w["wo"], w, "_a", None, (w["read_f"], w["norm_f"], a["input"]) if fed else soon)
            if kind in "ga":
                self.calls += self.experts(side, a, n, w, Weights.rooms)
            if fed:
                dense("input", WIDTH, w["w1"], layer.wide, "projected")
                self.calls.append(side.form("experts_squared", **rows, width=layer.wide, hidden=a["projected"]))
                send(layer.wide, "projected", w["w2"], w, "_f", a["routed"] if kind in "ga" else None, soon)

    @staticmethod
    def experts(side: Side, a: dict[str, Room], n: int, w: dict[str, Room], codes: dict[str, Room]) -> list[Call]:
        return [side.form("experts_choose_ten", rows=n, shortcut=a["shortcut"], gate=w["gate"], bias=w["pick"], ids=a["ids"], gains=a["gains"]),
                side.form("multiply_half_rows", rows=n, width=WIDTH, columns=LATENT, input=a["shortcut"], matrix=w["down"], output=a["latent"]),
                side.form("experts_latent", rows=n, width=1024, x=a["latent"], ids=a["ids"], gains=a["gains"], **codes, mid=a["mid"], output=a["totals"]),
                side.form("links_nano_latent", **side.mail(LATENT), rows=n, input=a["totals"], norm=w["norm_l"], matrix=w["up"], mid=a["normed"], output=a["routed"])]

    @staticmethod
    def texts(random: np.random.Generator, layers: int, pages: int, alike: bool) -> np.ndarray:
        """Rows of the cache: the same 512 pages again and again, each time by another number a page. Or all pages alike, so that most scores of a search have their like."""
        out = np.empty((layers, pages, 16, SLOT), np.float16)
        some = halves(random, (layers, 1 if alike else 512, 16, SLOT), 0.5)
        for at in range(0, pages, 512):
            part = min(512, pages - at)
            by = (1 + 0.3 * random.random((layers, part, 1, 1), np.float32)).astype(np.float16) if at and not alike else np.float16(1)
            out[:, at : at + part] = some[:, :part] * by
        return out.reshape(layers, pages * 16, SLOT)

    def put(self, content: np.ndarray) -> Room:
        self.rooms.append(Room(self.side.card, content))
        return self.rooms[-1]

    def lies(self, chat: int, number: int) -> int:
        """Where in the cache a row of a text is."""
        return int(self.pages[chat][number // 16]) * 16 + number % 16

    def join(self) -> Callable[[], None]:
        taken, steps, most = join(self.side.walk.lib, self.calls)
        assert taken == len(self.calls), f"the walk takes {taken} launches of {len(self.calls)}: {self.side.walk.why()}"
        self.counts = self.put(np.zeros(256, np.uint32))
        return self.side.walk.door("nano", list=self.put(steps), counts=self.counts, steps=len(steps), rows=most)

    def run(self, go: Callable[[], None], times: int, rooms: tuple[str, ...], given: dict[str, np.ndarray] | None = None) -> dict[str, np.ndarray]:
        """What so many rounds leave, from the same start."""
        for name, value in (self.start | (given or {})).items():
            self.room[name].put(value)
        for _ in range(times):
            go()
        self.side.card.wait()
        assert not self.side.box.get()[:4].any(), "a fault in the box"
        return {name: self.room[name].get() for name in rooms}

    def free(self) -> None:
        for room in self.rooms:
            room.free()


def rows_of(form: str, texts: tuple[int, ...] = (1000,)) -> np.ndarray:
    """"4" is one chat with four rows, "2x3" two with three each, "17+1+3" three with so many. `texts`: the numbers before each chat's first row, in turn."""
    chats, rows = (int(x) for x in form.split("x")) if "x" in form else (1, form)
    each = [int(rows)] * chats if "x" in form else [int(n) for n in form.split("+")]
    return np.array([[chat, texts[chat % len(texts)] + i] for chat, n in enumerate(each) for i in range(n)], np.int32)


def differ(new: np.ndarray, known: np.ndarray) -> int:
    return int((new.reshape(-1).view(np.uint8) != known.reshape(-1).view(np.uint8)).sum())


def distance(x: np.ndarray, exact: np.ndarray) -> tuple[float, float]:
    """How far from the exact numbers in the mean and at most, a row's root mean square being one. No rows at all are as far as can be."""
    if not x.size:
        return float("inf"), float("inf")
    off = np.abs(x.astype(np.float64) - exact) / np.maximum(np.sqrt((exact**2).mean(-1, keepdims=True)), 1e-30)
    return float(off.mean()), float(off.max())


def as_near(new: tuple[float, float], old: tuple[float, float], mean: float = 1.02, most: float = 1.25) -> bool:
    """The largest of some thousand errors is itself a matter of chance: 2 in 100 for the mean, 25 for that."""
    return new[0] <= old[0] * mean and new[1] <= old[1] * most


class Said:
    def __init__(self) -> None:
        self.bad = 0

    def __call__(self, good: bool, case: str, more: str = "") -> None:
        self.bad += not good
        print(f"{'good' if good else 'FAIL'} {case}{': ' + more if more else ''}", flush=True)


def try_list(said: Said, side: Side, weights: dict[str, Weights]) -> None:
    for form in ("1", "4", "2x4", "9", "4x4", "16x1", "24x1", "8x4"):
        layers = Layers(side, [weights[kind] for kind in "gandg"], rows_of(form))
        calls, library = layers.calls, side.walk.lib
        taken, steps, most = join(library, calls)
        numbers = steps[:, :32].copy().view(np.int32)
        begins, good = -int(numbers[0][7]), taken == len(calls) and most == (8 if len(layers.spots) <= 8 else 32)
        # Each chain: no step waits for more shares than those before it have, and all blocks are there. Steps of the main chain that go beside others tell a third count: a later one waits for all of it.
        done, awaited = {0: 0, 1: 0, THIRD: 0}, 0
        for chain, those in ((0, numbers[: begins - 1]), (1, numbers[begins:])):
            for _, first, blocks, rows, *wants, tells, third in those:
                good &= 0 <= first and 1 <= blocks <= 80 - first and 0 <= rows <= most and wants[chain] <= done[chain]
                good &= (tells == chain or (chain == 0 and tells == THIRD)) and third <= (0 if chain else done[THIRD])
                done[int(tells)] += int(blocks)
                awaited = max(awaited, 0 if chain else int(third))
        good &= awaited == done[THIRD]
        said(good, f"list {form}: all {len(calls)} launches of five layers", f"{len(steps)} steps")
        for room in range(12):
            taken, steps, _ = join(library, calls, room)
            good = taken == 0 or 0 < len(steps) <= room
        said(good, f"list {form}: a short room takes only what fits")
        for name, field, value in (("multiply_half_rows", "rows", most + 1), ("multiply_half_rows", "width", 2048), ("state_gdp", "heads", 7), ("links_nano_wide", "width", 512),
                                   ("experts_latent", "width", 2048), ("attention_sparse_mqa", "pages", 37761), ("attention_sparse_mqa", "heads", 8)):
            at = next(i for i, (door, _) in enumerate(calls) if door == name)
            kept = getattr(calls[at][1], field)
            setattr(calls[at][1], field, value)
            taken, _, _ = join(library, calls)
            setattr(calls[at][1], field, kept)
            said(taken <= at, f"list {form}: nothing from {name} on with {field} {value}", f"takes {taken}")
        layers.free()


def try_exact(said: Said, side: Side, weights: dict[str, Weights], quick: bool) -> None:
    for form in ("4", "2x3", "17+1+3") if quick else ("1", "2", "3", "4", "5", "8", "2x4", "3x2", "8x1", "9", "20", "4x4", "16x1", "24x1", "17+1+3", "1+30", "6x5", "8x4"):
        layers = Layers(side, [weights["n"], weights["d"]], rows_of(form))
        alone, walk = side.alone(layers.calls), layers.join()
        rooms = ("wide", "input", "tail", "state")
        known, new = layers.run(alone, 2, rooms), layers.run(walk, 2, rooms)
        off = {name: differ(new[name], known[name]) for name in rooms}
        said(not any(off.values()) and np.isfinite(known["wide"]).all() and not layers.counts.get().any(), f"exact {form}", ", ".join(f"{k}: {v} bytes differ" for k, v in off.items() if v))
        layers.free()


def try_whole(said: Said, side: Side, weights: dict[str, Weights], quick: bool) -> None:
    for form in ("4", "2x4", "4x4") if quick else ("1", "4", "8", "2x4", "8x1", "4x4", "20", "24x1", "8x4"):
        for kinds in ("gg", "ga", "ag"):
            layers = Layers(side, [weights[kind] for kind in kinds], rows_of(form))
            alone, walk = side.alone(layers.calls), layers.join()
            rooms = ("wide", "input", "shortcut", "latent", "routed", "ids", "gains")
            known, new = layers.run(alone, 1, rooms), layers.run(walk, 1, rooms)
            # A row whose tenth and eleventh expert are alike may choose another one: then it is another row from there on.
            alike = (np.sort(new["ids"], 1) == np.sort(known["ids"], 1)).all(1)
            far = {name: distance(new[name][alike].reshape(-1, new[name].shape[-1]), known[name][alike].reshape(-1, known[name].shape[-1]).astype(np.float64)) for name in rooms if name != "ids"}
            # What an expert gives is rounded to halves on its way: 2^-11 at most.
            said(all(mean < 1e-3 for mean, _ in far.values()) and (~alike).sum() <= len(alike) // 16 and not layers.counts.get().any(), f"whole {form}, layers {kinds}",
                 ", ".join(f"{name} {mean:.1e} at most {most:.1e}" for name, (mean, most) in far.items()) + f"; {(~alike).sum()} rows chose otherwise")
            layers.free()


def well_picked(layers: Layers, chat: int, count: int, places: np.ndarray, known: dict[str, np.ndarray], row: int) -> tuple[np.ndarray, str]:
    """The numbers in the text of what a walk has picked, and what is wrong with them. The exact scores say it: nothing that was left out may be better than anything that was picked, but for the
    rounding of FP32 sums, for the walk adds up in another order than the single launches."""
    pages = layers.pages[chat]
    number_of = np.full((int(pages.max()) + 1) * 16, -1, np.int64)
    number_of[(pages[:, None] * 16 + np.arange(16)).reshape(-1)] = np.arange(len(pages) * 16)
    if places.min() < 0 or places.max() >= len(number_of):
        return places, "places that the text does not have"
    numbers = number_of[places]
    if (np.diff(numbers) <= 0).any() or numbers[0] < 0 or numbers[-1] >= count:
        return numbers, "not in the order of the text"
    query, weight = known["iq"][row].reshape(4, 128).astype(np.float64), known["raw"][row, 128:].astype(np.float64)
    score, most, every = np.empty(count), 0.0, known["cache"].reshape(-1, SLOT)
    for at in range(0, count, 65536):
        text = np.arange(at, min(at + 65536, count))
        key = every[pages[text // 16] * 16 + text % 16, 512:].astype(np.float64)
        score[text] = weight @ np.maximum(query @ key.T, 0)
        most = max(most, float((np.abs(weight) @ (np.abs(query) @ np.abs(key).T)).max()))
    picked = np.zeros(count, bool)
    picked[numbers] = True
    over = score[~picked].max() - score[picked].min()
    return numbers, f"a score that was left out is better by {over:.1e}" if over > most * 2.0**-22 else ""


def try_look(said: Said, side: Side, weights: dict[str, Weights], quick: bool) -> None:
    mixed = (2047, 2048, 2049, 5000, 100, 8191, 4096, 2100)
    cases = [("4", (1000,), 128, False), ("2x4", (3000, 1000), 512, False), ("8x1", mixed, 512, False), ("4", (3000,), 512, True), ("3", (60001,), 4096, False), ("4x4", (3000, 1000), 512, False)]
    if not quick:
        cases += [("1", (0,), 128, False), ("4", (60,), 128, False), ("8", (1000,), 128, False), ("4", (2040,), 128, False), ("1", (3000,), 512, False), ("8", (3000,), 512, False),
                  ("4", (2045,), 512, False), ("4x2", (2047, 8000, 2046, 3000), 512, False), ("2x4", (7000, 2500), 512, True), ("8x1", mixed, 512, True), ("2", (250000,), 16384, False),
                  ("20", (2040,), 512, False), ("16x1", mixed, 512, False), ("24x1", (1000, 5000, 7), 512, False), ("8x4", (3000, 1000, 2046), 512, False), ("8x4", (100,), 128, False), ("4x4", (7000,), 512, True)]
    for form, texts, pages, alike in cases:
        spots = rows_of(form, texts)
        layers = Layers(side, [weights["a"]], spots, pages, alike)
        case = f"look {form} behind {','.join(map(str, texts))} of {pages * 16}{', pages alike' if alike else ''}"
        six = next(i for i, (name, _) in enumerate(layers.calls) if name == "attention_index_keys") - 2
        layers.calls = layers.calls[six : six + 6]
        rows = halves(np.random.default_rng(3), (len(spots), WIDTH))
        rooms = ("cache", "kv", "raw", "conv", "iq", "projected", "mixed", "picked")
        given = dict(input=rows, mixed=np.full((len(spots), 1024), 7, np.float16))
        known, new = (layers.run(go, 1, rooms, given) for go in (side.alone(layers.calls), layers.join()))
        long = spots[:, 1] >= KEYS
        short_raw = lambda found: np.concatenate([found["raw"][:, :128].reshape(-1), found["raw"][long, 128:].reshape(-1)])
        off = dict(cache=differ(new["cache"], known["cache"]), kv=differ(new["kv"], known["kv"]), raw=differ(short_raw(new), short_raw(known)), normed=differ(*(found["conv"].reshape(-1)[: len(spots) * WIDTH].reshape(-1, WIDTH)[long] for found in (new, known))),
                   q=differ(new["projected"].reshape(-1)[: len(spots) * 1024], known["projected"].reshape(-1)[: len(spots) * 1024]), iq=differ(new["iq"][long], known["iq"][long]))
        # The single launches say which numbers of the text they found, the walk where in the cache those lie.
        error: dict[str, list[tuple[float, float]]] = dict(walk=[], alone=[])
        wrong, others = [], 0
        for r, (chat, number) in enumerate(spots):
            found = dict(alone=known["picked"][r], walk=known["picked"][r]) if long[r] else dict.fromkeys(("alone", "walk"), np.arange(number + 1))
            if long[r]:
                found["walk"], why = well_picked(layers, int(chat), int(number) + 1, new["picked"][r], known, r)
                wrong += [f"row {r}: {why}"] if why else []
                others += int((found["walk"] != found["alone"]).any())
                if why:
                    continue
            for way, rooms_ in (("walk", new), ("alone", known)):
                at = found[way]
                kept = known["cache"].reshape(-1, SLOT)[layers.pages[chat][at // 16] * 16 + at % 16].astype(np.float64)
                q = known["projected"].reshape(-1)[r * 1024 : (r + 1) * 1024].reshape(4, 256).astype(np.float64)
                score = q @ kept[:, :256].T / 16
                weight = np.exp(score - score.max(1, keepdims=True))
                exact = weight @ kept[:, 256:512] / weight.sum(1, keepdims=True)
                error[way].append(distance(rooms_["mixed"].reshape(-1, 4, 256)[r], exact))
        # Where pages are alike most scores have their like, and the first in the text are taken: there nothing but the same will do.
        wrong += [f"{others} rows picked otherwise"] if alike and others else []
        far = {way: (float(np.mean([mean for mean, _ in e])), max(most for _, most in e)) for way, e in error.items() if e}  # none if every row is wrong
        said(not any(off.values()) and not wrong and as_near(far["walk"], far["alone"]) and not layers.counts.get().any(), case,
             ", ".join([f"{k}: {v} differ" for k, v in off.items() if v] + wrong + [f"{way} {mean:.2e} from FP64, at most {most:.2e}" for way, (mean, most) in far.items()])
             + (f"; {others} of {long.sum()} rows picked otherwise" if long.any() else ""))
        layers.free()


MAGNITUDE = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6])
VALUES = np.concatenate([MAGNITUDE, -MAGNITUDE])


def matrix_of(codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """An NVFP4 matrix, two codes a byte, an exponent for 32 inputs."""
    values = np.empty((len(codes), codes.shape[1] * 2))
    values[:, ::2], values[:, 1::2] = VALUES[codes & 15], VALUES[codes >> 4]
    return values * np.repeat(np.exp2(scales.astype(np.float64) - 127), 32, axis=1)


class InFull:
    """The router and the experts in FP64."""

    def __init__(self, shortcut: np.ndarray, latent: np.ndarray, w: dict[str, np.ndarray], codes: dict[str, np.ndarray]) -> None:
        self.w, self.codes, self.latent = w, codes, latent.astype(np.float64)
        self.score = 1 / (1 + np.exp(-(shortcut.astype(np.float64) @ w["gate"].reshape(EXPERTS, WIDTH).astype(np.float64).T)))
        self.ranked = self.score + w["pick"].astype(np.float64)
        self.best = np.argsort(-self.ranked, axis=1, kind="stable")[:, :CHOICES]
        self.made: dict[tuple[int, int], np.ndarray] = {}

    def gains(self, ids: np.ndarray) -> np.ndarray:
        mine = np.take_along_axis(self.score, ids, 1)
        return 3.16 * mine / mine.sum(1, keepdims=True)

    def sums(self, ids: np.ndarray) -> np.ndarray:
        """What each chosen expert gives each row that chose it."""
        missing = {(int(r), int(e)) for r, row in enumerate(ids) for e in row} - self.made.keys()
        for e in sorted({e for _, e in missing}):
            rows = [r for r, other in missing if other == e]
            first, second = (matrix_of(self.codes["w" + k][e], self.codes["s" + k][e]) for k in "12")
            hidden = np.maximum(0, 16 * np.tanh(self.latent[rows] @ first.T / 16)) ** 2
            self.made |= {(r, e): out for r, out in zip(rows, hidden @ second.T)}
        return np.array([[self.made[r, int(e)] for e in row] for r, row in enumerate(ids)])

    def routed(self, ids: np.ndarray) -> np.ndarray:
        total = CARDS * (self.sums(ids) * self.gains(ids)[:, :, None]).sum(1)
        normed = total * self.w["norm_l"].astype(np.float64) / np.sqrt((total**2).mean(1, keepdims=True) + 1e-5)
        return normed @ self.w["up"].reshape(WIDTH, LATENT).astype(np.float64).T


def judge(said: Said, case: str, new: dict[str, np.ndarray], known: dict[str, np.ndarray], full: InFull) -> None:
    ids = {"walk": new["ids"], "alone": known["ids"]}
    gains = {way: np.abs(found["gains"].astype(np.float64) / full.gains(ids[way]) - 1) for way, found in (("walk", new), ("alone", known))}
    gain = {way: (float(e.mean()), float(e.max())) for way, e in gains.items()}
    routed = {way: distance(found["routed"], full.routed(ids[way])) for way, found in (("walk", new), ("alone", known))}
    # Another choice than FP64's only where the scores lie nearer to each other than FP32 can tell.
    others = [(int(r), float(np.setdiff1d(full.ranked[r, full.best[r]], full.ranked[r, ids["walk"][r]]).min() - full.ranked[r, ids["walk"][r]].min()))
              for r in range(len(new["ids"])) if set(new["ids"][r]) != set(full.best[r])]
    good = differ(new["latent"], known["latent"]) == 0 and as_near(gain["walk"], gain["alone"]) and as_near(routed["walk"], routed["alone"]) and all(gap < 5e-7 for _, gap in others)
    good &= sum((a != b).any() for a, b in zip(new["ids"], full.best)) <= max(1, len(new["ids"]) // 500)
    said(good, case, "; ".join(f"{name}: " + ", ".join(f"{way} {mean:.2e} from FP64, at most {most:.2e}" for way, (mean, most) in far.items()) for name, far in (("gains", gain), ("routed", routed)))
         + (f"; chosen otherwise {others}" if others else ""))


def try_experts(said: Said, side: Side, weights: dict[str, Weights], quick: bool) -> None:
    layer = weights["g"]
    for form in ("4", "8", "4x4") if quick else ("1", "3", "4", "8", "2x4", "8x1", "9", "4x4", "24x1", "8x4"):
        spots = rows_of(form)
        layers = Layers(side, [layer], spots)
        layers.calls = Layers.experts(side, layers.room, len(spots), layer.of, Weights.rooms)
        alone, walk = side.alone(layers.calls), layers.join()
        found: dict[str, list[dict[str, np.ndarray]]] = dict(alone=[], walk=[])
        many = []
        # 256 rows at least: the mean error of fewer gains is a matter of chance by more than as_near() allows.
        for seed in range(-(-256 // len(spots))):
            random = np.random.default_rng(seed)
            rows = halves(random, (len(spots), WIDTH))
            # Every second time rows that are much alike: many of them want the same expert.
            many.append(np.float16(0.3) * rows + halves(random, (1, WIDTH)) if seed % 2 else rows)
        for rows in many:
            for way, go in (("alone", alone), ("walk", walk)):
                found[way].append(layers.run(go, 1, ("ids", "gains", "latent", "routed"), dict(shortcut=rows)))
        known, new = ({name: np.concatenate([f[name] for f in found[way]]) for name in found[way][0]} for way in ("alone", "walk"))
        most = max(np.bincount(ids.reshape(-1)).max() for ids in np.split(new["ids"], len(many)))
        assert len(spots) <= 8 or most > 8, "no expert has more rows than its first matrix takes at a time"
        judge(said, f"experts {form}, one for {most} rows", new, known, InFull(np.concatenate(many), new["latent"], layer.host, Weights.codes))
        layers.free()


def try_alone(said: Said, side: Side, weights: dict[str, Weights], quick: bool) -> None:
    for form, texts, pages in (("2x4", (3000, 1000), 512), ("4x4", (3000, 1000), 512)) if quick else (("8x1", (1000, 1990, 3), 128), ("4x2", (1000,), 128), ("2x4", (3000, 1000), 512), ("2x4", (2500, 2500), 512),
                              ("4x4", (3000, 1000), 512), ("8x4", (1000, 1990, 3), 128), ("24x1", (1000, 2500), 512), ("7+4+1+8", (2045, 900), 512)):
        spots, kinds = rows_of(form, texts), "gand"
        rooms = Layers.WRITTEN
        many = Layers(side, [weights[kind] for kind in kinds], spots, pages)
        together = many.run(many.join(), 2, rooms)
        for chat in range(int(spots[:, 0].max()) + 1):
            mine = spots[:, 0] == chat
            one = Layers(side, [weights[kind] for kind in kinds], np.array([[0, number] for _, number in spots[mine]], np.int32), pages, number=chat)
            # The same text: its pages lie elsewhere, so they are taken there from where they lie in the round of several.
            deep = pages * 16
            there = (many.pages[chat][:, None] * 16 + np.arange(16)).reshape(-1)
            here = (one.pages[0][:, None] * 16 + np.arange(16)).reshape(-1)
            cache = np.empty_like(one.start["cache"])
            cache[:, here] = many.start["cache"][:, there]
            one.start = dict(wide=many.start["wide"][mine], tail=many.start["tail"][:, chat : chat + 1], state=many.start["state"][:, chat : chat + 1], cache=cache)
            got = one.run(one.join(), 2, rooms)
            assert cache.shape[1] == deep
            off = {name: differ(got[name], together[name][:, chat : chat + 1] if name in ("tail", "state") else together[name][mine]) for name in rooms if name != "cache"}
            off["cache"] = differ(got["cache"][:, here], together["cache"][:, there])
            said(not any(off.values()), f"alone {form}, chat {chat}", ", ".join(f"{k}: {v} bytes differ" for k, v in off.items() if v))
            one.free()
        many.free()


def try_sick(said: Said, side: Side, weights: dict[str, Weights], quick: bool) -> None:
    for form, texts, pages, sick in (("2x4", (3000, 1000), 512, 0),) if quick else (("2x4", (3000, 1000), 512, 0), ("2x4", (1000, 3000), 512, 1), ("8x1", (1000, 1990, 3), 128, 3), ("4x4", (1000, 3000), 512, 1),
                                    ("24x1", (1000, 1990, 3), 128, 11)):
        spots, rooms = rows_of(form, texts), Layers.WRITTEN
        layers = Layers(side, [weights[kind] for kind in "gand"], spots, pages)
        ill, walk = spots[:, 0] == sick, layers.join()
        for value in (np.nan, np.inf):
            healthy = layers.run(walk, 1, rooms)
            wide = layers.start["wide"].copy()
            wide[ill, :, 5] = value
            got = layers.run(walk, 1, rooms, dict(wide=wide))
            off = {name: differ(np.delete(got[name], sick, 1), np.delete(healthy[name], sick, 1)) if name in ("tail", "state") else differ(got[name][~ill], healthy[name][~ill]) for name in rooms if name != "cache"}
            theirs = [layers.lies(chat, number) for (chat, number), bad in zip(spots, ill) if not bad]
            off["cache"] = differ(got["cache"][:, theirs], healthy["cache"][:, theirs])
            ids = got["ids"][ill]
            there = bool(((0 <= ids) & (ids < EXPERTS)).all()) and all(len(set(row)) == CHOICES for row in ids.tolist())
            said(not any(off.values()) and there and not np.isfinite(got["wide"][ill]).all(), f"sick {form}, chat {sick} with {value}",
                 ", ".join([f"{k}: {v} bytes of others differ" for k, v in off.items() if v] + ([] if there else ["numbers that no expert has"])))
        layers.free()


class Pack:
    """A card's share of the weights, crates/pack."""

    def __init__(self, file: Path) -> None:
        self.file = file
        with file.open("rb") as f:
            lead = f.read(24)
            assert lead[:8] == b"HONEYPK\0"
            size = int.from_bytes(lead[12:16], "little")
            self.head = json.loads(f.read(size))
        base = (24 + size + 2097151) // 2097152 * 2097152
        self.at = {one["name"]: (base + one["offset"], one["bytes"]) for one in self.head["tensors"]}

    def get(self, name: str, kind: type[np.generic], many: int = 1) -> np.ndarray:
        at, size = self.at[name]
        if many > 1:
            assert self.at[name.replace(".0.", f".{many - 1}.")][0] == at + (many - 1) * size, f"{name}: not all beside each other"
        return np.fromfile(self.file, kind, size * many // np.dtype(kind).itemsize, offset=at)


def try_recorded(said: Said, side: Side, folder: Path, recorded: Path) -> None:
    """The router and the experts with the pack's weights, on rows of a real text; and whether a round and a pass choose the same experts for them."""
    pack = Pack(folder / "rank0.hpk")
    pattern, first, i = pack.head["sizes"]["hybrid_layer_pattern"], [], 0
    while i < len(pattern):
        first.append(i)
        i += 2 if pattern[i + 1 : i + 2] in ("E", "-") else 1
    n = 4
    for block in (3, 8, 15, 22, 29, 36):
        shortcut = np.fromfile(recorded / f"{block:02d}-moe_in.bin", np.float16).reshape(-1, WIDTH)[:512]
        name = f"layers.{first[block]}."
        host = dict(gate=pack.get(name + "gate.weight", np.float16), pick=pack.get(name + "router_biases", np.float32), down=pack.get(name + "routed_expert_down_proj.weight", np.float16),
                    up=pack.get(name + "routed_expert_up_proj.weight", np.float16), norm_l=pack.get(name + "routed_expert_norm.weight", np.float16))
        codes = {short: pack.get(f"{name}experts.0.{long}", np.uint8, EXPERTS).reshape(EXPERTS, 1024 if "1" in short else 768, -1)
                 for short, long in (("w1", "w1.weight"), ("s1", "w1.weight_scale"), ("w2", "w2.weight"), ("s2", "w2.weight_scale"))}
        rooms = [Room(side.card, value) for value in (*host.values(), *codes.values())]
        on = dict(zip((*host, *codes), rooms))
        a = {key: Room(side.card, np.zeros(shape, kind)) for key, shape, kind in (("shortcut", (n, WIDTH), np.float16), ("ids", (n, CHOICES), np.int32), ("gains", (n, CHOICES), np.float32),
             ("latent", (n, LATENT), np.float16), ("mid", (n, MIDDLE), np.float16), ("totals", (n, LATENT), np.float16), ("normed", (n, LATENT), np.float16), ("routed", (n, WIDTH), np.float16))}
        calls = Layers.experts(side, a, n, on, {key: on[key] for key in codes})
        taken, steps, most = join(side.walk.lib, calls)
        assert taken == len(calls)
        plan, counts = Room(side.card, steps), Room(side.card, np.zeros(256, np.uint32))
        found: dict[str, list[dict[str, np.ndarray]]] = dict(alone=[], walk=[])
        for row in range(0, len(shortcut), n):
            a["shortcut"].put(shortcut[row : row + n])
            for way, go in (("alone", side.alone(calls)), ("walk", side.walk.door("nano", list=plan, counts=counts, steps=len(steps), rows=most))):
                go()
                side.card.wait()
                found[way].append({key: a[key].get() for key in ("ids", "gains", "latent", "routed")})
        known, new = ({key: np.concatenate([f[key] for f in found[way]]) for key in found[way][0]} for way in ("alone", "walk"))
        judge(said, f"recorded rows, block {block}", new, known, InFull(shortcut, new["latent"], host, codes))
        whole = [Room(side.card, value) for value in (shortcut, np.zeros((len(shortcut), CHOICES), np.int32), np.zeros((len(shortcut), CHOICES), np.float32), np.zeros((len(shortcut), EXPERTS), np.float32))]
        side.kinds["experts"].door("nano_read_router", rows=len(shortcut), shortcut=whole[0], gate=on["gate"], bias=on["pick"], ids=whole[1], gains=whole[2], logits=whole[3])()
        side.card.wait()
        other = [r for r, (x, y) in enumerate(zip(new["ids"], whole[1].get())) if set(x) != set(y)]
        said(not other, f"recorded rows, block {block}: a round and a pass choose the same experts", f"not in rows {other}" if other else f"{len(shortcut)} rows")
        for room in (*rooms, *a.values(), plan, counts, *whole):
            room.free()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("present", type=Path)
    parser.add_argument("--round", type=Path)
    parser.add_argument("--card", type=int, default=0)
    parser.add_argument("--only", default="list,exact,whole,look,experts,alone,sick")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--pack", type=Path)
    parser.add_argument("--recorded", type=Path)
    given = parser.parse_args()
    side, said = Side(given.card, given.present, given.round), Said()
    print(side.card.name, flush=True)
    weights = {kind: Weights(side, 100 + i, kind) for i, kind in enumerate("gand")}
    for part in given.only.split(","):
        if part == "list":
            try_list(said, side, weights)
        else:
            dict(exact=try_exact, whole=try_whole, look=try_look, experts=try_experts, alone=try_alone, sick=try_sick)[part](said, side, weights, given.quick)
    if given.pack:
        try_recorded(said, side, given.pack, given.recorded)
    print(f"{said.bad} cases did not hold" if said.bad else "every case held")
    return 1 if said.bad else 0


if __name__ == "__main__":
    sys.exit(main())
