# SPDX-License-Identifier: Apache-2.0
"""A walk beside its launches one by one: every byte that either writes must be the same. The walk goes twice as it is, then twice with the bases of its matrices, from which it tells
their scales (docs/formats.md, "Bases"); the launches alone read the scales.

  walk.py NEW [--round OTHER] [--card N] [--rows 1,2,3,4,5,6,7,8] [--chats 4+4,1+7,...] [--cards 1,2,4] [--layers 5] [--times]

NEW holds libhoneypot_<kind>.so (kernels/build.sh); with --round the walk is that of another folder. What is walked is a round of one chat in Muse Glimmer, or of several: whole layers with made-up weights, in the
shapes a card has when the model lies on one, two or four of them (there without what goes between the cards: that is in walk_shared.py); the drafter reads behind two of them, and behind
the last attention of one chat only its last row goes on. The launches alone are the expected side: beside.py and edges.py say whether they are right. Then: where a walk must end, and
that a list which was refused says why. --times adds microseconds a layer, by turns; only on a V100 does that say something.
Ends with 0 if every case held, 1 if one did not."""
from __future__ import annotations

import argparse
import ctypes as C
import statistics
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np

from beside import HALF, HEAD, NORM_EPS, POST_EPS, SCORE_SCALE, WIDTH, WORD, Rooms, angles, halves, told
from card import Card, Gate, Kind, Room
from replay import SMALL

SPLIT, PLAIN, SILU, WINDOW, ALL, SANDWICH, TAP, ATTEND, SHARED, WINDOWS, ALLS, INLET, BACK, OUTLET = range(1, 15)  # round/list.h
FORMS = {SPLIT: ("multiply", "split"), PLAIN: ("multiply", "plain"), SILU: ("multiply", "silu"), WINDOW: ("attention", "round_window"), ALL: ("attention", "round_all"),
         SANDWICH: ("norm", "sandwich"), TAP: ("draft", "tap"), ATTEND: ("links", "attend"), SHARED: ("links", "sandwich"),
         WINDOWS: ("attention", "rounds_window"), ALLS: ("attention", "rounds_all"), INLET: ("links", "inlet"), BACK: ("links", "look"), OUTLET: ("links", "outlet")}
STEP_BYTES, COUNTS, TAPS = 192, 256, 5
# Rows of the chats of a round. "=": all of them of one chat, each behind the ones before. "0": a chat without rows.
CHATS = ("4+4", "1+7", "7+1", "1+1", "3+3+2", "2+2+2+2", "5+0+2+1", "1+1+1+1+1+1+1+1", "=3+5", "=1+2+4")
MORE_CHATS = ("8+8", "2+2+2+2+2+2+2+2", "1+2+3+4+1+2+3", "0+5+1+0+6+1+1+1", "4+4+4+4", "1+7+2", "5+6+1+4", "3+0+8+2", "2+2+2+2+2+2", "+".join("1" * 16), "=8+5", "=3+8+5")  # for two and four cards
BEFORE = (2500, 0, 45, 1300, 2041, 31, 3000, 700) * 2  # rows of those chats
PARTS = {1: dict(split=4, o=5, gate_up=1, down=6), 2: dict(split=8, o=4, gate_up=2, down=6), 4: dict(split=16, o=4, gate_up=4, down=4)}  # of the width


class Launch(C.Structure):
    _fields_ = [("kind", C.c_int32), ("door", C.c_void_p)]


class Made(C.Structure):
    _fields_ = [("launches", C.c_int32), ("steps", C.c_int32), ("heads", C.c_int32), ("cards", C.c_int32), ("several", C.c_int32), ("rows", C.c_int32)]


class Place:
    """An address that nobody goes to."""

    def __init__(self, at: int) -> None:
        self.at = at


class Engine:
    def __init__(self, card: Card, folder: Path, walks: Path | None = None) -> None:
        self.card = card
        self.kinds = {name: Kind(card, walks if walks and name == "round" else folder, name) for name in ("multiply", "attention", "norm", "draft", "links", "round")}
        self.make = self.kinds["round"].lib.round_list
        self.make.restype, self.make.argtypes = Made, [C.c_void_p, C.c_int32, C.c_void_p, C.c_int32]
        self.bases: dict[int, int] = {}  # where those of a matrix lie, by where its codes do

    def place(self, room: Rooms, made: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]) -> dict[str, tuple[Room | Place, Room | Place]]:
        """Matrices with bases, brought to the card."""
        placed = {name: tuple(room(plane) for plane in planes) for name, planes in made.items()}
        self.bases |= {codes.at: bases.at for codes, _, bases in placed.values()}
        return {name: (codes, scales) for name, (codes, scales, _) in placed.items()}

    def with_bases(self, launches: list[tuple[int, C.Structure]]) -> list[tuple[int, C.Structure]]:
        """The same launches, told of the bases of every matrix they have."""
        again = [(kind, type(given).from_buffer_copy(given)) for kind, given in launches]
        for _, given in again:
            for before in ("", "next_"):
                if hasattr(given, before + "bases") and (codes := getattr(given, before + "codes")):
                    setattr(given, before + "bases", self.bases[codes])
        return again

    def given(self, kind: int, **fields: object) -> tuple[int, C.Structure]:
        """The door's struct, as a runner fills it."""
        library, door = FORMS[kind]
        form = self.kinds[library].forms[f"{library}_{door}"]
        names = {name for name, _ in form._fields_}
        fields = dict.fromkeys(names & {"bases", "next_bases"} | (names & {"sums", "met"} if kind == SHARED else set())) | fields  # sums and met: for more rows than a walk has
        assert {name for name, _ in form._fields_} == set(fields), (door, {name for name, _ in form._fields_} ^ set(fields))
        if isinstance(sums := fields.get("sums"), Room) and "parts" in fields:  # as doors.def of the multiply says
            columns = 2 * (fields["columns"] + fields["kv_columns"]) if kind == SPLIT else 2 * fields["columns"] if kind == SILU else fields["columns"]
            assert sums.bytes >= columns * fields["parts"] * -(-fields["rows"] // 8) * 8 * 4, f"{door} would write behind the room for the sums of its parts"
        given = form()
        for name, sort in form._fields_:
            value = fields[name]
            setattr(given, name, value.at if isinstance(value, Room | Place) else sort(*value) if isinstance(value, tuple) else value)
        return kind, given

    def launch(self, kind: int, given: C.Structure) -> None:
        library, door = FORMS[kind]
        k = self.kinds[library]
        function = getattr(k.lib, f"{library}_{door}")
        function.argtypes = [C.c_void_p, C.c_void_p]
        k.said(function(C.byref(given), self.card.queue))

    def list(self, launches: list[tuple[int, C.Structure]], room: int | None = None) -> tuple[Made, np.ndarray, str]:
        every = (Launch * len(launches))(*(Launch(kind, C.addressof(given)) for kind, given in launches))
        room = 4 * len(launches) if room is None else room
        table = np.full((room + 1, STEP_BYTES), 0xA5, np.uint8)
        made = self.make(every, len(launches), table.ctypes.data, room)
        assert (table[made.steps:] == 0xA5).all(), "round_list wrote behind the steps it speaks of"
        return made, table[:made.steps].copy(), "" if made.launches else self.kinds["round"].why().decode()


class Layers:
    """The memory of some layers for `rows` rows behind `before` others, and their launches. `chats`: whose rows they are, as in CHATS, if not of one chat."""

    def __init__(self, engine: Engine, room: Rooms, weights: dict[str, tuple[Room | Place, Room | Place]], cards: int, rows: int, before: int, layers: int, chats: str = "") -> None:
        self.cards, self.rows, self.weights = cards, rows, weights
        self.q, self.kv, self.middle = q, kv, middle = 4096 // cards, max(256 // cards, 128), 19968 // cards
        self.heads, self.kv_heads = 32 // cards, max(2 // cards, 1)
        each = [int(n) for n in chats.strip("=").split("+")] if chats else [rows]
        assert sum(each) == rows
        starts, one = np.cumsum([0, *each]), chats.startswith("=")
        befores = [before] if not chats else [BEFORE[0] + int(s) for s in starts[:-1]] if one else [*BEFORE[:len(each)]]
        lengths = [b + n for b, n in zip(befores, each)]
        kv_heads, length = self.kv_heads, max(lengths)
        self.length, ring = length, (2048 + rows) // 16 + 2
        self.pages = pages = {WINDOW: ring, ALL: length // 16 + 1}
        # Which page of the keys is a page of a chat's: the chats lie behind each other, and their lines in the table stand the other way round.
        whose = [0] * len(each) if one or not chats else [*range(len(each) - 1, -1, -1)]
        lines = {reach: np.stack([np.arange(pages[ALL]) % pages[reach] + line * pages[reach] for line in range(max(whose) + 1)]) for reach in (WINDOW, ALL)}
        self.kept = {reach: lines[reach].shape[0] * pages[reach] * 16 for reach in (WINDOW, ALL)}  # slots
        positions = [np.arange(b, n) for b, n in zip(befores, lengths)]
        self.table = {reach: room(lines[reach].astype(WORD)) for reach in (WINDOW, ALL)}
        self.places = {reach: room(np.concatenate([lines[reach][line][at // 16] * 16 + at % 16 for line, at in zip(whose, positions)]).astype(WORD)) for reach in (WINDOW, ALL)}
        self.positions, self.length_at, self.turn = room(np.concatenate(positions).astype(WORD)), room(np.array(lengths, WORD)), room(angles(length))
        self.family = room(np.array([(2 << r) - 1 + (r << 8) for n in each for r in range(n)], WORD))
        self.several = dict(chats=len(each), tables=max(whose) + 1, starts=room(starts.astype(WORD)), whose=room(np.array(whose, WORD))) if chats else {}
        self.post, self.following = room(halves(1, WIDTH, scale=0.1)), room(halves(2, WIDTH, scale=0.1))
        # What the layers write, each with what lies there before; then what must be zero again.
        self.written = {"hidden": room(halves(3, rows, WIDTH)), "past": room(halves(4, rows, WIDTH, scale=5)), "q": room(halves(5, rows, q)), "gate": room(halves(6, rows, q)),
                        "k": room(halves(7, rows, kv)), "v": room(halves(8, rows, kv)), "seen": room(halves(9, rows, q)), "middle": room(halves(10, rows, middle)),
                        "taps": room(halves(11, rows, TAPS, WIDTH))}
        for i in range(layers):
            reach = self.reach(i)
            for name in ("keys", "values"):
                self.written[f"{name} {i}"] = room(halves(12 + 2 * i + (name == "keys"), self.kept[reach], kv_heads, HEAD))
        self.before = {name: there.get() for name, there in self.written.items()}
        self.zeros = {"met": room(np.zeros(2 * 19968 // 64, np.uint32)), "counts": room(np.zeros(COUNTS, np.uint32))}
        self.pieces, self.sums = room.empty(np.float32, 6 * WIDTH, -(-rows // 8) * 8), room.empty(np.float32, rows, 85760)
        self.engine = engine
        self.launches: list[tuple[int, C.Structure]] = []
        for i in range(layers):
            self.layer(i, layers)

    @staticmethod
    def reach(layer: int) -> int:
        return WINDOW if layer % 4 != 3 else ALL

    def put(self, kind: int, **fields: object) -> None:
        self.launches.append(self.engine.given(kind, **fields))

    def part(self, name: str, row: int) -> int:
        """Where a row begins that one of the layers' places has."""
        return self.written[name].at + row * int(np.prod(self.written[name].shape[1:])) * 2

    def split(self, parts: int) -> None:
        w, (codes, scales) = self.written, self.weights["split"]
        self.put(SPLIT, rows=self.rows, width=WIDTH, columns=self.q, kv_columns=self.kv, scale=(SMALL, SMALL / 2, SMALL * 2, SMALL * 3), input=w["hidden"], q=w["q"], gate=w["gate"],
                 k=w["k"], v=w["v"], parts=parts, codes=codes, scales=scales, sums=self.pieces, met=self.zeros["met"])

    def attention(self, i: int) -> dict[str, object]:
        """What the door of a layer's attention is given, whichever it is."""
        w, reach = self.written, self.reach(i)
        return dict(rows=self.rows, heads=self.heads, slots=self.kept[reach], pages=self.pages[ALL], eps=NORM_EPS, scale=SCORE_SCALE, length=self.length_at,
                    places=self.places[reach], table=self.table[reach], family=self.family, gate=w["gate"], k=w["k"], v=w["v"], q=w["q"], keys=w[f"keys {i}"],
                    values=w[f"values {i}"], sums=self.sums, output=w["seen"], **(dict(reach=self.length, positions=self.positions, angles=self.turn) if reach == WINDOW else {}), **self.several)

    def layer(self, i: int, layers: int) -> None:
        parts, last = PARTS[self.cards], i == layers - 1 and not self.several
        few = lambda name: dict(parts=parts[name], codes=self.weights[name][0], scales=self.weights[name][1], sums=self.pieces, met=self.zeros["met"])
        self.split(parts["split"])
        self.put(self.reach(i) if not self.several else {WINDOW: WINDOWS, ALL: ALLS}[self.reach(i)], kv_heads=self.kv_heads, **self.attention(i))
        on, row = (1, self.rows - 1) if last else (self.rows, 0)  # behind the last attention the last row alone
        hidden, past, middle = self.part("hidden", row), self.part("past", row), self.part("middle", row)
        self.put(PLAIN, rows=on, width=self.q, columns=WIDTH, scale=SMALL, input=self.part("seen", row), output=hidden, **few("o"))
        norms = lambda gemma: self.put(SANDWICH, rows=on, width=WIDTH, post_eps=POST_EPS, next_eps=NORM_EPS, next_gemma=gemma, hidden=hidden, past=past, post=self.post, next=self.following)
        norms(True)
        self.put(SILU, rows=on, width=WIDTH, columns=self.middle, scale=(SMALL, SMALL * 2), input=hidden, output=middle, **few("gate_up"))
        self.put(PLAIN, rows=on, width=self.middle, columns=WIDTH, scale=SMALL * 4, input=middle, output=hidden, **few("down"))
        norms(not last)
        if i in (0, layers - 1):
            self.put(TAP, rows=on, tap=i % TAPS, input=past, taps=self.written["taps"])

    def start(self) -> None:
        for name, there in self.written.items():
            there.put(self.before[name])

    def end(self) -> dict[str, np.ndarray]:
        return {name: there.get() for name, there in (self.written | self.zeros).items()}

    def judge(self, new: dict[str, np.ndarray], expected: dict[str, np.ndarray]) -> str:
        """What is wrong with what a walk left, seen beside what the launches left."""
        bits = lambda numbers: numbers.view(np.uint16)
        what = [f"{name}: {int((bits(new[name]) != bits(old)).sum())} of {bits(old).size}" for name, old in expected.items() if not np.array_equal(bits(new[name]), bits(old))]
        what += [f"{name} say nothing" for name in self.written if not np.isfinite(expected[name]).all() or np.array_equal(bits(expected[name]), bits(self.before[name]))]
        what += [f"the launches leave something in {name}" for name in self.zeros if expected[name].any()]
        return ", ".join(what)


def spread(laps: list[float]) -> str:
    """The middle of some laps, the fastest and the slowest."""
    return f"{statistics.median(laps):.1f} ({min(laps):.1f} to {max(laps):.1f})"


def rounds_of(rows: str, chats: str) -> Iterator[tuple[str, int, int, str]]:
    """What the rounds that were asked for are called, how many rows each has and how many are before them, and whose they are."""
    for n in filter(None, rows.split(",")):
        for before in (0, 45, 2500, 7011):  # behind the last a block has five or six tiles of the keys
            yield f"{n} rows after {before}", int(n), before, ""
    for one in filter(None, chats.split(",")):
        yield f"chats of {one} rows", sum(map(int, one.strip("=").split("+"))), BEFORE[0], one


def shapes_of(cards: int) -> dict[str, tuple[int, int]]:
    """Columns and width of the matrices of a layer that a card has."""
    q, kv, middle = 4096 // cards, max(256 // cards, 128), 19968 // cards
    return {"split": (2 * (q + kv), WIDTH), "o": (WIDTH, q), "gate_up": (2 * middle, WIDTH), "down": (WIDTH, middle)}


def made_up(seed: int, shapes: dict[str, tuple[int, int]]) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Codes, scales and bases for matrices of so many columns and such a width: bases on both sides of 0x40, as real ones are, so that each of their bits says something."""
    return {name: told(100 * seed + i, columns, width, 0x10, 0x60) for i, (name, (columns, width)) in enumerate(shapes.items())}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("new", type=Path)
    parser.add_argument("--round", type=Path)
    parser.add_argument("--card", type=int, default=0)
    parser.add_argument("--rows", default="1,2,3,4,5,6,7,8")
    parser.add_argument("--chats", default=",".join(CHATS))
    parser.add_argument("--cards", default="1,2,4")
    parser.add_argument("--layers", type=int, default=5)
    parser.add_argument("--times", action="store_true")
    said = parser.parse_args()
    card = Card(said.card)
    gate, engine, held, failed = Gate(card), Engine(card, said.new, said.round), 0, 0

    def judge(case: str, what: str) -> None:
        nonlocal held, failed
        held, failed = held + (not what), failed + bool(what)
        if what:
            print(f"FAIL  {case}: {what}", flush=True)

    for cards in map(int, said.cards.split(",")):
        with Rooms(card) as outer:
            weights = engine.place(outer, made_up(cards, shapes_of(cards)))
            for name, rows, before, chats in rounds_of(said.rows, said.chats):
                with Rooms(card) as room:
                    case = f"{cards} cards, {name}"
                    one = Layers(engine, room, weights, cards, rows, before, said.layers, chats)
                    made, table, why = engine.list(one.launches)
                    if made.launches != len(one.launches) or made.heads != 32 // cards:
                        judge(case, f"the list ends after {made.launches} of {len(one.launches)} launches, {made.heads} heads: {why}")
                        continue
                    walk = engine.kinds["round"].door("walk", steps=made.steps, heads=made.heads, cards=made.cards, several=made.several, rows=made.rows, list=room(table), counts=one.zeros["counts"])
                    also, other, _ = engine.list(engine.with_bases(one.launches))
                    assert bytes(also) == bytes(made) and not np.array_equal(other, table)
                    based = engine.kinds["round"].door("walk", steps=made.steps, heads=made.heads, cards=made.cards, several=made.several, rows=made.rows, list=room(other), counts=one.zeros["counts"])

                    def alone() -> None:
                        for kind, given in one.launches:
                            engine.launch(kind, given)

                    one.start(), alone(), card.wait()
                    expected = one.end()
                    for lap, work in (("", walk), (", once more", walk), (", with bases", based), (", with bases once more", based)):
                        one.start()
                        judge(case + lap, "" if gate.lets(work) else "the launch waited for the card")
                        judge(case + lap, one.judge(one.end(), expected))
                    if said.times and before == 2500:
                        laps: dict[str, list[float]] = {"alone": [], "walk": [], "based": []}
                        for lap in range(9):
                            for name, work in (("alone", alone), ("walk", walk), ("based", based))[:: 1 if lap % 2 else -1]:
                                laps[name].append(card.microseconds(work, 4) / said.layers)
                        print(f"time  {case}: {statistics.median(laps['alone']):.1f} us a layer alone, in a walk {spread(laps['walk'])}, with bases {spread(laps['based'])}", flush=True)

    with Rooms(card) as room:  # where a walk ends; nothing of this is launched
        some = {name: (1 << 20, 2 << 20) for name in shapes_of(1)}
        one = Layers(engine, room, {name: (Place(a), Place(b)) for name, (a, b) in some.items()}, 1, 3, 40, 2)
        other = Layers(engine, room, {name: (Place(a), Place(b)) for name, (a, b) in some.items()}, 2, 3, 40, 1)
        several = Layers(engine, room, {name: (Place(a), Place(b)) for name, (a, b) in some.items()}, 1, 3, 40, 2, "1+2")

        def changed(at: int, **fields: object) -> list[tuple[int, C.Structure]]:
            launches = list(one.launches)
            kind, given = launches[at]
            again = type(given).from_buffer_copy(given)
            for name, value in fields.items():
                assert hasattr(again, name)
                setattr(again, name, value)
            return [*launches[:at], (kind, again), *launches[at + 1:]]

        whole = len(one.launches)
        cases = {
            "all of it": (one.launches, None, whole), "no room for the second step of the attention": (one.launches, 2, 1), "no room at all": (one.launches, 0, 0),
            "nine rows": (changed(0, rows=9), None, 0), "nine rows of a norm": (changed(3, rows=9), None, 3), "more parts than blocks": (changed(0, parts=5), None, 0),
            "parts without sums": (changed(2, sums=None), None, 2), "an odd width": (changed(5, width=19968 - 64), None, 5), "other heads": (one.launches[:2] + other.launches, None, 3),
            "heads that no program has": (changed(1, heads=24), None, 1), "the same keys twice": (one.launches[:2] * 2, None, 3), "rows of another width": (changed(3, width=6144), None, 3),
            "the drafter before any norm": (one.launches[7:8], None, 0), "the drafter reads other rows": (changed(7, rows=2), None, 7), "a sixth place": (changed(7, tap=5), None, 7),
            "several chats": (several.launches, None, whole), "several chats, then one": ([*several.launches[:9], one.launches[9]], None, 9),
            "a kind that is not known": ([*one.launches[:4], (99, one.launches[4][1])], None, 4)}
        for case, (launches, steps, expected) in cases.items():
            made, _, why = engine.list(launches, steps)
            judge(case, "" if made.launches == expected and bool(why) == (expected == 0) else f"{made.launches} launches and not {expected}, {why!r}")
    print(f"{card.name}: {'all held' if not failed else 'NOT all held'}, {held} cases, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
