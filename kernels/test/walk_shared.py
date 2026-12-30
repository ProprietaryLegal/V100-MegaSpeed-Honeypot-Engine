# SPDX-License-Identifier: Apache-2.0
"""A walk on two or four cards that share a model, beside the links' own launches one by one: every byte that either writes must be the same, on every card.

  walk_shared.py NEW [--round OTHER] [--card 0] [--cards 2,4] [--rows 1,2,3,4,5,6,7,8] [--chats 4+4,1+7,...] [--layers 5] [--times]

NEW and --round as in walk.py. --card: those that share, two or four with direct links between them (0,1). One card alone plays all of them: its mail lies so that what it sends to a
neighbour comes back as the neighbour's own word; so everything but the wires is tried, and how long it takes without them.
Walks and single launches go by turns, for the mail counts for both. Walks also go with the bases of their matrices, as in walk.py. With several cards: one of them comes late, and one
never. Ends with 0 if every case held, 1 if one did not."""
from __future__ import annotations

import argparse
import ctypes as C
import statistics
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from beside import NORM_EPS, POST_EPS, WIDTH, Rooms, halves
from card import Card, Gate, Room
from replay import SMALL
from walk import ATTEND, CHATS, MORE_CHATS, PLAIN, SHARED, SPLIT, TAP, TAPS, Engine, Layers, Place, made_up, rounds_of, shapes_of, spread

MOST, HEAD_BYTES, PIECES = 160, 768, 26  # rows of a mail; links/mail.cuh
WORDS = 202240  # columns of the head


def mail_bytes(cards: int, columns: int = WIDTH) -> int:
    """Of a mail for rows of so many columns: the heads, then in two banks what each card sends."""
    return HEAD_BYTES * MOST + 2 * cards * MOST * columns * 2


def in_a_block(units: int) -> int:
    """Pieces::in_a_block, crates/layers/src/pieces.rs."""
    return next((parts for parts in (8, 4, 2) if units * parts <= 8 * 160), 1)


class Shared(Layers):
    """The layers of one of the cards. `mail`: what every launch is told of the mails."""

    def __init__(self, engine: Engine, room: Rooms, weights: dict[str, tuple[Room | Place, Room | Place]], cards: int, rows: int, before: int, layers: int, mail: dict[str, object],
                 chats: str = "") -> None:
        self.mail, self.words = mail, room(halves(99, rows, WORDS // cards))
        super().__init__(engine, room, weights, cards, rows, before, layers, chats)
        self.written["words"], self.before["words"] = self.words, self.words.get()

    def head(self, rows: int, row: int) -> None:
        """Behind the last layer the words' chances, from so many rows of `hidden`."""
        codes, scales = self.weights["head"]
        self.put(PLAIN, rows=rows, width=WIDTH, columns=WORDS // self.cards, parts=1, scale=SMALL, codes=codes, scales=scales, input=self.part("hidden", row), output=self.words, sums=None, met=None)

    def exchange(self, name: str, width: int, source: str, on: int, row: int, gemma: bool, behind: dict[str, object], soon: str | None) -> None:
        codes, scales = self.weights[name]
        nothing = dict(what=0, next_columns=0, more_columns=0, kv_columns=0, parts=0, next_scale=(0., 0., 0., 0.), next_codes=None, next_scales=None, q=None, gate=None, k=None, v=None)
        self.put(SHARED, **self.mail, rows=on, width=width, columns=WIDTH, factor=SMALL if name == "o" else SMALL * 4, codes=codes, scales=scales, input=self.part(source, row),
                 post_eps=POST_EPS, next_eps=NORM_EPS, next_gemma=gemma, hidden=self.part("hidden", row), past=self.part("past", row), post=self.post, next=self.following,
                 **nothing | behind, **self.soon(soon))

    def soon(self, name: str | None) -> dict[str, object]:
        """The matrix that a single launch asks for ahead; a walk does that by itself."""
        if not name:
            return dict(soon_width=0, soon_codes=None, soon_scales=None)
        return dict(soon_width=self.q if name == "o" else self.middle, soon_codes=self.weights[name][0], soon_scales=self.weights[name][1])

    def layer(self, i: int, layers: int) -> None:
        last, w = i == layers - 1, self.written
        lone = last and not self.several
        split = in_a_block((self.q + self.kv) // 16)
        if i == 0:
            self.split(split)
        self.put(ATTEND, **dict(chats=1, tables=1, starts=None, whose=None, reach=0, positions=None, angles=None) | self.attention(i), **self.soon("o"))
        on, row = (1, self.rows - 1) if lone else (self.rows, 0)  # behind the last attention of one chat its last row alone
        codes, scales = self.weights["gate_up"]
        self.exchange("o", self.q, "seen", on, row, True, dict(what=2, next_columns=2 * self.middle, more_columns=self.middle, parts=in_a_block(self.middle // 32),
                                                             next_scale=(SMALL, SMALL * 2, 0., 0.), next_codes=codes, next_scales=scales, q=self.part("middle", row)), "down")
        codes, scales = self.weights["split"]
        self.exchange("down", self.middle, "middle", on, row, not last, {} if last else dict(
            what=1, next_columns=2 * (self.q + self.kv), more_columns=self.q, kv_columns=self.kv, parts=split, next_scale=(SMALL, SMALL / 2, SMALL * 2, SMALL * 3),
            next_codes=codes, next_scales=scales, q=w["q"], gate=w["gate"], k=w["k"], v=w["v"]), None)
        if i in (0, layers - 1):
            self.put(TAP, rows=on, tap=i % TAPS, input=self.part("past", row), taps=w["taps"])
        if last:
            self.head(on, row)


class Side:
    """One of the cards: its queue and libraries, its weights and its mail."""

    def __init__(self, number: int, rank: int, cards: int, folder: Path, walks: Path | None) -> None:
        self.rank, self.cards, self.card = rank, cards, Card(number)
        self.context = C.c_void_p()
        self.card("cuCtxGetCurrent", C.byref(self.context))
        self.engine, self.gate = Engine(self.card, folder, walks), Gate(self.card)
        self.outer = Rooms(self.card)
        self.weights = self.engine.place(self.outer, made_up(7 * cards + rank, shapes_of(cards) | {"head": (WORDS // cards, WIDTH)}))
        self.mail, self.box = self.outer(np.zeros(mail_bytes(cards), np.uint8)), self.outer(np.zeros(256, np.uint8))

    def select(self) -> None:
        self.card("cuCtxSetCurrent", self.context)

    def fields(self, sides: list[Side], gone: Room | None = None, which: str = "mail", columns: int = WIDTH) -> dict[str, object]:
        """What this card's launches are told of one of its mails. If it plays all cards, its neighbour's mail is its own, moved so that the word it sends there lies where the
        neighbour's would. `gone`: where the words of the last card but itself go then, so that they never come."""
        if len(sides) == self.cards:
            mails: list[Room | Place | None] = [getattr(side, which) for side in sides]
        else:
            mails = [Place(getattr(self, which).at + (k - self.rank) * MOST * columns * 2) for k in range(self.cards)]
            if gone:
                mails[0] = gone
        return dict(rank=self.rank, cards=self.cards, most=MOST, state=self.box, **{f"mail{k}": mails[k] if k < self.cards else None for k in range(4)})

    def miscounted(self, sent: np.ndarray, which: str = "mail") -> str:
        """What is wrong with what a mail says between two programs: each of its rows was sent so often, all pieces of it."""
        head = getattr(self, which).get()[:HEAD_BYTES * MOST].view(np.uint32).reshape(MOST, -1)
        if head[:, PIECES:PIECES + 4].any():
            return "a meeting is not over"
        turn, again = head[:, :PIECES], head[:, PIECES + 6:2 * PIECES + 6]
        if (turn != turn[:, :1]).any() or (which == "mail" and (again != turn).any()):
            return "the pieces of a row were sent more or less often than each other"
        return "" if np.array_equal(turn[:, 0], sent) else f"{turn[:9, 0]} and not {sent[:9]}"

    def fault(self) -> int:
        self.select()
        self.card.wait()
        return int(self.box.get()[:4].view(np.uint32)[0])


def together(sides: list[Side], work: list[Callable[[], None]], late: int | None = None, gone: int | None = None) -> None:
    """Launches behind a closed gate on every card, then all of them go at once; one 20 ms later, one not at all."""
    there = [side for side in sides if side.rank != gone]
    for side in there:
        side.select()
        side.gate.close()
        side.card("cuEventRecord", side.card.start, side.card.queue)
        work[sides.index(side)]()
        side.card("cuEventRecord", side.card.stop, side.card.queue)
    for side in sorted(there, key=lambda side: side.rank == late):
        if side.rank == late:
            time.sleep(0.02)
        side.gate.open()
    for side in there:
        side.select()
        side.card.wait()


def took(sides: list[Side]) -> float:
    """Microseconds of what went last, on the card that took longest."""
    longest = 0.
    for side in sides:
        side.select()
        ms = C.c_float()
        side.card("cuEventElapsedTime", C.byref(ms), side.card.start, side.card.stop)
        longest = max(longest, ms.value * 1000)
    return longest


class Trial:
    """Some layers on every card, and the walk over them."""

    EVERYWHERE = ("hidden", "past", "taps")  # what every card has the same numbers of

    def __init__(self, sides: list[Side], rows: int, before: int, layers: int, gone: Room | None = None, chats: str = "") -> None:
        self.sides, self.rows, self.layers, self.rooms = sides, rows, layers, [Rooms(side.card) for side in sides]
        self.ones, self.walks, self.based, self.wrong = [], [], [], ""
        for side, room in zip(sides, self.rooms):
            side.select()
            one = Shared(side.engine, room, side.weights, side.cards, rows, before, layers, side.fields(sides, gone), chats)
            made, table, why = side.engine.list(one.launches)
            if (made.launches, made.heads, made.cards) != (len(one.launches), 32 // side.cards, side.cards) or made.rows < rows:
                self.wrong = f"the walk takes {made.launches} of {len(one.launches)} launches, for {made.rows} rows and {made.heads} heads of {made.cards} cards: {why}"
                return
            self.ones.append(one)
            self.walk(side, room, one, made, table)

    def walk(self, side: Side, room: Rooms, one: Layers, made: C.Structure, table: np.ndarray) -> None:
        """The walk that was made of a card's launches, and the one that knows the bases of their matrices."""
        also, other, _ = side.engine.list(side.engine.with_bases(one.launches))
        assert bytes(also) == bytes(made) and not np.array_equal(other, table)
        self.walks, self.based = ([*some, side.engine.kinds["round"].door("walk", steps=made.steps, heads=made.heads, cards=made.cards, several=made.several, rows=made.rows, list=room(steps),
                                                                          counts=one.zeros["counts"])] for some, steps in ((self.walks, table), (self.based, other)))

    def alone(self) -> list[Callable[[], None]]:
        def one_by_one(one: Shared) -> Callable[[], None]:
            return lambda: [one.engine.launch(kind, given) for kind, given in one.launches] and None
        return [one_by_one(one) for one in self.ones]

    def go(self, work: list[Callable[[], None]], late: int | None = None, gone: int | None = None) -> list[dict[str, np.ndarray]]:
        for side, one in zip(self.sides, self.ones):
            side.select()
            one.start()
        together(self.sides, work, late, gone)
        found = []
        for side, one in zip(self.sides, self.ones):
            side.select()
            found.append(one.end())
        return found

    def judge(self, new: list[dict[str, np.ndarray]], expected: list[dict[str, np.ndarray]]) -> str:
        what = [f"card {side.rank}: {wrong}" for side, one, a, b in zip(self.sides, self.ones, new, expected) if (wrong := one.judge(a, b))]
        what += [f"card {side.rank} has another {name} than card 0" for side, a in zip(self.sides, new) for name in self.EVERYWHERE if not np.array_equal(a[name], new[0][name])]
        what += [f"card {side.rank}: fault {fault}" for side in self.sides if (fault := side.fault())]
        return ", ".join(what)

    def free(self) -> None:
        for side, room in zip(self.sides, self.rooms):
            side.select()
            room.__exit__()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("new", type=Path)
    parser.add_argument("--round", type=Path)
    parser.add_argument("--card", default="0")
    parser.add_argument("--cards", default="")
    parser.add_argument("--rows", default="1,2,3,4,5,6,7,8")
    parser.add_argument("--chats", default=",".join(CHATS + MORE_CHATS))
    parser.add_argument("--layers", type=int, default=5)
    parser.add_argument("--times", action="store_true")
    said = parser.parse_args()
    numbers, held, failed = [int(n) for n in said.card.split(",")], 0, 0
    name = ""

    def judge(case: str, what: str) -> None:
        nonlocal held, failed
        held, failed = held + (not what), failed + bool(what)
        if what:
            print(f"FAIL  {case}: {what}", flush=True)

    for cards in map(int, (said.cards or ("2,4" if len(numbers) == 1 else str(len(numbers)))).split(",")):
        sides = [Side(numbers[0], cards - 1, cards, said.new, said.round)] if len(numbers) == 1 else [Side(n, k, cards, said.new, said.round) for k, n in enumerate(numbers)]
        name = sides[0].card.name
        for side in sides:
            side.select()
            for other in sides:
                if other is not side:
                    side.card("cuCtxEnablePeerAccess", other.context, 0)
        sent = np.zeros(MOST, int)
        how = f"{cards} cards" if len(numbers) > 1 else f"one card as {cards}"
        for which, rows, before, chats in rounds_of(said.rows, said.chats):
            case = f"{how}, {which}"
            one = Trial(sides, rows, before, said.layers, chats=chats)
            if one.wrong:
                judge(case, one.wrong)
                one.free()
                continue
            # Behind the last attention of one chat its last row alone goes on; it lies in the mail's first row.
            each = np.where(np.arange(MOST) < rows, 2 * (said.layers - (not chats)), 0)
            each[0] = 2 * said.layers
            expected = one.go(one.alone())
            judge(f"{case}, one by one", one.judge(expected, expected))
            sent += each
            for lap, work, late in (("", one.walks, None), (", once more", one.walks, (rows + before) % cards), (", with bases", one.based, None), (", one by one behind walks", one.alone(), None),
                                    (", a last time", one.walks, None), (", with bases once more", one.based, (rows + before) % cards)):
                judge(case + lap, one.judge(one.go(work, late), expected))
                sent += each
            for side in sides:
                side.select()
                judge(f"{case}, card {side.rank}'s counts", side.miscounted(sent))
            if said.times and before == 2500:
                laps: dict[str, list[float]] = {"alone": [], "walk": [], "based": []}
                for lap in range(9):
                    for what, work in (("alone", one.alone()), ("walk", one.walks), ("based", one.based))[:: 1 if lap % 2 else -1]:
                        together(sides, work)
                        sent += each
                        laps[what].append(took(sides) / said.layers)
                print(f"time  {case}: {statistics.median(laps['alone']):.1f} us a layer one by one, in a walk {spread(laps['walk'])}, with bases {spread(laps['based'])}", flush=True)
            one.free()
        # One card never comes: every other one says so in time, and every program ends.
        sides[0].select()
        away = sides[0].outer(np.zeros(mail_bytes(cards), np.uint8)) if len(numbers) == 1 else None
        one = Trial(sides, 3, 45, said.layers, away)
        gone = None if away else cards - 1
        for side, layers in zip(sides, one.ones):
            side.select()
            layers.start()
        start = time.monotonic()
        together(sides, one.walks, gone=gone)
        seconds = time.monotonic() - start
        for side, layers in zip(sides, one.ones):
            if side.rank != gone:
                wanted = 4 + (0 if away else cards - 1)
                judge(f"{how}, one of them missing", "" if side.fault() == wanted and seconds < 1 else f"card {side.rank} has fault {side.fault()} and not {wanted}, after {seconds:.2f} s")
                judge(f"{how}, one of them missing, counts", "a count is left" if layers.zeros["counts"].get().any() else "")
        one.free()

    side = sides[0]
    side.select()
    with Rooms(side.card) as room:  # where a walk ends; nothing of this is launched
        places = {name: (Place(1 << 20), Place(2 << 20)) for name in side.weights}
        mail = side.fields(sides)
        make = lambda mail, rows=3, layers=2: Shared(side.engine, room, places, side.cards, rows, 40, layers, mail).launches
        several = Shared(side.engine, room, places, side.cards, 3, 40, 1, mail, "1+2").launches
        one, other, whole = make(mail), Layers(side.engine, room, places, 1, 3, 40, 1).launches, 2 + 3 * 2 + 2

        def changed(at: int, **fields: object) -> list[tuple[int, C.Structure]]:
            kind, given = one[at]
            again = type(given).from_buffer_copy(given)
            for field, value in fields.items():
                assert hasattr(again, field)
                setattr(again, field, value)
            return [*one[:at], (kind, again), *one[at + 1:]]

        assert [kind for kind, _ in one] == [SPLIT, ATTEND, SHARED, SHARED, TAP, ATTEND, SHARED, SHARED, TAP, PLAIN] and len(one) == whole
        cases = {
            "all of it": (one, None, whole), "no room for the matrix behind": (one, 5, 2), "no room at all": (one, 0, 0), "nine rows of one chat": (changed(2, rows=9), None, 2), "seventeen rows": (changed(2, rows=17), None, 2), "a mail for two rows": (changed(2, most=2), None, 2),
            "another mail": (changed(3, mail0=one[3][1].mail0 + 4096), None, 3), "another card": (changed(3, rank=(side.rank + 1) % side.cards), None, 3), "three parts": (changed(2, parts=3), None, 2),
            "a row more than before": ([*one[:8], one[2]], None, 8), "two chats without starts": (changed(1, chats=2), None, 1), "one chat, then several": ([*one[:5], several[1], *one[6:]], None, 5), "one card's attention": ([*one[:1], other[1], *one[2:]], None, 1),
            "one card's norm": ([*one[:2], other[3], *one[2:]], None, 2), "the same keys twice": ([*one[:4], *one[1:4]], None, 4), "the drafter reads other rows": (changed(4, rows=2), None, 4),
            "a head in two parts": (changed(9, parts=2, sums=1 << 20, met=1 << 20), None, 9), "a head too small": (changed(9, columns=WIDTH * 2), None, whole), "half a head": (changed(9, columns=39936), None, whole)}
        for case, (launches, steps, expected) in cases.items():
            made, _, why = side.engine.list(launches, steps)
            judge(case, "" if made.launches == expected and bool(why) == (expected == 0) else f"{made.launches} launches and not {expected}, {why!r}")
    print(f"{name}: {'all held' if not failed else 'NOT all held'}, {held} cases, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
