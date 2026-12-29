# SPDX-License-Identifier: Apache-2.0
"""A walk through the drafter's layers on two or four cards, beside its launches one by one: every byte that either writes must be the same, on every card.

  walk_draft.py NEW [--round OTHER] [--card 0] [--cards 2,4] [--chats 1x8,2x4,...] [--layers 5] [--times]

NEW, --round, --card and --cards as in walk_shared.py, which this is made of. --chats: how many, and the rows of a block of guesses. The launches alone are the expected side:
links/tests/blocks.py and draft/test/beside.py say whether they are right. Ends with 0 if every case held, 1 if one did not."""
from __future__ import annotations

import argparse
import ctypes as C
import statistics
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from beside import HALF, HEAD, WIDTH, WORD, Rooms, angles, halves
from card import Room
from replay import SMALL
from walk import BACK, BEFORE, COUNTS, INLET, OUTLET, PLAIN, Engine, Layers, Place
from walk_shared import MOST, WORDS, Shared, Side, Trial, in_a_block, mail_bytes, together, took

DELTAS, MORE = 1664, 7  # columns of the filters' matrix; guesses of the round before that a block may stand behind
SHAPES = "1x8,1x2,1x5,1x3,2x4,3x2,2x8,1x16,1x9,3x5,8x2,4x4,2x5,5x3"
NOTHING = dict(gate=None, k=None, v=None, kv_columns=0)
NOT_SOON = dict(soon_width=0, soon_codes=None, soon_scales=None)


def shapes_of(cards: int) -> dict[str, tuple[int, int]]:
    """Columns and width of the matrices of a layer that a card has."""
    q, kv, middle = 4096 // cards, 1024 // cards, 19968 // cards
    return {"split": (q + 2 * kv, WIDTH), "o": (WIDTH, q), "gate_up": (2 * middle, WIDTH), "down": (WIDTH, middle)}


def made_up(seed: int, cards: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    random = np.random.default_rng(seed)
    return {name: (random.integers(0, 256, (columns, width // 2), np.uint8), random.integers(0x10, 0x48, (columns, width // 16), np.uint8)) for name, (columns, width) in shapes_of(cards).items()}


class Drafter(Layers):
    """The memory of the drafter's layers on one of the cards, for blocks of so many rows behind `befores` confirmed ones, and their launches."""

    def __init__(self, engine: Engine, room: Rooms, weights: dict[str, tuple[Room | Place, Room | Place]], cards: int, befores: list[int], block: int, layers: int,
                 mail: dict[str, object], filters: dict[str, object]) -> None:
        self.engine, self.weights, self.cards, self.mail, self.filters, self.launches = engine, weights, cards, mail, filters, []
        self.q, self.kv, self.middle = 4096 // cards, 1024 // cards, 19968 // cards
        chats, kv_heads = len(befores), 8 // cards
        self.shape, rows = dict(chats=chats, block=block), chats * block
        ring = (2048 + 2 * block) // 16 + 2
        pages = max(befores) // 16 + 2
        # So many guesses were accepted just now; where the block begins says the card itself.
        extra = np.array([min(before, (3 * chat + 2) % (MORE + 1)) for chat, before in enumerate(befores)], WORD)
        whose = [*range(chats - 1, -1, -1)]
        requests = np.array([[0, 0, 0, before - more, line] for before, more, line in zip(befores, extra, whose)], WORD)
        turn = angles(max(befores) + block + MORE + 1)
        self.look = dict(
            slots=chats * ring * 16, pages=pages, tables=chats, requests=room(requests), extra=room(extra) if chats > 1 or befores[0] % 2 else None,
            angles=room(np.stack([turn[at:at + block + MORE] for at in (requests[:, 3])])), table=room(np.stack([np.arange(pages) % ring + line * ring for line in range(chats)]).astype(WORD)),
            keys=room(halves(20, chats * ring * 16, kv_heads, HEAD)), values=room(halves(21, chats * ring * 16, kv_heads, HEAD)), q_norm=room(halves(22, HEAD)), k_norm=room(halves(23, HEAD)))
        if self.look["extra"] is None:
            requests[:, 3] = befores
            self.look["requests"], self.look["angles"] = room(requests), room(np.stack([turn[at:at + block + MORE] for at in befores]))
        self.filter, self.base, self.norm = room(halves(24, DELTAS, WIDTH, scale=0.02)), [room(halves(25 + k, 2, 2, WIDTH)) for k in range(2)], room(halves(27, WIDTH))
        self.written = {"hidden": room(halves(3, rows, WIDTH)), "past": room(halves(4, rows, WIDTH, scale=60).astype(np.float32)), "delta": room(halves(5, rows, DELTAS)),
                        "filtered": room(halves(6, rows, WIDTH)), "q": room(halves(7, rows, self.q)), "k": room(halves(8, rows, self.kv)), "v": room(halves(9, rows, self.kv)),
                        "seen": room(halves(10, rows, self.q)), "middle": room(halves(11, rows, self.middle))}
        self.words = self.written["words"] = room(halves(12, rows, WORDS // cards))
        self.before = {name: there.get() for name, there in self.written.items()}
        self.zeros, self.sums = {"counts": room(np.zeros(COUNTS, np.uint32))}, room.empty(np.float32, rows, 32 // cards, 32, HEAD + 2)
        for _ in range(layers):
            self.layer()
        Shared.head(self, chats * (block - 1), 1)  # without the word that is known

    def inlet(self, part: int, **behind: object) -> None:
        w = self.written
        self.put(INLET, **self.filters, **self.shape, columns=DELTAS, scale=1 / 32 if part else 1., input=w["hidden"], weight=self.filter, base=self.base[part], delta=w["delta"],
                 output=w["filtered"], **behind, **NOT_SOON)

    def outlet(self, part: int, name: str, width: int, source: str) -> None:
        w, (codes, scales) = self.written, self.weights[name]
        self.put(OUTLET, **self.mail, **self.shape, width=width, columns=WIDTH, factor=SMALL * (2 if part else 1), codes=codes, scales=scales, input=w[source], delta=w["delta"],
                 base=self.base[part], past=w["past"], weight=self.norm, hidden=w["hidden"])

    def layer(self) -> None:
        w, (codes, scales) = self.written, self.weights["split"]
        self.inlet(0, what=1, next_columns=self.q + 2 * self.kv, more_columns=self.q, kv_columns=self.kv, parts=in_a_block((self.q + 2 * self.kv) // 32),
                   next_scale=(SMALL, 0., SMALL * 2, SMALL * 3), next_codes=codes, next_scales=scales, q=w["q"], gate=None, k=w["k"], v=w["v"])
        self.put(BACK, cards=self.cards, **self.shape, **self.look, q=w["q"], k=w["k"], v=w["v"], sums=self.sums, output=w["seen"], **NOT_SOON)
        self.outlet(0, "o", self.q, "seen")
        codes, scales = self.weights["gate_up"]
        self.inlet(1, what=3, next_columns=2 * self.middle, more_columns=self.middle, parts=in_a_block(self.middle // 32), next_scale=(SMALL, SMALL * 2, 0., 0.),
                   next_codes=codes, next_scales=scales, q=w["middle"], **NOTHING)
        self.outlet(1, "down", self.middle, "middle")


class DraftSide(Side):
    """One of the cards, with the filters' mail and the drafter's weights besides."""

    def __init__(self, number: int, rank: int, cards: int, folder: Path, walks: Path | None) -> None:
        super().__init__(number, rank, cards, folder, walks)
        self.drafter = {name: (self.outer(codes), self.outer(scales)) for name, (codes, scales) in made_up(9 * cards + rank, cards).items()} | {"head": self.weights["head"]}
        self.filters = self.outer(np.zeros(mail_bytes(cards, DELTAS), np.uint8))


class DraftTrial(Trial):
    EVERYWHERE = ("hidden", "past", "delta", "filtered")

    def __init__(self, sides: list[DraftSide], befores: list[int], block: int, layers: int, gone: Room | None = None, filters_gone: Room | None = None) -> None:
        self.sides, self.rows, self.layers, self.rooms = sides, len(befores) * block, layers, [Rooms(side.card) for side in sides]
        self.ones, self.walks, self.wrong = [], [], ""
        for side, room in zip(sides, self.rooms):
            side.select()
            one = Drafter(side.engine, room, side.drafter, side.cards, befores, block, layers, side.fields(sides, gone), side.fields(sides, filters_gone, "filters", DELTAS))
            made, table, why = side.engine.list(one.launches)
            if (made.launches, made.heads, made.cards, made.several) != (len(one.launches), 0, side.cards, 2) or made.rows < self.rows:
                self.wrong = f"the walk takes {made.launches} of {len(one.launches)} launches, for {made.rows} rows on {made.cards} cards: {why}"
                return
            self.ones.append(one)
            self.walks.append(side.engine.kinds["round"].door("walk", steps=made.steps, heads=made.heads, cards=made.cards, several=made.several, rows=made.rows, list=room(table),
                                                              counts=one.zeros["counts"]))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("new", type=Path)
    parser.add_argument("--round", type=Path)
    parser.add_argument("--card", default="0")
    parser.add_argument("--cards", default="")
    parser.add_argument("--chats", default=SHAPES)
    parser.add_argument("--layers", type=int, default=5)
    parser.add_argument("--times", action="store_true")
    said = parser.parse_args()
    numbers, held, failed, name = [int(n) for n in said.card.split(",")], 0, 0, ""

    def judge(case: str, what: str) -> None:
        nonlocal held, failed
        held, failed = held + (not what), failed + bool(what)
        if what:
            print(f"FAIL  {case}: {what}", flush=True)

    for cards in map(int, (said.cards or ("2,4" if len(numbers) == 1 else str(len(numbers)))).split(",")):
        sides = [DraftSide(numbers[0], cards - 1, cards, said.new, said.round)] if len(numbers) == 1 else [DraftSide(n, k, cards, said.new, said.round) for k, n in enumerate(numbers)]
        name = sides[0].card.name
        for side in sides:
            side.select()
            for other in sides:
                if other is not side:
                    side.card("cuCtxEnablePeerAccess", other.context, 0)
        sent = np.zeros(MOST, int)
        how = f"{cards} cards" if len(numbers) > 1 else f"one card as {cards}"
        for shape in said.chats.split(","):
            chats, block = map(int, shape.split("x"))
            for befores in ([0], [45], [2500], [2041]) if chats == 1 else ([*BEFORE[:chats]],):
                case, rows = f"{how}, {chats} blocks of {block} rows after {befores[0]}", chats * block
                one = DraftTrial(sides, befores, block, said.layers)
                if one.wrong:
                    judge(case, one.wrong)
                    one.free()
                    continue
                each = np.where(np.arange(MOST) < rows, 2 * said.layers, 0)
                expected = one.go(one.alone())
                judge(f"{case}, one by one", one.judge(expected, expected))
                sent += each
                for lap, work, late in (("", one.walks, None), (", once more", one.walks, (rows + befores[0]) % cards), (", one by one behind walks", one.alone(), None), (", a last time", one.walks, None)):
                    judge(case + lap, one.judge(one.go(work, late), expected))
                    sent += each
                for side in sides:
                    side.select()
                    for which in ("mail", "filters"):
                        judge(f"{case}, card {side.rank}'s counts of the {which}", side.miscounted(sent, which))
                if said.times and befores[0] == 2500:
                    laps: dict[str, list[float]] = {"alone": [], "walk": []}
                    for lap in range(7):
                        for what, work in (("alone", one.alone()), ("walk", one.walks))[:: 1 if lap % 2 else -1]:
                            together(sides, work)
                            sent += each
                            laps[what].append(took(sides) / said.layers)
                    print(f"time  {case}: {statistics.median(laps['alone']):.1f} us a layer one by one, {statistics.median(laps['walk']):.1f} in a walk", flush=True)
                one.free()
        # One card never comes, by the first mail or by the second: every other one says so in time, and every program ends.
        sides[0].select()
        lone = len(numbers) == 1
        for which, columns in (("mail", WIDTH), ("filters", DELTAS)) if lone else (("both", 0),):
            away = sides[0].outer(np.zeros(mail_bytes(cards, columns), np.uint8)) if lone else None
            one = DraftTrial(sides, [45], 3, said.layers, away if which == "mail" else None, away if which == "filters" else None)
            gone = None if lone else cards - 1
            for side, layers in zip(sides, one.ones):
                side.select()
                layers.start()
            start = time.monotonic()
            together(sides, one.walks, gone=gone)
            seconds = time.monotonic() - start
            for side, layers in zip(sides, one.ones):
                if side.rank != gone:
                    wanted = 4 + (0 if lone else cards - 1)
                    judge(f"{how}, one of them missing in {which}", "" if side.fault() == wanted and seconds < 1 else f"card {side.rank} has fault {side.fault()} and not {wanted}, after {seconds:.2f} s")
                    judge(f"{how}, one of them missing in {which}, counts", "a count is left" if layers.zeros["counts"].get().any() else "")
                    side.box.put(np.zeros(256, np.uint8))
            one.free()

    side = sides[0]
    side.select()
    with Rooms(side.card) as room:  # where a walk ends; nothing of this is launched
        places = {name: (Place(1 << 20), Place(2 << 20)) for name in side.drafter}
        mail, filters = side.fields(sides), side.fields(sides, None, "filters", DELTAS)
        make = lambda befores, block: Drafter(side.engine, room, places, side.cards, befores, block, 2, mail, filters).launches
        one, more = make([40], 8), make([40, 60, 80], 8)

        def changed(at: int, **fields: object) -> list[tuple[int, C.Structure]]:
            kind, given = one[at]
            again = type(given).from_buffer_copy(given)
            for field, value in fields.items():
                assert hasattr(again, field)
                setattr(again, field, value)
            return [*one[:at], (kind, again), *one[at + 1:]]

        assert [kind for kind, _ in one] == [INLET, BACK, OUTLET, INLET, OUTLET] * 2 + [PLAIN]
        whole = len(one)
        cases = {
            "all of it": (one, None, whole), "from the look on": (one[1:], None, whole - 1), "from an outlet on": (one[2:], None, whole - 2), "one launch": (one[:1], None, 1),
            "no room for the look": (one, 5, 1), "room for the first alone": (one, 4, 1), "no room at all": (one, 0, 0), "24 rows": (more, None, 0), "other rows": ([*one[:4], *make([40], 7)[4:]], None, 4),
            "as many rows of two chats": ([*one[:5], *make([40, 60], 4)[5:]], None, 5), "another mail": (changed(4, mail0=one[4][1].mail0 + 4096), None, 4),
            "another mail of the filters": (changed(3, mail0=one[3][1].mail0 + 4096), None, 3), "three parts": (changed(3, parts=3), None, 3), "the target's activation": (changed(3, what=2), None, 3),
            "a share too narrow": (changed(2, width=256), None, 2), "no factor": (changed(7, factor=0.), None, 7), "no pages": (changed(6, pages=0), None, 6),
            "a kind that is not known": ([*one[:3], (99, one[3][1])], None, 3), "one of the target's": ([*one[:3], (9, one[3][1])], None, 3),
            "the head first": (one[-1:], None, 0), "another matrix than the head": (changed(10, columns=4992), None, 10), "a head in two parts": (changed(10, parts=2), None, 10)}
        for case, (launches, steps, expected) in cases.items():
            made, _, why = side.engine.list(launches, steps)
            judge(case, "" if made.launches == expected and bool(why) == (expected == 0) else f"{made.launches} launches and not {expected}, {why!r}")
    print(f"{name}: {'all held' if not failed else 'NOT all held'}, {held} cases, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
