# SPDX-License-Identifier: Apache-2.0
"""The multiplies of a round with the bases of their matrix, from which they tell its scales (docs/formats.md, "Bases"), beside the same ones without, which read them: the same bytes.

  bases.py NEW [--card N] [--rows 1,5,8,9,16,17,24,25,32,33] [--layers 17,24,32] [--cards 1,2,4] [--times]

NEW holds libhoneypot_<kind>.so. First every matrix of a layer and the head, each by itself; that needs the kind multiply alone. Then whole layers, for as many rows as --layers says, one
launch after the other, on one card and on one card that plays two or four; "" leaves them out. Rounds of up to sixteen rows walk: walk.py, walk_shared.py and walk_draft.py have the same for
them. The programs that read the scales are the expected side: beside.py says whether they are right. --times adds how long both take, by turns. Ends with 0 if every case held, 1 if one did
not."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from beside import HALF, SHAPES, WIDTH, Pieces, Rooms, Shape, halves, told
from card import Card, Gate, Kind
from walk import SILU, SPLIT, Engine, Layers, made_up, shapes_of, spread
from walk_shared import Shared, Side

HEAD = Shape("head", WIDTH, [202240], False, 1)


class More(Shared):
    """A layer on one of several cards, for more rows than a walk takes: what stands behind an exchange is a program of its own, as in crates/muse/src/mesh.rs."""

    def __init__(self, engine: Engine, room: Rooms, weights: dict[str, object], cards: int, rows: int, *others: object, **more: object) -> None:
        self.more = room.empty(np.float32, 12 * WIDTH, -(-rows // 8) * 8)
        super().__init__(engine, room, weights, cards, rows, *others, **more)

    def exchange(self, name: str, width: int, source: str, on: int, row: int, gemma: bool, behind: dict[str, object], soon: str | None) -> None:
        super().exchange(name, width, source, on, row, gemma, {}, soon)
        if behind:
            also = ("q",) if behind["what"] == 2 else ("q", "gate", "k", "v")
            to = {"output": behind["q"]} if behind["what"] == 2 else {"kv_columns": behind["kv_columns"]} | {name: behind[name] for name in also}
            self.put(SILU if behind["what"] == 2 else SPLIT, rows=on, width=WIDTH, columns=behind["more_columns"], scale=behind["next_scale"][:2 if behind["what"] == 2 else 4],
                     input=self.part("hidden", row), codes=behind["next_codes"], scales=behind["next_scales"], parts=behind["parts"], sums=self.more, met=self.zeros["met"], **to)


def layers(number: int, folder: Path, some_cards: list[int], many: list[int], times: bool) -> tuple[int, int]:
    """Whole layers, one launch after the other: how many cases held, and how many did not."""
    held, failed, count = 0, 0, 5
    for cards in some_cards:
        side = Side(number, cards - 1, cards, folder, None)
        for rows in many:
            with Rooms(side.card) as room:
                case, given = f"layers of {rows} rows, one card{f' as {cards}' if cards > 1 else ''}", (side.engine, room, side.weights, cards, rows, 2500, count)
                chats = "+".join(str(min(8, rows - row)) for row in range(0, rows, 8))  # one alone has no more than eight
                one = More(*given, side.fields([side]), chats=chats) if cards > 1 else Layers(*given, chats=chats)
                sides = {"scales": one.launches, "bases": side.engine.with_bases(one.launches)}

                def go(which: str) -> None:
                    for kind, what in sides[which]:
                        side.engine.launch(kind, what)

                found = {}
                for which in sides:
                    one.start(), go(which), side.card.wait()
                    found[which] = one.end()
                what = one.judge(found["bases"], found["scales"]) + (f", fault {fault}" if (fault := side.fault()) else "")
                held, failed = held + (not what), failed + bool(what)
                if what:
                    print(f"FAIL  {case}: {what}", flush=True)
                elif times:
                    laps: dict[str, list[float]] = {which: [] for which in sides}
                    for lap in range(9):
                        for which in list(sides)[:: 1 if lap % 2 else -1]:
                            laps[which].append(side.card.microseconds(lambda: go(which), 4) / count)
                    print(f"time  {case}: with scales {spread(laps['scales'])} us a layer, with bases {spread(laps['bases'])}", flush=True)
        side.outer.__exit__()
    return held, failed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("new", type=Path)
    parser.add_argument("--card", type=int, default=0)
    parser.add_argument("--rows", default="1,5,8,9,16,17,24,25,32,33")
    parser.add_argument("--layers", default="17,24,32")
    parser.add_argument("--cards", default="1,2,4")
    parser.add_argument("--times", action="store_true")
    said = parser.parse_args()
    numbers = lambda words: [int(word) for word in words.split(",") if word]
    card, held, failed = Card(said.card), 0, 0
    kind, gate = Kind(card, said.new, "multiply"), Gate(card)
    for shape in [*SHAPES, HEAD]:
        planes = told(shape.columns + shape.width, shape.columns, shape.width)
        with Rooms(card) as outer:
            codes, scales, bases = map(outer, planes)
            for rows in numbers(said.rows):
                for number in dict.fromkeys((shape.pieces, *(() if shape is HEAD else (8, 4, 1)))):
                    with Rooms(card) as room:
                        source, pieces, case = room(halves(rows, rows, shape.width)), Pieces(room, shape, rows, number), f"{shape.name} in {number} pieces, {rows} rows"
                        to = {given: [room.empty(HALF, rows, columns) for columns in shape.outputs] for given in (None, bases)}
                        doors = {}
                        for given, places in to.items():
                            name, fields = shape.fields(codes, scales, source.at, [place.at for place in places])
                            doors[given] = kind.door(name, rows=rows, bases=given, **fields, **pieces.fields)
                        doors[None](), card.wait()
                        what = "" if gate.lets(doors[bases]) else "a launch waited for the card"
                        old, new = (np.concatenate([place.get() for place in places], axis=1).view(np.uint16) for places in to.values())
                        if (wrong := int((old != new).sum())) or old.min() == old.max() or pieces.met.get().any():
                            what = f"{wrong} of {old.size} numbers are other ones"
                        held, failed = held + (not what), failed + bool(what)
                        if what:
                            print(f"FAIL  {case}: {what}", flush=True)
                        elif said.times and number == shape.pieces:
                            laps: dict[object, list[float]] = {None: [], bases: []}
                            for lap in range(9):
                                for given in (None, bases) if lap % 2 else (bases, None):
                                    laps[given].append(card.microseconds(doors[given], 20))
                            print(f"time  {case}: with scales {spread(laps[None])} us, with bases {spread(laps[bases])}", flush=True)
    also = layers(said.card, said.new, numbers(said.cards) if said.layers else [], numbers(said.layers), said.times)
    held, failed = held + also[0], failed + also[1]
    print(f"{card.name}: {'all held' if not failed else 'NOT all held'}, {held} cases, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
