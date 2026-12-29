# SPDX-License-Identifier: Apache-2.0
"""attend.py OURS [OLD DATA] [--times]: an indexed layer's attention in one launch beside the three launches whose place it takes: every byte of
the result, of the keys it keeps and of the coefficients it makes on the way, for six rows to one. What it finds empty it leaves empty.

OURS holds libhoneypot_attention.so. The three have their own tests beside the twelve-card build's programs (latent.py, streams.py). The inputs
are drawn. --times: by turns, only on a V100."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).parents[2] / "test"), str(Path(__file__).parents[2] / "experts" / "test")]
from card import Card, Room  # noqa: E402
from six import HALF, laps, same  # noqa: E402
from streams import Reading  # noqa: E402

ROWS, HEADS, SEEN, MID, HIDDEN = 6, 16, 8192, 2048, 5120
EMPTY = 0xFFFF


def planes(card: Card, rng: np.random.Generator) -> dict[str, Room]:
    """Five-bit weights of the two halves of the heads, then of the second product: any code, steps and offsets as the model has them."""
    made = {}
    for i, (columns, inputs) in enumerate(((1024, 4096), (1024, 4096), (HIDDEN, MID))):
        step = rng.uniform(5e-4, 4e-2, (columns, inputs // 32))
        made[f"codes{i}"], made[f"high{i}"] = (rng.integers(0, 256, (columns, inputs // d), np.uint8) for d in (2, 8))
        made[f"scale{i}"] = np.stack((step, -15.5 * step * rng.uniform(0.9, 1.1, step.shape)), -1).astype(HALF)
    return {name: Room(card, content) for name, content in made.items()}


class Attention:
    def __init__(self, card: Card, ours: Path) -> None:
        self.card, self.reading = card, Reading(card, ours)
        rng, self.weights, self.rooms = np.random.default_rng(12), planes(card, np.random.default_rng(1)), self.reading.rooms
        self.query = self.rooms["query"].get()
        self.mid, self.result = Room(card, np.zeros((ROWS, MID), HALF)), Room(card, np.zeros((ROWS, HIDDEN), HALF))
        self.empty = {"seen": np.full((ROWS, SEEN), EMPTY, np.uint16), "mid": np.full((ROWS, MID), EMPTY, np.uint16), "laid": np.zeros(1, np.uint32)}
        self.places = {name: Room(card, content) for name, content in self.empty.items()}
        self.empty |= {name: self.rooms[name].get() for name in ("scores", "taken")}
        half = np.zeros(1976832, np.uint8)
        half[: 24 * 4 * HIDDEN * 4] = rng.normal(0, 0.01, 24 * 4 * HIDDEN).astype(np.float32).view(np.uint8)
        half[24 * 4 * HIDDEN * 4 :][:512] = rng.normal(0, 1, 128).astype(np.float32).view(np.uint8)
        self.half, self.sums = Room(card, half), Room(card, rng.uniform(0, 1, (ROWS, 80, 32)).astype(np.float32))
        self.pre, self.mix = Room(card, np.zeros((ROWS, 4), np.float32)), Room(card, np.zeros((ROWS, 20), np.float32))

    def three(self, late: int):  # noqa: ANN201
        door, w = self.reading.kind.door, self.weights
        steps = [self.reading.launch("latent_mixed", self.late(late)),
                 door("latent_groups", hidden=self.rooms["output"], output=self.mid, **{n: w[n] for n in w if n[-1] in "01"}),
                 door("latent_back", hidden=self.mid, output=self.result, **{f"{n}0": w[f"{n}2"] for n in ("codes", "high", "scale")})]
        return lambda: [step() for step in steps]

    def one(self, late: int):  # noqa: ANN201
        given = self.rooms | self.reading.numbers | self.weights | self.places | self.late(late) | {"output": self.result}
        return self.reading.kind.door("latent_attend", **given)

    def late(self, rows: int) -> dict[str, object]:
        return {"late": rows, "sums": self.sums, "half": self.half, "pre": self.pre, "mix": self.mix} if rows else self.reading.ALONE

    def run(self, launch, query: np.ndarray, rows: int = ROWS, first: int = 3994) -> dict[str, np.ndarray]:  # noqa: ANN001
        put = self.rooms
        put["query"].put(query), put["ring"].put(self.reading.ring), put["status"].put(np.zeros(1, np.uint32))
        put["valid"].put((np.arange(ROWS) < rows).astype(np.uint8)), put["positions"].put(np.arange(first, first + ROWS, dtype=np.int64))
        for room in (self.result, self.pre, self.mix):
            room.put(np.full(room.shape, 77, room.kind))
        launch()
        self.card.wait()
        return {"status": put["status"].get(), "result": self.result.get(), "ring": put["ring"].get(), "made": put["made"].get(), "pre": self.pre.get(), "mix": self.mix.get()}

    def both(self, what: str, query: np.ndarray, rows: int = ROWS, late: int = 0, first: int = 3994) -> dict[str, np.ndarray]:
        want, got = self.run(self.three(late), query, rows, first), self.run(self.one(late), query, rows, first)
        for name, content in self.empty.items():
            same(f"{what}: {name} is not left as it was found", (self.places | self.rooms)[name].get(), content)
        for name in want:
            same(f"{what}: {name}", got[name], want[name])
        return got


def main() -> None:
    card = Card(0)
    print(card.name)
    whole = Attention(card, Path(sys.argv[1]))
    rng = np.random.default_rng(5)
    for turn in range(3):
        query = rng.normal(0, 1, whole.query.shape).astype(HALF)
        got = whole.both(f"draw {turn}", query)
        assert not got["status"].any() and np.isfinite(got["result"]).all() and got["result"].std() > 0.1 and (got["pre"] == 77).all(), "nothing was compared"
    for rows in range(ROWS, 0, -1):
        got = whole.both(f"{rows} rows with their coefficients", whole.query, rows, rows)
        there = [np.isfinite(got[n][:rows]).all() and (got[n][:rows] != 77).all() and (got[n][rows:] == 77).all() for n in ("pre", "mix")]
        assert not got["status"].any() and all(there), "the coefficients are not those of these rows"
    # A row that is no number ends as the three launches end it, and nobody else feels it. A NaN is a number that has come.
    good, spoiled = whole.both("as drawn", whole.query), whole.query.copy()
    spoiled[2, 3, 100], spoiled[4] = np.nan, np.nan
    got = whole.both("two rows that are no numbers", spoiled)
    assert not got["status"].any() and np.isnan(got["result"][[2, 4]]).all(), "a row was to be spoiled"
    others = [0, 1, 3, 5]
    same("rows beside one that is no number", got["result"][others], good["result"][others])
    # A position that cannot be: both say so, and both end.
    got = whole.both("a wrong position", whole.query, first=-1)
    assert got["status"][0] == 14, got["status"]
    print("PASS  the attention in one launch: every byte of the three, six rows to one, with the coefficients and without")
    if "--times" in sys.argv:
        for late in (0, ROWS):
            laps(card, f"the attention in one launch, coefficients for {late} rows", whole.three(late), whole.one(late))
    print("ALL HELD")


if __name__ == "__main__":
    main()
