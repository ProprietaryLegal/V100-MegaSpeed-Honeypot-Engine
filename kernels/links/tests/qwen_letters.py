# SPDX-License-Identifier: Apache-2.0
"""For the tests of a Qwen4 round's launches: what the four cards tell each other (links/qwen_letters.cuh), the mixer in FP64, and one rank's
memory beside the others' posts. One card plays the ranks one after the other; what the others would tell it is there before it starts."""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
from card import Card, Room

CARDS, ROWS, MOST, HIDDEN, STREAMS, INNER = 4, 8, 16, 2048, 4, 256  # MOST: rows of a launch, ROWS of a tile
HALF, FLOAT = np.float16, np.float32
PARTS = 64  # the sums and the rows lie part by part, each part for all rows of a launch
LETTER = np.dtype([("sums", HALF, (PARTS, MOST, HIDDEN // PARTS)), ("hidden", HALF, (PARTS, MOST, HIDDEN // CARDS // PARTS)), ("inner", HALF, (MOST, INNER // CARDS)), ("gains", FLOAT, MOST),
                   ("spare", np.uint32, 48)])
POST = np.dtype([("page", np.uint32), ("spare", np.uint32, 63), ("pages", LETTER, (3, CARDS))])
WORK = np.dtype([("between", np.uint32, (2, MOST * 4 * (64 * 16 + 64 * 2))), ("size", FLOAT, (3, MOST, STREAMS)), ("ready", np.uint32, 3), ("spare", np.uint32, 13)])
assert POST.itemsize == 1010944 and WORK.itemsize == 590656
Said = dict[str, np.ndarray]


def by_rows(letter: np.ndarray, key: str, rows: int) -> np.ndarray:
    """What a letter has under this name for the first rows, one behind the other: not a copy."""
    return np.moveaxis(letter[key], 1, 0)[:rows] if key in ("sums", "hidden") else letter[key][:rows]


def shown(a: np.ndarray) -> np.ndarray:
    """As a sender writes it: no pair of halves, and no FP32, is all zeros."""
    words = np.ascontiguousarray(a).view(np.uint32).copy()
    words[words == 0] = 0x80008000 if a.dtype == HALF else 0x80000000
    return words.view(a.dtype)


def same(a: np.ndarray, b: np.ndarray) -> bool:
    return np.array_equal(np.ascontiguousarray(a).view(np.uint8), np.ascontiguousarray(b).view(np.uint8))


def errors(got: np.ndarray, want: np.ndarray) -> tuple[float, float]:
    """The root of the mean square of what is off, as a part of the whole, and the largest."""
    off = got.astype(np.float64) - want
    return float(np.sqrt((off**2).mean() / (want**2).mean())), float(np.abs(off).max())


def rounded(want: np.ndarray) -> float:
    """The most that a result in halves may be off: one and a half times what rounding the right one costs. A launch rounds once at its end and once
    or twice before, where a sum or a row goes into the tensor cores."""
    return 1.5 * errors(want.astype(HALF), want)[0]


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def quarters(a: np.ndarray) -> np.ndarray:
    return np.stack(np.split(a, CARDS, 1))


def mixed(wide: np.ndarray, gains: np.ndarray, total: np.ndarray, w: dict[str, np.ndarray]) -> Said:
    """The mixer in FP64."""
    f = {k: v.astype(np.float64) for k, v in w.items()}
    wide = wide.astype(np.float64) + gains.astype(np.float64)[..., None] * total[:, None]
    x = wide / np.sqrt((wide**2).mean(-1, keepdims=True) + 1e-6)
    x = x.reshape(len(x), -1) * (1 + f["norm"].reshape(-1))
    inner = .25 * (x @ f["down"].T)
    inner = inner * sigmoid(inner)
    mask = sigmoid(inner @ f["up"].T)
    return {"wide": wide, "inner": inner, "gain": x @ f["block"].T, "hidden": .25 * (mask * x).reshape(-1, STREAMS, HIDDEN).sum(1)}


def told(of: Said) -> Said:
    """What the four cards would say if they had it as FP64 has it."""
    return {"inner": quarters(of["inner"]).astype(HALF), "gains": of["gain"].T.astype(FLOAT), "hidden": quarters(of["hidden"]).astype(HALF)}


class Rank:
    def __init__(self, card: Card, rank: int, wide: np.ndarray, gains: np.ndarray, rows_are: str = "hidden") -> None:
        """`rows_are`: what the launch calls the rows that the mixer gives."""
        self.card, self.rank, self.rows_are = card, rank, rows_are
        self.start = {"wide": wide, "gains": gains, rows_are: np.full((len(wide), HIDDEN), 7, HALF)}
        self.has = {k: Room(card, np.zeros((MOST, *v.shape[1:]), v.dtype)) for k, v in self.start.items()}
        self.state = Room(card, np.zeros(256, np.uint8))
        self.work = Room(card, np.zeros(WORK.itemsize // 4, np.uint32))
        self.posts = [Room(card, np.zeros(POST.itemsize, np.uint8)) for _ in range(CARDS)]

    def names(self) -> dict[str, Room]:
        return {f"post{k}": p for k, p in enumerate(self.posts)}

    def afresh(self) -> None:
        """The streams, gains and rows as they were before the first launch."""
        for k, v in self.start.items():
            self.has[k].put(np.concatenate([v, np.full((MOST - len(v), *v.shape[1:]), 5, v.dtype)]))

    def go(self, door: Callable[[], None], rows: int, page: int, others: Said, own: bool = False, trial: bool = False) -> Said:
        """Runs a launch that ends with a mixer. `others`: what the cards say; without "sums" nothing is added to the streams. `own`: this
        rank's sums come out of the launch itself. `trial`: a launch whose end does not count: it may have waited for something in vain."""
        keys = ("inner", "gains", "hidden") + (("sums",) if own else ())
        self.afresh()
        mine = np.zeros(1, POST)
        mine["page"] = page
        for k in range(CARDS):
            there = mine["pages"][0, page, k]
            for key, value in others.items():
                if k != self.rank or (key == "sums" and not own):
                    place = by_rows(there, key, rows)
                    place[:] = shown(value[k, :rows]).reshape(place.shape)
        mine["pages"][0, (page + 2) % 3]["inner"][:] = 3  # what the turn before may have left
        for k, post in enumerate(self.posts):
            post.put((mine if k == self.rank else np.zeros(1, POST)).view(np.uint8))
        old = np.zeros(1, WORK)
        old["size"][0, (page + 2) % 3] = 3
        self.work.put(old.view(np.uint32))
        door()
        self.card.wait()
        if trial:
            self.state.put(np.zeros(256, np.uint8))
            return {}
        assert not self.state.get().any(), "a fault"
        posts = [p.get().view(POST)[0] for p in self.posts]
        head = posts[self.rank]
        assert head["page"] == (page + 1) % 3 and not head["spare"].any(), "the counts"
        said = {k: by_rows(posts[(self.rank + 1) % CARDS]["pages"][page, self.rank], k, rows).copy() for k in keys}
        for k, post in enumerate(posts):
            here = post["pages"][page]
            for key in keys:
                got = by_rows(here[self.rank], key, rows)
                read = k == self.rank and key != "inner"  # and made 0 again; the narrow side's turn comes with the next page
                assert same(got, np.zeros_like(got) if read else said[key]), f"rank {self.rank}: post {k} differs in {key}"
                got[:] = 0
            if k == self.rank:
                here["inner"][:] = 0
            assert not post["pages"].view(np.uint8).any(), "a word where none belongs"
        work = self.work.get().view(WORK)[0]
        assert not work["between"].any() and not work["ready"].any() and not work["spare"].any() and work["size"][page][:rows].all(), "the parts were left behind"
        work["size"][page] = 0
        assert not work["size"].any(), "a stream's size was left behind"
        said = {k: v.reshape(rows, -1) if v.ndim > 1 else v for k, v in said.items()}
        return {**said, **{{self.rows_are: "all", "gains": "next"}.get(k, k): v.get()[:rows] for k, v in self.has.items()}}


def alike(said: list[Said]) -> None:
    assert all(same(s[k], said[0][k]) for s in said for k in ("wide", "all", "next")), "the four cards do not have the same"
