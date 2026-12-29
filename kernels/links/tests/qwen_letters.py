# SPDX-License-Identifier: Apache-2.0
"""For the tests of a Qwen4 round's launches: what the four cards tell each other (links/qwen_letters.cuh), the mixer in FP64, and one rank's
memory beside the others' posts. One card plays the ranks one after the other; what the others would tell it is there before it starts."""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
from card import Card, Room

CARDS, ROWS, HIDDEN, STREAMS, INNER = 4, 8, 2048, 4, 256
HALF, FLOAT = np.float16, np.float32
LETTER = np.dtype([("sums", HALF, (ROWS, HIDDEN)), ("hidden", HALF, (ROWS, HIDDEN // CARDS)), ("inner", HALF, (ROWS, INNER // CARDS)), ("gains", FLOAT, ROWS),
                   ("spare", np.uint32, 56)])
POST = np.dtype([("page", np.uint32), ("through", np.uint32), ("ready", np.uint32), ("spare", np.uint32, 61), ("pages", LETTER, (3, CARDS))])
WORK = np.dtype([("between", np.uint32, ROWS * 4 * (64 * 16 + 64 * 2)), ("size", FLOAT, (3, ROWS, STREAMS))])
assert POST.itemsize == 507136 and WORK.itemsize == 147840
Said = dict[str, np.ndarray]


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


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def quarters(a: np.ndarray) -> np.ndarray:
    return np.stack(np.split(a, CARDS, 1))


def mixed(wide: np.ndarray, gains: np.ndarray, total: np.ndarray, w: dict[str, np.ndarray]) -> Said:
    """The mixer in FP64."""
    f = {k: v.astype(np.float64) for k, v in w.items()}
    wide = wide.astype(np.float64) + gains.astype(np.float64)[..., None] * total[:, None]
    x = wide / np.sqrt((wide**2).mean(-1, keepdims=True) + 1e-6)
    x = x.reshape(ROWS, -1) * (1 + f["norm"].reshape(-1))
    inner = .25 * (x @ f["down"].T)
    inner = inner * sigmoid(inner)
    mask = sigmoid(inner @ f["up"].T)
    return {"wide": wide, "inner": inner, "gain": x @ f["block"].T, "hidden": .25 * (mask * x).reshape(ROWS, STREAMS, HIDDEN).sum(1)}


def told(of: Said) -> Said:
    """What the four cards would say if they had it as FP64 has it."""
    return {"inner": quarters(of["inner"]).astype(HALF), "gains": of["gain"].T.astype(FLOAT), "hidden": quarters(of["hidden"]).astype(HALF)}


class Rank:
    def __init__(self, card: Card, rank: int, wide: np.ndarray, gains: np.ndarray, rows_are: str = "hidden") -> None:
        """`rows_are`: what the launch calls the rows that the mixer gives."""
        self.card, self.rank, self.rows_are = card, rank, rows_are
        self.start = {"wide": wide, "gains": gains, rows_are: np.full((ROWS, HIDDEN), 7, HALF)}
        self.has = {k: Room(card, v) for k, v in self.start.items()}
        self.state = Room(card, np.zeros(256, np.uint8))
        self.work = Room(card, np.zeros(WORK.itemsize // 4, np.uint32))
        self.posts = [Room(card, np.zeros(POST.itemsize, np.uint8)) for _ in range(CARDS)]

    def names(self) -> dict[str, Room]:
        return {f"post{k}": p for k, p in enumerate(self.posts)}

    def go(self, door: Callable[[], None], rows: int, page: int, others: Said, own: bool = False) -> Said:
        """Runs a launch that ends with a mixer. `others`: what the cards say; without "sums" nothing is added to the streams. `own`: this
        rank's sums come out of the launch itself."""
        keys = ("inner", "gains", "hidden") + (("sums",) if own else ())
        for k, v in self.start.items():
            self.has[k].put(v)
        mine = np.zeros(1, POST)
        mine["page"] = page
        for k in range(CARDS):
            there = mine["pages"][0, page, k]
            for key, value in others.items():
                if k != self.rank or (key == "sums" and not own):
                    there[key][:rows] = shown(value[k, :rows])
        mine["pages"][0, (page + 2) % 3]["inner"][:] = 3  # what the turn before may have left
        for k, post in enumerate(self.posts):
            post.put((mine if k == self.rank else np.zeros(1, POST)).view(np.uint8))
        old = np.zeros(1, WORK)
        old["size"][0, (page + 2) % 3] = 3
        self.work.put(old.view(np.uint32))
        door()
        self.card.wait()
        assert not self.state.get().any(), "a fault"
        posts = [p.get().view(POST)[0] for p in self.posts]
        head = posts[self.rank]
        assert head["page"] == (page + 1) % 3 and not head["through"] and not head["ready"], "the counts"
        said = {k: posts[(self.rank + 1) % CARDS]["pages"][page, self.rank][k][:rows].copy() for k in keys}
        for k, post in enumerate(posts):
            here = post["pages"][page]
            for key in keys:
                got = here[self.rank][key][:rows]
                read = k == self.rank and key != "inner"  # and made 0 again; the narrow side's turn comes with the next page
                assert same(got, np.zeros_like(got) if read else said[key]), f"rank {self.rank}: post {k} differs in {key}"
                got[:] = 0
            if k == self.rank:
                here["inner"][:] = 0
            assert not post["pages"].view(np.uint8).any(), "a word where none belongs"
        work = self.work.get().view(WORK)[0]
        assert not work["between"].any() and work["size"][page][:rows].all(), "the parts were left behind"
        work["size"][page] = 0
        assert not work["size"].any(), "a stream's size was left behind"
        return {**said, **{{self.rows_are: "all", "gains": "next"}.get(k, k): v.get()[:rows] for k, v in self.has.items()}}


def alike(said: list[Said]) -> None:
    assert all(same(s[k], said[0][k]) for s in said for k in ("wide", "all", "next")), "the four cards do not have the same"
