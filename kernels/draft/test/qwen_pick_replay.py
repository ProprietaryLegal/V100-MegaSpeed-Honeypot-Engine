# SPDX-License-Identifier: Apache-2.0
"""Replay the saved seven-mask blocks on four cards, without pre-seeding mail.

qwen_pick_replay.py LIBS PACKS PLANES REPLAY...
PLANES contains the bind output from QWEN4_SCREEN_OUT. Each NPZ supplies x
[tokens, 7, 2048], uint32 dice [tokens, 8] and reference propose replies
[tokens, 23], one per possible anchor. Use half_rows on the test card for
the 16 S6o2 scores and the projection, then sized_edges and propose. The
same half_rows launch can round differently on different architectures.
"""
import ctypes as C
from pathlib import Path
import sys

import numpy as np

from qwen_pick import Card, Room, Kind, H, N, PAGE, ODDS, quarter


class Rank:
    def __init__(self, index: int, libs: Path, packs: Path, planes: Path) -> None:
        self.card = c = Card(index)
        self.context = C.c_void_p()
        c("cuCtxGetCurrent", C.byref(self.context))
        self.lib = Kind(c, libs, "draft")
        self.index = index
        self.post = Room(c, np.zeros(3, PAGE))
        self.state = Room(c, np.zeros(64, "u4"))
        self.work = Room(c, np.zeros(1088, "u4"))
        self.fields = {k: Room(c, a) for k, a in quarter(packs, planes, index).items()}
        self.fields.update(state=self.state, work=self.work, sheets=Room(c, np.zeros(2, "i4")))
        self.turn = 0
        print("rank", index, c.name, flush=True)

    def select(self) -> None:
        self.card("cuCtxSetCurrent", self.context)

    def links(self, group: list["Rank"]) -> None:
        self.select()
        for peer in group:
            if peer is not self:
                self.card("cuCtxEnablePeerAccess", peer.context, 0)
            self.fields[f"post{peer.index}"] = peer.post

    def load(self, x: np.ndarray, dice: np.ndarray, start: np.ndarray) -> None:
        self.select()
        self.x, self.dice, self.answers = [Room(self.card, a) for a in (x, dice, start)]

    def step(self, first: int, n: int) -> None:
        self.select()
        self.lib.door("qwen_pick", rank=self.index, chats=n, steps=7, slots=n,
                      which=tuple(range(n))+(0,)*(N-n), guessed=(0,)*N, stride=4, anchor=0, extra=0,
                      pitch=32, dice=0, answered=144, input=self.x.at + first*8*H*2,
                      letters=self.dice.at + first*32, answers=self.answers.at + first*144,
                      **ODDS, **self.fields)()
        self.turn += 1

    def read(self) -> np.ndarray:
        self.select()
        self.card.wait()
        assert not self.state.get().any(), (self.index, self.state.get()[:4])
        work = self.work.get()
        assert work[0] == self.turn % 3 and not work[1:].any()
        self.post.get()
        answers = self.answers.get()
        for room in (self.x, self.dice, self.answers):
            room.free()
        return answers


def judge(results: list[np.ndarray], start: np.ndarray, wanted: np.ndarray) -> None:
    assert len(results) == 4
    for other in results[1:]:
        np.testing.assert_array_equal(other, results[0])
    ans = results[0]
    np.testing.assert_array_equal(ans[:, :8], start[:, :8])
    assert (ans[:, 31] == -1).all() and not ans[:, 32:].any()
    proposed = ans[:, 8:31]
    p, q = proposed[:, 16:].view("f4"), wanted[:, 16:].view("f4")
    assert np.isfinite(p).all() and (p[:, :-1] >= p[:, 1:]).all() and p.min() >= 0 and p.max() <= 1
    np.testing.assert_array_equal(proposed, wanted)
    print(len(p), "anchors,", 7 * len(p), "words, maximum chance error", np.max(np.abs(p - q)), flush=True)


def run(libs: Path, packs: Path, planes: Path, *files: Path) -> None:
    if not files:
        raise ValueError("supply a replay with masks, draw letters and reference replies")
    ranks = [Rank(r, libs, packs, planes) for r in range(4)]
    for rank in ranks:
        rank.links(ranks)
    for path in files:
        with np.load(path) as tape:
            y, dice, masks = tape["answers"], tape["dice"], tape["x"]
        n = len(y)
        assert n and dice.shape == (n, 8) and dice.dtype == np.uint32
        assert y.shape == (n, 23) and y.dtype == np.int32
        assert masks.shape == (n, 7, H) and masks.dtype == np.float16
        x = np.full((n, 8, H), np.nan, "f2")
        x[:, 1:] = masks
        start = np.full((n, 36), -1, "i4")
        start[:, 0] = y[:, 1]
        for rank in ranks:
            rank.load(x, dice, start)
        first = 0
        while first < n:
            size = min(1 + ranks[0].turn % 2, n - first)
            for rank in ranks:
                rank.step(first, size)
            first += size
        judge([r.read() for r in ranks], start, y)
    print("PASS", ranks[0].turn, "launches per rank")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
