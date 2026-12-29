# SPDX-License-Identifier: Apache-2.0
"""Run Muse's sharded head through the actual draw doors, then check whole rows on the CPU."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from features import HALF, WIDTH, WORDS, Kind, Rank, exchange, open_group, same

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "draw"))
from reference import Dice, distribution, draw

ROWS = 8


class Head:
    def __init__(self, r: Rank, folder: Path, inputs: np.ndarray) -> None:
        r.select()
        self.draw = Kind(r.card, folder, "draw")
        head = Kind(r.card, folder, "head")
        self.shape = dict(rows=ROWS, columns=r.entries)
        self.scores = r.room(np.full((ROWS, r.entries), np.nan, HALF))
        self.local = r.room(np.full(ROWS, -1, np.int32))
        self.winner = r.room(np.full(ROWS, -1, np.int32))
        self.keys = r.room(np.zeros((ROWS, (r.entries + 4095) // 4096, 64), np.uint64))
        self.tiles = r.room(np.zeros((r.count, *self.keys.shape), np.uint64))
        self.all = r.room(np.zeros((r.count, *self.scores.shape), HALF))
        weights = "lm_head.weight"
        scale = r.tensors[weights]["global_scale"] * r.output
        r.mul.door("plain", **self.shape, width=WIDTH, parts=1, sums=None, met=None, scale=scale, input=r.room(inputs),
                   codes=r.room(r.load(weights, np.dtype("u1"))), output=self.scores,
                   scales=r.room(r.load(weights + "_scale", np.dtype("u1"))))()
        first = r.rank * r.entries
        head.door("capped", **self.shape, words=min(WORDS-first, r.entries), cap=r.cap, scores=self.scores,
                  best=self.local, found=r.room(np.zeros(160, np.uint64)))()
        self.draw.door("tiles", **self.shape, first=first, words=WORDS, scores=self.scores, best=self.keys)()
        r.card.wait()

    def sample(self, r: Rank, scores: np.ndarray, k: int) -> None:
        r.select()
        dice = [Dice(k=k, p=1., place=70+i) for i in range(ROWS)]
        wanted = np.array([draw(x, d) for x, d in zip(scores, dice, strict=True)], np.int32)
        words = r.room(np.full(ROWS, -2, np.int32))
        settings = np.frombuffer(b"".join(d.packed() for d in dice), dtype="<u4")
        params = dict(**self.shape, words=WORDS, parts=r.count, dice=r.room(settings), drawn=words)
        if k:
            self.draw.door("choose", **params, best=self.tiles)()
        else:
            self.draw.door("pick", **params, scores=self.all)()
            requests = r.room(np.array([(i, 5, 1) for i in range(ROWS)], np.uint32))
            logs = r.room(np.zeros((ROWS, 21, 2), np.uint32))
            self.draw.door("logprobs", **params, scores=self.all, count=ROWS, requests=requests, logs=logs)()
        r.card.wait()
        same(f"sample k={k}", words.get(), wanted)
        if not k:
            for row, x, d, word in zip(logs.get(), scores, dice, wanted, strict=True):
                ids, values = distribution(x, d, full=True)
                np.testing.assert_array_equal(row[:6, 0], np.r_[word, ids[:5]])
                np.testing.assert_allclose(row[:6, 1].view(np.float32), np.r_[values[ids == word], values[:5]],
                                           rtol=2e-7, atol=1e-7)


def main(folder: Path, pack: Path) -> None:
    ranks = open_group(folder, pack)
    # Probe the real head with eight different, replicated 6656-element vectors.
    inputs = np.stack([ranks[0].load(f"layers.{i}.input_layernorm.weight", HALF) for i in range(ROWS)])
    heads = [Head(r, folder, inputs) for r in ranks]
    pairs = list(zip(ranks, heads, strict=True))
    parts = []
    for r, h in pairs:
        r.select()
        parts.append(h.scores.get())
    scores = np.concatenate(parts, axis=1)[:, :WORDS]
    assert np.isfinite(scores).all() and scores.any()
    greedy = scores.argmax(axis=1).astype(np.int32)
    exchange(ranks, [r.links.door("best", **r.fields, **h.shape, words=WORDS, local=h.local,
                                  scores=h.scores, best=h.winner) for r, h in pairs])
    exchange(ranks, [r.links.door("tiles", **r.fields, **h.shape, input=h.keys, output=h.tiles) for r, h in pairs])
    exchange(ranks, [r.links.door("scores", **r.fields, **h.shape, input=h.scores, output=h.all) for r, h in pairs])
    for r, h in pairs:
        r.select()
        same("global winner", h.winner.get(), greedy)
        same("whole vocabulary", h.all.get(), np.stack(parts))
        for k in (64, 0):
            h.sample(r, scores, k)
        r.release()
    print(f"TP{len(ranks)} head, greedy, top 64, unlimited draw and log probabilities match whole-row CPU results")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
