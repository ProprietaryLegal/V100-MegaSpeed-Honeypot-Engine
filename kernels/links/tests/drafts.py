# SPDX-License-Identifier: Apache-2.0
"""Compare the distributed draft with the one-card doors, including cross-rank ties."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

from features import HALF, WORDS, Kind, Rank, exchange, open_group, same

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "draft/test"))
from guesses import Dice, Odds, check


def product(ranks: list[Rank], folder: Path, rows: int) -> None:
    """Gate and up of a share, divided by 256, against the same worked out here: BF16 after every step, ties to even."""
    rng = np.random.default_rng(rows)
    gate, up = (rng.normal(size=(rows, 19968)).astype(HALF) for _ in range(2))
    gate[:, ::13], up[:, ::13] = 100, 100  # 10 million: only just held
    bf = lambda x: ((x.astype(np.float32).view(np.uint32) + 32767 + ((x.astype(np.float32).view(np.uint32) >> 16) & 1)) & 0xffff0000).astype(np.uint32).view(np.float32)
    g, u = bf(gate.astype(np.float32) * 32), bf(up.astype(np.float32) * 32)
    exact = bf(g.astype(np.float64) / (1 + np.exp(-g.astype(np.float64)))).astype(np.float64) * u / 256
    for r in ranks:
        r.select()
        sl = slice(r.rank * 19968 // r.count, (r.rank + 1) * 19968 // r.count)
        x = r.room(np.full_like(gate[:, sl], np.nan))
        Kind(r.card, folder, "draft").door("product", rows=rows, columns=19968 // r.count, gate=r.room(gate[:, sl]), up=r.room(up[:, sl]), output=x, restore=None)()
        r.card.wait()
        off = np.abs(x.get().astype(np.float64) - exact[:, sl])
        # two roundings to eight bits, the first of which may fall to the other side of what FP64 says
        assert (off <= np.abs(exact[:, sl]) * 2.0**-7 + 2.0**-24).all(), f"product: {off.max()}"
        r.release()


def selector(ranks: list[Rank], draft: Kind, chats: int, steps: int) -> None:
    rows = chats * steps
    rng = np.random.default_rng(rows)
    logits = rng.normal(size=(rows, 202240)).astype(HALF)
    logits[:, WORDS:] = 500
    logits[0] = 0
    # Equal maxima over every boundary and a completely tied first row.
    for r in ranks:
        logits[1:, r.rank * r.entries:r.rank * r.entries + 3] = 8
    project = (rng.normal(size=(rows, 256)) * .01).astype(HALF)
    anchor = np.array([(i * 60000 + 13796) % WORDS for i in range(chats)], np.int32)
    # Chats that take the best word stand beside others that draw at several temperatures, with and without accepted words, one at a place beyond 32 bits.
    dice = [Dice([1., .6, 0., 1.7][i % 4], 0x9e3779b97f4a7c15 * (i + 1) & (1 << 64) - 1, [(1 << 32) - 3, 1000 + i][i > 0], i % (steps + 1)) for i in range(chats)]
    # Every chat has as many draws in this round as rows; its first one says how it draws.
    letters = np.zeros((rows + chats, 8), np.uint32)
    requests = np.zeros((chats, 5), np.int32)
    for i, one in enumerate(dice):
        letters[i * (steps + 1)] = one.letter()
        requests[i, 2] = i * (steps + 1)
    extra = np.array([one.accepted for one in dice], np.int32)
    odds = Odds()
    books = [r.load("dflash2.candidate_selector.successor_codebook", HALF) for r in ranks]
    one = ranks[0]
    one.select()
    before = one.room(np.concatenate([r.table for r in ranks]))
    after = one.room(np.concatenate(books))

    def fields(r: Rank) -> dict:
        return dict(partial=r.room(np.zeros((rows, 256, 16), np.uint64)),
                    ids=r.room(np.full((rows, 16), -1, np.int32)), scores=r.room(np.full((rows, 16), np.nan, np.float32)))

    def proposal(r: Rank, ranked: dict) -> dict:
        return dict(chats=chats, steps=steps, anchor=r.room(anchor), ids=ranked["ids"], scores=ranked["scores"],
                    **vars(odds), picks=rows + chats, requests=r.room(requests), extra=r.room(extra), dice=r.room(letters),
                    projected=r.room(project), edges=r.room(np.full((rows, 16, 16), np.nan, np.float32)),
                    answer=r.room(np.full((chats, 2 + 3 * steps), -2, np.int32)))

    full = fields(one)
    source = one.room(logits)
    draft.door("lists", steps=rows, logits=source, partial=full["partial"])()
    draft.door("rank", steps=rows, logits=source, **full)()
    expected = proposal(one, full)
    chances = {*vars(odds), "picks", "requests", "extra", "dice", "answer"}
    draft.door("edges", **{k: v for k, v in expected.items() if k not in chances}, before=before, after=after)()
    one.card.wait()
    ids, scores = full["ids"].get(), full["scores"].get()
    np.testing.assert_array_equal(ids[0], np.arange(16))
    assert (ids < WORDS).all() and (ids >= 0).all()
    assert all((ids[1] == r.rank * r.entries).any() for r in ranks)
    calls, parts = [], []
    for r in ranks:
        r.select()
        local = fields(r)
        shard = r.room(logits[:, r.rank * r.entries:(r.rank + 1) * r.entries])
        calls.append(r.links.door("rank", **r.fields, rows=rows, logits=shard, **local))
        parts.append(proposal(r, local))
    exchange(ranks, calls)
    for r, p in zip(ranks, parts, strict=True):
        r.select()
        same("candidates", p["ids"].get(), ids)
        same("raw scores", p["scores"].get(), scores)
    for key, source, size in [("roots", "anchor", chats), ("before", "ids", rows * 16), ("after", "ids", rows * 16)]:
        calls = []
        for r, p in zip(ranks, parts, strict=True):
            r.select()
            p[key] = r.room(np.zeros((size, 256), HALF))
            shard = r.room(books[r.rank]) if key == "after" else r.shard
            calls.append(r.links.door("table", **r.fields, rows=size, width=256, entries=r.entries,
                                      words=WORDS, word=p[source], shard=shard, output=p[key]))
        exchange(ranks, calls)
    for tree in (False, True):
        one.select()
        draft.door("propose", tree=tree, **{k: v for k, v in expected.items() if k not in ("scores", "projected")})()
        one.card.wait()
        edges, answer = expected["edges"].get(), expected["answer"].get()
        assert np.isfinite(edges).all()
        for k in range(chats):
            check(answer[k], anchor[k], ids[k * steps:(k + 1) * steps], edges[k * steps:(k + 1) * steps], tree, dice[k], odds)
        for r, p in zip(ranks, parts, strict=True):
            r.select()
            r.links.door("propose", tree=tree, **p)()
            r.card.wait()
            same("edge probabilities", p["edges"].get(), edges)
            same("tree" if tree else "chain", p["answer"].get(), answer)
    for r in ranks:
        r.release()
    print(f"{chats} x {steps} proposals, exact products, ties, edges, parents, words and chances", flush=True)


def main(folder: Path, pack: Path) -> None:
    ranks = open_group(folder, pack)
    ranks[0].select()
    draft = Kind(ranks[0].card, folder, "draft")
    for chats, steps in [(1, 7), (2, 4), (16, 3)]:
        product(ranks, folder, chats * (steps + 1))
        selector(ranks, draft, chats, steps)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:3]))
