# SPDX-License-Identifier: Apache-2.0
"""One card plays the four parts of Qwen4's draft head, with guards.

qwen_pick.py --prove                    Check the judge on wrong answers.
qwen_pick.py LIBS                       Whole numbers against FP64.
qwen_pick.py LIBS PACKS PLANES X PICK   Real TP4, bind output, FP16 masks,
                                        and incoai_narrow.py pick --group 6 --offers 2.

Give each rank only the other three ranks' letters. Check every outgoing
letter and every proposal. The four-card replay has no prepared letters.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from guesses import Dice, Odds, check, grow
from incoai_layers import Card, Kind, Planes, Room
from incoai_replay import ODDS

LOCAL, LIVE, H, N, K, SLOTS = 62080, 248077, 2048, 16, 256, 19
PAIR = np.dtype([("score", "<f4"), ("id", "<u4")])
PAGE = np.dtype([("offer", PAIR, (N, 4, 80, 2)), ("final", PAIR, (N, N)),
                 ("before", "<f2", (N, N, K)), ("after", "<f2", (N, N, K)),
                 ("root", "<f2", (N, K)), ("projected", "<f2", (N, K))])
assert 3 * PAGE.itemsize == 1087488
PARAMS = Odds(**ODDS)


def shown(x: np.ndarray) -> np.ndarray:
    out = np.ascontiguousarray(x, dtype=np.float16).copy()
    bits = out.view(np.uint32)
    bits[bits == 0] = 0x80008000
    return out


def pair(scores: np.ndarray, ids: np.ndarray) -> np.ndarray:
    out = np.empty(ids.shape, PAIR)
    out["score"], out["id"] = np.where(scores == 0, -0., scores), ids + 1
    return out


def book(p: Planes, side: str) -> np.ndarray:
    plane = p.planes[f"dflash2.candidate_selector.{side}_codebook"]
    return np.memmap(p.file, "<f2", "r", p.start + plane["offset"], (LOCAL, K))


@dataclass
class Data:
    x: np.ndarray
    weights: list[dict[str, np.ndarray]]
    offers: np.ndarray
    picks: np.ndarray
    scores: np.ndarray
    projected: np.ndarray
    exact: bool

    def rows(self, name: str, ids: np.ndarray) -> np.ndarray:
        out = np.empty((*ids.shape, K), np.float16)
        for rank, w in enumerate(self.weights):
            take = ids // LOCAL == rank
            out[take] = w[name][ids[take] % LOCAL]
        return out


def integers(seed: int) -> Data:
    """Unit weights have code ±3 and scale 1/3. Whole dots stay exact.
    FP64 works in word order, before packing or splitting into strips.
    """
    rng = np.random.default_rng(seed)
    x = rng.integers(-1, 2, (N, H), np.int8).astype(np.float64)
    x[0] = 0
    x[1:4] = 0
    x[1, 0], x[2, 1023], x[3, 2047] = 1, -1, 1
    offers = np.empty((N, 4, 80, 2), PAIR)
    weights = []
    for rank in range(4):
        w = rng.integers(2, size=(LOCAL, H), dtype=np.int8) * 2 - 1
        partial = x[:, :1024] @ w[:, :1024].astype(np.float64).T
        partial[:, LIVE - rank * LOCAL:] = -np.inf
        groups = partial.reshape(N, 388, 160)
        first = np.argsort(-groups, axis=1, kind="stable")[:, :6] * 160 + np.arange(160)
        choices = first.reshape(N, 12, 80).transpose(0, 2, 1)
        fine = np.einsum("rh,rbjh->rbj", x, w[choices], dtype=np.float64)
        take = np.lexsort((choices, -fine), axis=-1)[..., :2]
        offers[:, rank] = pair(np.take_along_axis(fine, take, -1), np.take_along_axis(choices, take, -1) + rank * LOCAL)
        order = (np.arange(80)[:, None] + 80 * np.arange(776)).flatten()
        signs = (w[order, :1024] < 0).reshape(-1, 8, 4, 8, 16, 2).transpose(0, 3, 2, 1, 5, 4)
        signs = np.packbits(signs, axis=-1, bitorder="little")
        q = (8 + 3 * w[order]).astype(np.uint8).reshape(-1, 8)
        codes = (q[:, :4] | (q[:, 4:] << 4)).copy()
        proj = np.zeros((64, H), np.float16)
        proj[np.arange(64), rng.integers(H, size=64)] = 1
        tables = {}
        for name in ("before", "after"):
            table = np.zeros((LOCAL, K), np.float16)
            table[:, ::17] = rng.integers(-1, 2, table[:, ::17].shape, dtype=np.int8)
            tables[name] = table
        weights.append(dict(matrix=w.astype(np.float16), codes=codes, signs=signs, means=np.ones(LOCAL, "f4"),
                            scales=np.full(LOCAL, 1 / 3, "f4"), projection=proj, **tables))
    flat = offers.reshape(N, -1)
    top = np.lexsort((flat["id"], -flat["score"]))[:, :N]
    found = np.take_along_axis(flat, top, -1)
    picks = found["id"].astype(np.int32) - 1
    np.testing.assert_array_equal(picks[0], np.arange(N))
    projected = x @ np.vstack([w["projection"] for w in weights]).T
    return Data(x.astype("f2"), weights, offers, picks, found["score"], projected.astype("f2"), True)


def quarter(packs: Path, planes: Path, r: int) -> dict[str, np.ndarray]:
    p = Planes(packs / f"rank{r}.hpk")
    assert p.cards == 4
    proj = p.weight("dflash2.candidate_selector.hidden_projection")[64*r:64*r+64]
    w = dict(matrix=p.weight("lm_head"), projection=proj, before=book(p, "predecessor"), after=book(p, "successor"))
    for name, size, dtype in (("signs", 128, "u1"), ("means", 1, "f4"), ("codes", 1024, "u1"), ("scales", 1, "f4")):
        w[name] = np.fromfile(planes / f"r{r}.{name}", dtype).reshape(LOCAL, size)
    return w


def real(packs: Path, planes: Path, masks: Path, pick: Path) -> Data:
    x = np.load(masks)
    assert x.shape == (N, H) and x.dtype == np.float16 and x.any()
    weights = [quarter(packs, planes, r) for r in range(4)]
    projected = x.astype(np.float64) @ np.vstack([w["projection"] for w in weights]).astype(np.float64).T
    ref = np.load(pick)
    offers = pair(ref["fine_scores"], ref["offers"])
    picks = ref["picks"]
    match = picks[:, :, None] == ref["ids"][:, None, :]
    assert (match.sum(-1) == 1).all()
    scores = np.take_along_axis(ref["scores"], match.argmax(-1), -1)
    return Data(x, weights, offers, picks, scores, projected.astype("f2"), False)


def expect(data: Data, at: np.ndarray, steps: int, anchors: np.ndarray) -> np.ndarray:
    page = np.zeros(1, PAGE)
    p, n = page[0], len(at)
    p["offer"][:n] = data.offers[at]
    p["final"][:n] = pair(data.scores[at], data.picks[at])
    for key in ("before", "after"):
        p[key][:n] = shown(data.rows(key, data.picks[at]))
    p["root"][:n//steps] = shown(data.rows("before", anchors))
    p["projected"][:n] = shown(data.projected[at])
    return page


def edges(p: np.void, chat: int, steps: int) -> tuple[np.ndarray, np.ndarray]:
    take = slice(chat * steps, (chat + 1) * steps)
    before = p["before"][take].astype(np.float64)
    before[1:] = before[:-1].copy()
    before[0] = p["root"][chat]
    after = p["after"][take].astype(np.float64)
    edge = (before * p["projected"][take, None, :]) @ after.transpose(0, 2, 1)
    ids = p["final"]["id"][take].astype(np.int32) - 1
    edge += p["final"]["score"][take, None, :]
    # The lower word wins a tie, regardless of where Q4 put it.
    order = np.argsort(ids, axis=1)
    edge = np.take_along_axis(edge, order[:, None, :], 2)
    edge[1:] = np.take_along_axis(edge[1:], order[:-1, :, None], 1)
    return np.take_along_axis(ids, order, 1), edge


def judge(page: np.ndarray, want: np.ndarray, exact: bool) -> None:
    for key in ("offer", "final"):
        a, b = page[key], want[key]
        np.testing.assert_array_equal(a["id"], b["id"], err_msg=key)
        if exact:
            np.testing.assert_array_equal(a["score"], b["score"], err_msg=key)
        else:
            np.testing.assert_allclose(a["score"], b["score"], rtol=2e-5, atol=2e-5, err_msg=key)
    for key in ("before", "after", "root", "projected"):
        if key == "projected" and not exact:
            np.testing.assert_allclose(page[key], want[key], rtol=1.e-3, atol=2.e-5, err_msg=key)
        else:
            np.testing.assert_array_equal(page[key].view("u2"), want[key].view("u2"), err_msg=key)


def prove() -> None:
    good = np.zeros(1, PAGE)
    for field in PAGE.names:
        bad = good.copy()
        target = bad[field]
        if field in ("offer", "final"):
            target = target["score"]
        target.flat[-1] = 1
        try:
            judge(bad, good, True)
        except AssertionError:
            print("caught wrong", field)
        else:
            raise AssertionError(f"missed {field}")
    ids = np.arange(N).reshape(1, N)
    scores = np.zeros((1, N, N))
    _, chance = grow(ids, scores, False, Dice(), PARAMS)
    ans = np.array([1, 17, 0, 0, chance.astype("f4").view("i4")[0]], "i4")
    check(ans, 17, ids, scores, False, Dice(), PARAMS)
    for i in range(len(ans)):
        bad = ans.copy()
        bad[i] += 1 if i < 4 else 100000
        try:
            check(bad, 17, ids, scores, False, Dice(), PARAMS)
        except AssertionError:
            print("caught wrong answer field", i)
        else:
            raise AssertionError(f"missed answer field {i}")


def letters(want: np.ndarray, rank: int, anchors: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """The incoming page without our words, and what we owe each peer."""
    peer = np.zeros_like(want)
    local = want.copy()
    ours = (want["final"]["id"] - 1) // LOCAL == rank
    for key in ("final", "before", "after"):
        peer[key][ours] = local[key][ours]
        local[key][ours] = 0
    for key, at in (("root", (0, np.flatnonzero(anchors // LOCAL == rank))),
                    ("projected", (0, slice(n), slice(rank * 64, rank * 64 + 64))),
                    ("offer", (0, slice(n), rank))):
        peer[key][at] = local[key][at]
        local[key][at] = 0
    return local, peer


def cases(card: Card, lib: Kind, data: Data, rank: int) -> int:
    weights = {k: Room(card, a) for k, a in data.weights[rank].items()}
    posts = [Room(card, np.zeros(3, PAGE)) for _ in range(4)]
    state = Room(card, np.zeros(64, "u4"))
    work = Room(card, np.zeros(1088, "u4"))
    sheets = Room(card, np.empty((SLOTS, 8), "i4"))
    draws = Room(card, np.empty((SLOTS, 12), "u4"))
    answers = Room(card, np.empty((SLOTS, 40), "i4"))
    done = 0
    shapes = [(2, 7), (1, 7), (1, 1), (16, 1), (8, 2), (3, 3), (2, 4), (3, 5), (2, 6)]
    for turn, (chats, steps) in enumerate(shapes):
        n = chats * steps
        at = (np.arange(n) + (0 if turn < 2 else 3 * turn)) % N
        slots = (np.arange(chats) * 7 + 14) % SLOTS
        anchors = np.resize(np.array([LIVE - 1, 0, LOCAL, 2 * LOCAL - 1, 2 * LOCAL, 3 * LOCAL], "i4"), chats)
        dice = [Dice(i % 2, 0x123456789abcdef0 + i, 2**32 - 3, i % 8) for i in range(chats)]
        expected = expect(data, at, steps, anchors)
        other, sent = letters(expected, rank, anchors, n)
        page = turn % 3
        for i, post in enumerate(posts):
            start = np.zeros(3, PAGE)
            if i == rank:
                start[page] = other[0]
                start[(page + 2) % 3:(page + 2) % 3 + 1].view("u1").fill(43)
            post.put(start)
        x = np.full((chats, steps + 1, H), np.nan, "f2")
        x[:, 1:] = data.x[at].reshape(chats, steps, H)
        buf = Room(card, x)
        sheet = np.full(sheets.shape, -1, "i4")
        draws_in = np.full(draws.shape, 0xffffffff, "u4")
        start = np.full(answers.shape, -1, "i4")
        for i, slot in enumerate(slots):
            if i % 2:
                sheet[slot, 2:4] = anchors[i], dice[i].accepted
            else:
                start[slot, 0] = anchors[i]
            draws_in[slot, 2:10] = dice[i].letter()
        sheets.put(sheet)
        draws.put(draws_in)
        answers.put(start)
        which = tuple(map(int, slots)) + (0,) * (N - chats)
        fields = dict(rank=rank, chats=chats, steps=steps, slots=SLOTS, which=which, guessed=tuple(i % 2 for i in range(N)),
                      stride=32, anchor=8, extra=12, pitch=48, dice=8, answered=160, **ODDS, state=state, work=work,
                      input=buf, sheets=sheets, letters=draws, answers=answers, **weights, **{f"post{i}": p for i, p in enumerate(posts)})
        lib.door("qwen_pick", **fields)()
        card.wait()
        assert not state.get().any(), (rank, turn, state.get()[:4])
        info = work.get()
        assert info[0] == (turn + 1) % 3 and not info[1:].any(), (rank, turn, info[0:2])
        for i, post in enumerate(posts):
            got = post.get()
            judge(got[page:page+1], expected if i == rank else sent, data.exact)
            got[page] = np.zeros(1, PAGE)[0]
            assert not got.view("u1").any(), (rank, turn, i)
        result = answers.get()
        for i, slot in enumerate(slots):
            ids, edge = edges(expected[0], i, steps)
            check(result[slot, 8:10+3*steps], int(anchors[i]), ids, edge, False, dice[i], PARAMS)
            assert not result[slot, 32:36].any()
            result[slot, 8:10+3*steps] = -1
            result[slot, 32:36] = -1
        np.testing.assert_array_equal(result, start)
        np.testing.assert_array_equal(buf.get(), x)
        np.testing.assert_array_equal(draws.get(), draws_in)
        np.testing.assert_array_equal(sheets.get(), sheet)
        buf.free()
        done += n
    for mem in [*weights.values(), *posts, state, work, sheets, draws, answers]:
        mem.free()
    print(f"rank {rank}, {done} masks, {done * 160} offers, {done * N} finalists and {done} proposals checked", flush=True)
    return done


def main(libs: Path, paths: list[Path]) -> None:
    seed = int(np.random.SeedSequence().generate_state(1)[0])
    print("seed", seed, flush=True)
    data = real(*paths) if paths else integers(seed)
    card = Card(0)
    print(card.name, np.count_nonzero(data.x), "nonzero inputs", flush=True)
    lib = Kind(card, libs, "draft")
    count = sum(cases(card, lib, data, rank) for rank in range(4))
    assert count > 0
    print("PASS", count)


if __name__ == "__main__":
    if sys.argv[1:] == ["--prove"]:
        prove()
    else:
        main(Path(sys.argv[1]), list(map(Path, sys.argv[2:])))
