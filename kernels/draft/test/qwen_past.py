# SPDX-License-Identifier: Apache-2.0
"""qwen_past.py LIBS ROWS PACKS [--signs]: what Qwen4's drafter keeps of a round's rows, in one launch on each of four cards, with real weights and what the target's layers were given in real chats.
With MORE=-DQWEN_PAST_SIGNS on the draft build, pass --signs to check the word every block waited on. A missed first_sign silently expires before the gather, so answers alone cannot show it.
qwen_past.py - ROWS PACKS --times NAME=LIBS[:ROWS]...: how long, on a V100, beside the eight launches that did it before; eight rows if nothing is said.
qwen_past.py --cut QUESTIONS ANSWERS TAPS ROWS: eight rows of every recorded chat into ROWS, for the two above; incoai_taps.py says how they are recorded.

PACKS holds the four cards' packs with the drafter in them. One card plays the four ranks one after the other: what a rank tells hangs on nothing that it is told, so after one launch of each all is
said, and the second gets it. Keys and values are held against FP64 worked out here from the packs' planes: they may be off by no more than those of the single launches. A row has the same bits alone,
in company, in every slot and at every place of a launch. All that a launch must not look at is no number, and nothing but the rows' own places in the rings is written: of the two heads one."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

KERNELS = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(KERNELS / p) for p in ("test", "draft/test", "links/tests", "experts/test")]
from card import Card, Kind, Room  # noqa: E402
from qwen_block import LAYERS, NARROW, SLOTS, Drafter, turned, turns, unit  # noqa: E402
from qwen_letters import CARDS, FLOAT, HALF, HIDDEN, MOST, errors, same, shown  # noqa: E402

LONG, OWN, PAGES, TEAM = 5 * HIDDEN, HIDDEN // CARDS, 3, HIDDEN // CARDS // 8
PAGE = HIDDEN // 8 * MOST * 8  # halves of a page
BLOCKS = LAYERS * (NARROW // 8)
WORK = np.dtype([("turn", np.uint32), ("through", np.uint32), ("spare", np.uint32, 62), ("keys", HALF, (LAYERS, MOST, NARROW))])
assert WORK.itemsize == 20736
# A sheet as the door may find one: its places are its caller's.
FIRST, ANGLES, RING, CHATS = 20, 256, 16384, 9
STRIDE = RING + LAYERS * 2 * SLOTS * 2 * NARROW * 2


def matrix(w: Drafter, name: str) -> np.ndarray:
    return w.packs[0].half(f"dflash2.{name}")


def exact(w: Drafter, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """In FP64 the keys before they are turned, and the values: [layer][row][2][128]."""
    x = unit(rows.astype(np.float64) @ matrix(w, "fc.weight").T.astype(np.float64)) * matrix(w, "hidden_norm.weight")
    part = lambda layer, name: (x @ w.whole(layer, f"self_attn.{name}_proj.weight").T.astype(np.float64)).reshape(len(x), 2, NARROW)  # noqa: E731
    return np.stack([unit(part(i, "k")) * w.whole(i, "self_attn.k_norm.weight") for i in range(LAYERS)]), np.stack([part(i, "v") for i in range(LAYERS)])


def single(card: Card, draft: Kind, norm: Kind, w: Drafter, taps: Room, rows: int, first: Room, angles: Room, ring: Room) -> list:
    """The launches that this one takes the place of."""
    has = {k: Room(card, matrix(w, k)) for k in ("fc.weight", "hidden_norm.weight")}
    pairs = [Room(card, np.concatenate([w.whole(i, f"self_attn.{k}_proj.weight") for k in "kv"])) for i in range(LAYERS)]
    norms = [Room(card, w.whole(i, "self_attn.k_norm.weight")) for i in range(LAYERS)]
    hidden, x, wide = (Room(card, np.zeros(n, HALF)) for n in (rows * HIDDEN, rows * HIDDEN, LAYERS * 2 * rows * 2 * NARROW))
    one = SLOTS * 2 * NARROW * 2
    line = [draft.door("half_features", rows=rows, hidden=HIDDEN, taps=taps, weight=has["fc.weight"], output=hidden),
            norm.door("rms", rows=rows, width=HIDDEN, eps=1e-6, gemma=False, input=hidden, weight=has["hidden_norm.weight"], output=x),
            draft.door("qwen_history", rows=rows, input=x, output=wide, **{f"layer{i}": p for i, p in enumerate(pairs)})]
    for i in range(LAYERS):
        k = wide.at + 2 * i * rows * 2 * NARROW * 2
        line.append(draft.door("dense_keep", rows=rows, first=first, path=None, angles=angles, weight=norms[i], k=k, v=k + rows * 2 * NARROW * 2, keys=ring.at + 2 * i * one, values=ring.at + (2 * i + 1) * one))
    return line


class Rank:
    def __init__(self, card: Card, kind: Kind, w: Drafter, rank: int, signs: bool = False) -> None:
        self.card, self.kind, self.rank = card, kind, rank
        self.signs = signs
        self.has = {"matrix": Room(card, matrix(w, "fc.weight")[rank * OWN :][:OWN]), "norm": Room(card, matrix(w, "hidden_norm.weight")), "layers": Room(card, w.plane(rank))}
        self.sheets, self.state = {n: Room(card, np.zeros((n, STRIDE), np.uint8)) for n in (2, CHATS)}, Room(card, np.zeros(256, np.uint8))
        self.posts, self.work = [Room(card, np.zeros((PAGES, PAGE), HALF)) for _ in range(CARDS)], Room(card, np.zeros(1, WORK))

    def fields(self, rows: int, which: list[int], nth: list[int], slots: int = CHATS) -> dict:
        full = lambda some: tuple(some + [0] * (MOST - len(some)))  # noqa: E731
        return {**self.has, "rank": self.rank, "rows": rows, "slots": slots, "which": full(which), "nth": full(nth), "stride": STRIDE, "first": FIRST, "angles": ANGLES, "ring": RING, "state": self.state,
                "work": self.work, "sheets": self.sheets[slots], **{f"post{k}": p for k, p in enumerate(self.posts)}}

    def go(self, taps: Room, rows: int, which: list[int], nth: list[int], sheets: np.ndarray, said: np.ndarray, turn: int) -> tuple[np.ndarray, np.ndarray]:
        """One launch. `said`: [card][eight columns][row][8], as the cards tell it. Gives this one's, and the sheets."""
        eights, page = (rows + 7) // 8, turn % PAGES
        mine = np.zeros((PAGES, PAGE), HALF)
        mine[page, : HIDDEN * 8 * eights] = said.reshape(-1)
        letters = mine[page, : HIDDEN * 8 * eights].reshape(CARDS, TEAM, 8 * eights, 8)
        letters[self.rank] = 0
        mine[(page + 2) % PAGES] = 3  # what the turn before may have left
        for k, post in enumerate(self.posts):
            post.put(mine if k == self.rank else np.zeros_like(mine))
        work = np.zeros(1, WORK)
        work["turn"] = turn
        self.work.put(work)
        self.sheets[len(sheets)].put(sheets.view(np.uint8))
        self.kind.door("qwen_past", taps=taps, **self.fields(rows, which, nth, len(sheets)))()
        self.card.wait()
        assert not self.state.get().any(), f"rank {self.rank}: a fault {self.state.get()[:4]}"
        posts, work = [p.get() for p in self.posts], self.work.get()[0]
        told = posts[(self.rank + 1) % CARDS][page, : HIDDEN * 8 * eights].reshape(CARDS, TEAM, 8 * eights, 8)[self.rank].copy()
        assert told[:, :rows].view(np.uint32).all() and not told[:, rows:].any(), "a word is missing, or one is there that nobody asked for"
        letters[self.rank], mine[(page + 2) % PAGES] = told, 0
        for k, post in enumerate(posts):
            want = mine if k == self.rank else np.zeros_like(mine)
            want[page, : HIDDEN * 8 * eights].reshape(letters.shape)[self.rank] = told
            assert same(post, want), f"rank {self.rank}: the post of card {k}"
        spare = work["spare"].view(np.uint16)
        if self.signs:
            offsets, spare = spare[:BLOCKS].astype(np.int64) - 1, spare[BLOCKS:]
            assert (offsets >= 0).all(), "missing first_sign records, build draft with MORE=-DQWEN_PAST_SIGNS"
            words = posts[self.rank].view(np.uint32).reshape(-1)
            where = f"{rows} rows, rank {self.rank}, page {page}"
            assert words[offsets].all(), f"{where}: first_sign waited on an unwritten word"
            # The next card's row zero, its first pair of the block's eight columns.
            column = (self.rank + 1) % CARDS * TEAM + np.arange(BLOCKS) % TEAM
            expected = page * mine.strides[0] + column * letters.strides[1]
            assert np.array_equal(offsets * words.itemsize, expected), f"{where}: first_sign waited on the wrong page, sender or column"
        assert (work["turn"], work["through"]) == (turn + 1, 0) and not spare.any() and not work["keys"].view(np.uint32).any(), "the counts, or a key that nobody took away"
        return told, self.sheets[len(sheets)].get().view(HALF).reshape(sheets.shape)


def played(ranks: list[Rank], rows: np.ndarray, which: list[int], nth: list[int], first: dict[int, int], slots: int = CHATS) -> tuple[np.ndarray, np.ndarray]:
    """Keys and values of these rows as the four cards have them: [layer][row][2][128]."""
    n, sheets = len(rows), np.full((slots, STRIDE // 2), np.nan, HALF)
    for slot, at in first.items():
        sheets[slot, FIRST // 2 :][:2] = np.array([at], np.int32).view(HALF)
        sheets[slot, ANGLES // 2 :][: MOST * NARROW * 2] = turns(np.arange(at, at + MOST).astype(np.float64)).astype(FLOAT).view(HALF).reshape(-1)
    taps = Room(ranks[0].card, np.concatenate((rows.reshape(-1), np.full(LONG, np.nan, HALF))))
    said = shown(np.zeros((CARDS, TEAM, (n + 7) // 8 * 8, 8), HALF))
    said = np.stack([r.go(taps, n, which, nth, sheets, said, 4 + r.rank)[0] for r in ranks])
    out = np.full((2, LAYERS, n, 2, NARROW), np.nan, HALF)
    at = np.array([(first[c] + i) % SLOTS for c, i in zip(which, nth, strict=True)])
    for r in ranks:
        told, after = r.go(taps, n, which, nth, sheets, said, 8 + r.rank)
        assert same(told, said[r.rank]), "a card tells something else when it is told something else"
        ring = after[:, RING // 2 :].reshape(slots, LAYERS, 2, SLOTS, 2, NARROW)
        head = r.rank // 2
        got = ring[which, :, :, at, head].transpose(2, 1, 0, 3)
        assert np.isfinite(got).all(), "not a number"
        assert r.rank % 2 == 0 or same(got, out[:, :, :, head]), "two cards with the same head have different keys or values of it"
        out[:, :, :, head] = got
        ring[which, :, :, at, head] = np.nan
        assert same(after, sheets), "something else in a sheet was written"
    taps.free()
    return out[0], out[1]


def main(libs: Path, recorded: Path, packs: Path, signs: bool = False) -> None:
    w, chats = Drafter.read(packs), np.load(recorded)  # [chat][8][10240]
    card = Card(0)
    print(card.name)
    draft, norm = (Kind(card, libs, kind) for kind in ("draft", "norm"))
    ranks = [Rank(card, draft, w, r, signs) for r in range(CARDS)]
    count = len(chats)
    keys, values = (x.reshape(LAYERS, count, 8, 2, NARROW) for x in exact(w, chats.reshape(-1, LONG)))
    # Every chat alone, its rows at places where the ring begins, ends, begins again within them, and where it has begun again many times.
    firsts = [(0, 1, 2047, 2048, 2049, 2053, 2055, 4103, 100_003, 999_999)[i % 10] + 8 * (i // 10) for i in range(count)]
    known, mine, theirs = [], [], []
    ring, place, angles, taps = Room(card, np.zeros((LAYERS, 2, SLOTS, 2, NARROW), HALF)), Room(card, np.zeros(1, np.int32)), Room(card, np.zeros((8, 2, 64), FLOAT)), Room(card, chats[0])
    line = single(card, draft, norm, w, taps, 8, place, angles, ring)
    for i, rows in enumerate(chats):
        at = np.arange(firsts[i], firsts[i] + 8)
        by = turns(at.astype(np.float64))
        want = np.stack([turned(k, by) for k in keys[:, i]]), values[:, i]
        known.append(played(ranks, rows, [i % 2] * 8, list(range(8)), {i % 2: firsts[i]}, 2))
        place.put(np.array([firsts[i]], np.int32)), angles.put(by.astype(FLOAT)), taps.put(rows)
        for step in line:
            step()
        card.wait()
        of = ring.get()[:, :, at % SLOTS]
        mine.append([errors(got, x)[0] for got, x in zip(known[-1], want)]), theirs.append([errors(of[:, k], x)[0] for k, x in enumerate(want)])
    mine, theirs = np.array(mine), np.array(theirs)
    for k, what in enumerate(("keys", "values")):
        a, b = (float(np.sqrt((x[:, k] ** 2).mean())) for x in (mine, theirs))
        print(f"{what} of {count} chats, eight rows each: off by {a:.3e} of the whole, by {mine[:, k].max():.3e} at most; those of the single launches by {b:.3e} and {theirs[:, k].max():.3e}")
        assert a <= 1.02 * b and mine[:, k].max() <= 1.1 * theirs[:, k].max(), "larger errors than the single launches"

    seen = 0
    for sizes in ((1,), (2,), (3,), (5,), (7,), (1, 1), (8, 1), (4, 4), (4, 4, 4, 4), (8, 8), (1,) * 8, (2,) * 8, (3, 1, 7), (5, 5, 5), (1, 8, 2, 4), (6, 3), (8, 7), (2, 6, 1, 1, 3)):
        some = [(seen + 7 * i) % count for i in range(len(sizes))]
        slots = [(seen + 2 * i) % CHATS for i in range(len(sizes))]
        rows = np.concatenate([chats[c][:n] for c, n in zip(some, sizes)])
        got = played(ranks, rows, [s for s, n in zip(slots, sizes) for _ in range(n)], [i for n in sizes for i in range(n)], {s: firsts[c] for c, s in zip(some, slots)})
        at = 0
        for c, n in zip(some, sizes):
            assert all(same(new[:, at : at + n], old[:, :n]) for new, old in zip(got, known[c])), f"{sizes}: a row of chat {c} has other bits than alone"
            at += n
        seen += len(sizes)
    print("right: a row has the same keys and values in company, in every slot and at every place of a launch")
    if signs:
        played(ranks, chats[:2].reshape(MOST, LONG), [0] * MOST, list(range(MOST)), {0: 0})
        print("right: all 80 blocks on all four ranks waited on words from the next card, including 1x8, 2x8, 4x4 and 1x16")
    r, bad = ranks[0], 0
    for change in ({"which": (1, 1) + (0,) * 14}, {"which": (CHATS,) + (0,) * 15}, {"post1": r.posts[2]}, {"first": FIRST + 2}, {"ring": RING + 8}):
        try:
            r.kind.door("qwen_past", taps=taps, **{**r.fields(2, [0, 1], [0, 0]), **change})()
        except RuntimeError as why:
            bad += "draft_qwen_past" in str(why)
    assert bad == 5, "a launch that must not begin began"
    print("PASS")


def times(recorded: Path, packs: Path, specs: list[str]) -> None:
    """The card is told its own words as those of the three others: so nobody is late, and what is missing is the way from card to card. Between two launches the second cache gets other things."""
    card, w, chats = Card(0), Drafter.read(packs), np.load(recorded)
    rows = chats.reshape(-1, LONG)[:MOST]
    sheet = np.zeros((MOST, STRIDE // 2), HALF)
    sheet[:, ANGLES // 2 :][:, : MOST * NARROW * 2] = turns(np.arange(MOST).astype(np.float64)).astype(FLOAT).view(HALF).reshape(-1)
    has = {"matrix": Room(card, matrix(w, "fc.weight")[:OWN]), "norm": Room(card, matrix(w, "hidden_norm.weight")), "layers": Room(card, w.plane(0)), "taps": Room(card, rows), "state": Room(card, np.zeros(256, np.uint8)),
           "work": Room(card, np.zeros(1, WORK)), "sheets": Room(card, sheet)}
    post = Room(card, np.zeros(2 * PAGES * PAGE, HALF))
    ring, place, angles = Room(card, np.zeros((LAYERS, 2, SLOTS, 2, NARROW), HALF)), Room(card, np.zeros(1, np.int32)), Room(card, turns(np.arange(MOST).astype(np.float64)).astype(FLOAT))
    other, there = Room(card, np.zeros((4096, HIDDEN), HALF)), Room(card, np.zeros((4096, LONG), HALF))
    labels, goes = [], []
    for spec in specs:
        name, _, rest = spec.partition("=")
        libs, _, n = rest.partition(":")
        n = int(n or 8)
        kind = Kind(card, Path(libs), "draft")
        told = TEAM * 128 * ((n + 7) // 8)
        whose = (tuple(i // 4 for i in range(MOST)), tuple(i % 4 for i in range(MOST))) if n > 8 else ((0,) * MOST, tuple(range(MOST)))
        go = kind.door("qwen_past", rank=0, rows=n, slots=MOST, which=whose[0], nth=whose[1], stride=STRIDE, first=FIRST, angles=ANGLES, ring=RING, **has, **{f"post{k}": post.at + k * told for k in range(CARDS)})
        wash = kind.door("sized_tap", hidden=HIDDEN, rows=4096, tap=0, input=other, taps=there)
        labels.append(f"{name}, {n} rows"), goes.append((wash, [go]))
        if f"before, {n} rows" not in labels:
            labels.append(f"before, {n} rows"), goes.append((wash, single(card, kind, Kind(card, Path(libs), "norm"), w, has["taps"], n, place, angles, ring)))
    laps = []
    for _ in range(25):
        row = []
        for wash, line in goes:
            card.wait()
            time.sleep(0.005)
            wash()
            row.append(card.microseconds(lambda: [step() for step in line], 1))
        laps.append(row)
    laps = np.array(laps[1:])
    for i, name in enumerate(labels):
        print(f"{name:24} {np.median(laps[:, i]):7.1f} us ({laps[:, i].min():.1f} to {laps[:, i].max():.1f})", flush=True)
    assert not has["state"].get().any(), "a fault"


def cut(questions: Path, answers: Path, taps: Path, out: Path) -> None:
    from incoai_taps import read

    chats = read(questions, answers, taps)
    np.save(out, np.stack([c.taps[(at := i * 37 % (len(c.taps) - 8)) : at + 8] for i, c in enumerate(chats)]))


if __name__ == "__main__":
    if sys.argv[1] == "--cut":
        cut(*(Path(p) for p in sys.argv[2:6]))
    elif sys.argv[4:5] == ["--times"]:
        times(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[5:])
    elif sys.argv[4:] in ([], ["--signs"]):
        main(*(Path(p) for p in sys.argv[1:4]), signs=sys.argv[4:] == ["--signs"])
    else:
        sys.exit(__doc__)
