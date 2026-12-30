# SPDX-License-Identifier: Apache-2.0
"""nano_sift.py LIBS ROWS PACK [--card 0] [--many 160]: Nano's next word of up to sixteen rows over four cards, found by six-bit codes of the words, held against a full search.
nano_sift.py - ROWS PACK --times NAME=LIBS[:ROWS]...: how long, on a V100; 8 rows if nothing is said.

PACK holds the four cards' packs, with the words of the head; ROWS are rows of 3,072 halves as real rounds gave them to the head. One card plays the four ranks one after the other: a trial says what
each tells the others, and then all have the others' words before they start. The full search is head_shortlist, held against numpy here product for product in the same order. What the cards tell
each other is judged too: a block's first number may not be higher than its best score, its last word has to be its best if that is as high as the best of all first numbers, and the score its
word's own. Beside the real rows there are some for which a search by codes is easily wrong: see hard()."""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / p) for p in ("test", "links/tests")]
from card import Card, Kind, Room  # noqa: E402
from head_guess import Pack, best_of, decode, encode, in_full  # noqa: E402
from qwen_letters import same  # noqa: E402

CARDS, MOST, BLOCKS, WORDS, WIDTH = 4, 16, 80, 65536, 3072
HALF, FLOAT = np.float16, np.float32
LEAST, NOBODY = np.float32(np.finfo(FLOAT).min), 0xFFFFFFFF
PLACES = (MOST, CARDS, BLOCKS)
PAGE = np.dtype([("bars", FLOAT, PLACES), ("scores", FLOAT, PLACES), ("words", np.uint32, PLACES)])
POST = np.dtype([("turn", np.uint32), ("through", np.uint32), ("spare", np.uint32, 62), ("pages", PAGE, 2)])
assert POST.itemsize == 123136
ORDER = np.arange(WORDS) * 40503 % WORDS  # which of a card's words stands in each place of the codes
PLACE = np.argsort(ORDER)
FIRST = np.arange(BLOCKS + 1) * (WORDS // 8) // BLOCKS * 8  # of each block's places
BLOCK_OF = np.searchsorted(FIRST, PLACE, "right") - 1  # of each word


class Head:
    """A rank with its words."""

    def __init__(self, card: Card, kind: Kind, rank: int, matrix: np.ndarray, made: tuple[np.ndarray, np.ndarray]) -> None:
        self.card, self.kind, self.rank, self.matrix = card, kind, rank, matrix
        self.on = {"matrix": Room(card, matrix), "codes": Room(card, made[0].reshape(WORDS, -1)), "scales": Room(card, made[1])}
        self.posts = [Room(card, np.zeros(POST.itemsize, np.uint8)) for _ in range(CARDS)]
        self.state, self.turn = Room(card, np.zeros(256, np.uint8)), 0

    def full(self, rows: np.ndarray) -> np.ndarray:
        """The best of all words in full: [score bits, word]."""
        out = []
        for at in range(0, len(rows), 128):
            some = rows[at : at + 128]
            wide = Room(self.card, np.full((len(some), WORDS // 64), 7, np.uint64))
            self.kind.door("shortlist", rows=len(some), count=len(some), columns=WORDS, first=self.rank * WORDS, ask=Room(self.card, np.arange(len(some), dtype=np.int32)), input=Room(self.card, some),
                           matrix=self.on["matrix"], offers=wide)()
            self.card.wait()
            out.append(best_of(wide.get()))
        return np.concatenate(out)

    def run(self, rows: np.ndarray, ask: np.ndarray, others: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """One launch. `others`: a page with what all ranks tell; gives what this one tells, and the words."""
        n, page = len(ask), self.turn % 2
        mine = np.zeros(1, POST)
        mine["turn"] = self.turn
        for key in PAGE.names:
            mine["pages"][key][0, page, :n] = others[key][:n]
            mine["pages"][key][0, page, :n, self.rank] = 0
            mine["pages"][key][0, 1 - page] = 3  # what the turn before has left
        for k, post in enumerate(self.posts):
            post.put((mine if k == self.rank else np.zeros(1, POST)).view(np.uint8))
        best, given = Room(self.card, np.full(n, 12345, np.int32)), [Room(self.card, rows), Room(self.card, ask.astype(np.int32))]
        self.kind.door("nano_sift", rank=self.rank, rows=n, count=len(rows), state=self.state, input=given[0], ask=given[1], best=best, **self.on, **{f"post{k}": p for k, p in enumerate(self.posts)})()
        self.card.wait()
        assert not self.state.get().any(), "a fault"
        self.turn += 1
        told, posts = np.zeros(1, PAGE), [p.get().view(POST)[0] for p in self.posts]
        for key in PAGE.names:
            told[key][0, :n, self.rank] = posts[self.rank]["pages"][key][page, :n, self.rank]
        for k, post in enumerate(posts):
            assert (post["turn"], post["through"]) == ((self.turn, 0) if k == self.rank else (0, 0)) and not post["spare"].any(), "the counts"
            for key in PAGE.names:
                here = post["pages"][key]
                want = mine["pages"][key][0, page].copy() if k == self.rank else np.zeros(PLACES, PAGE[key].base)
                want[:n, self.rank] = told[key][0, :n, self.rank]
                assert not here[1 - page].any(), "the page of the turn before is not empty"
                assert same(here[page], want) and (want[:n, self.rank].view(np.uint32) != 0).all(), f"card {k} is told something else, or a word that nobody would see"
        words = best.get()
        for room in (best, *given):
            room.free()
        return told[0], words

    def free(self) -> None:
        for room in (*self.on.values(), *self.posts, self.state):
            room.free()


def check(ranks: list[Head], rows: np.ndarray, ask: np.ndarray, want: np.ndarray, judged: int) -> np.ndarray:
    """A launch for these rows on all four ranks. `want`: the word of each row of `rows`. What the blocks tell of the first `judged` rows is held against numpy."""
    n, all_ = len(ask), np.zeros((), PAGE)
    for key, value in (("bars", LEAST), ("scores", LEAST), ("words", 1)):
        all_[key][:n] = value
    for keys in (("bars",), ("scores", "words")):
        said = [r.run(rows, ask, all_)[0] for r in ranks]
        for key in keys:
            for r, one in zip(ranks, said):
                all_[key][:n, r.rank] = one[key][:n, r.rank]
    for r in ranks:
        told, best = r.run(rows, ask, all_)
        assert all(same(told[key][:n, r.rank], all_[key][:n, r.rank]) for key in PAGE.names), "a second launch tells something else"
        assert np.array_equal(best, want[ask]), f"rank {r.rank}, {n} rows: words {best[best != want[ask]]} and not {want[ask][best != want[ask]]} of rows {np.flatnonzero(best != want[ask])}"
        for i in range(min(judged, n)):
            if want[ask[i]] >= 0:
                blocks(r, i, in_full(rows[ask[i]], r.matrix), all_)
    return all_


def blocks(r: Head, i: int, mine: np.ndarray, said: np.ndarray) -> None:
    """What each block told of a row, whose full scores are `mine`."""
    top = np.full(BLOCKS, -np.inf)
    np.maximum.at(top, BLOCK_OF, mine)
    bars, scores, words = (said[k][i, r.rank] for k in ("bars", "scores", "words"))
    bar = said["bars"][i].max()
    assert (bars <= top).all(), f"rank {r.rank}, row {i}: a block is sure of more than it has"
    word, high = words.astype(np.int64) - 1 - r.rank * WORDS, top >= bar
    offers = scores > LEAST
    assert (offers | ~high).all(), f"rank {r.rank}, row {i}: a block says nothing though it has a word above the bar"
    assert (BLOCK_OF[word[offers]] == np.flatnonzero(offers)).all() and (mine[word[offers]] == scores[offers]).all(), "a score that is not its word's, or another block's word"
    assert (scores[high] == top[high]).all(), f"rank {r.rank}, row {i}: a block has a better word"


def hard(matrices: list[np.ndarray], rows: np.ndarray) -> tuple[np.ndarray, list[str], list[int], int]:
    """Changes some words, and gives rows for which these matter, and what each is for; the words that have changed; and the one whose codes are to be 0."""
    out, names, changed, dice = [], [], [], np.random.default_rng(5)
    real = rows.astype(FLOAT)

    def towards(row: np.ndarray, share: float) -> np.ndarray:
        noise = dice.standard_normal(WIDTH, FLOAT)
        return (1.2 * (share * row / np.linalg.norm(row) + np.sqrt(1 - share * share) * noise / np.linalg.norm(noise))).astype(HALF)

    def put(what: np.ndarray, *words: int) -> None:
        for w in words:
            matrices[w // WORDS][w % WORDS] = what
        changed.extend(words)

    def row(name: str, x: np.ndarray) -> None:
        names.append(name), out.append(x.astype(HALF))

    strip = ORDER[8 * 4000 : 8 * 4000 + 8]
    put(towards(real[3], .6), 200123, 100000, *(WORDS + strip), 190000)
    row("equal words on three cards and all of a strip", real[3])
    put(towards(real[4], .5), *range(70000, 73000))
    row("3,000 equal words", real[4])
    put(towards(real[5], .6), 0), row("the first word", real[5])
    put(towards(real[6], .6), CARDS * WORDS - 1), row("the last word", real[6])
    for block, last in ((0, FIRST[1] - 1), (7, FIRST[8] - 1), (79, WORDS - 1)):  # blocks of 102 and of 103 strips
        put(towards(real[20 + block % 5], .6), 3 * WORDS + ORDER[last]), row(f"the last place of block {block}", real[20 + block % 5])
    put(towards(real[8], .8), 40000), put(towards(real[8], .9), 130000), row("a word whose codes are all 0, better than a very good one", real[8])
    # A word whose codes promise more than it has, before one that keeps less but all of it.
    much = towards(real[9], .3)
    codes, scales = encode(np.stack([much] * 8), 6)
    coded = decode(codes, scales, 6)[0]
    off = much.astype(np.float64) - coded
    put(much, 50000), put((coded * .985).astype(HALF), 180000)
    row("codes that promise more than the word has", 100 * (.8 * coded / np.linalg.norm(coded) - .6 * off / np.linalg.norm(off)))
    row("zeros", np.zeros(WIDTH))
    row("numbers that a half hardly holds", real[9] * 2.0**-16)
    row("numbers as large as a half can be", np.sign(real[10]) * 65000)
    row("no number", np.where(np.arange(WIDTH) == 100, np.nan, real[11]))
    row("more than any number", np.where(np.arange(WIDTH) == WIDTH - 1, np.inf, real[12]))
    row("against all words", -real[13])
    return np.array(out), names, changed, 130000


def words_of(ranks: list[Head], rows: np.ndarray) -> np.ndarray:
    """The full search's word of each row over all cards, -1 if a score is no number."""
    each = np.stack([r.full(rows) for r in ranks], 1)
    score, word = each[:, :, 0].copy().view(FLOAT), each[:, :, 1].astype(np.int64)
    out = np.empty(len(rows), np.int64)
    for i in range(len(rows)):
        out[i] = -1 if (word[i] == NOBODY).any() else word[i][score[i] == score[i].max()].min()
    return out


def main(given: argparse.Namespace) -> None:
    card, dice = Card(given.card), np.random.default_rng(1)
    print(card.name, flush=True)
    kind, matrices = Kind(card, given.libs, "head"), [np.array(Pack(given.pack / f"rank{r}.hpk").head()) for r in range(CARDS)]
    every = np.fromfile(given.rows, HALF).reshape(-1, WIDTH)
    every = every[np.isfinite(every).all(1) & (np.abs(every).max(1) > 0)]
    rows = every[np.sort(dice.permutation(len(every))[: given.many])]
    pool = ThreadPoolExecutor(CARDS)
    made = list(pool.map(lambda m: encode(m[ORDER], 6), matrices))
    ranks = [Head(card, kind, r, *of) for r, of in enumerate(zip(matrices, made))]
    want = words_of(ranks, rows)
    few = [max((in_full(rows[i], m).max(), -r * WORDS - int(in_full(rows[i], m).argmax())) for r, m in enumerate(matrices)) for i in (0, 1)]
    assert [-w for _, w in few] == list(want[:2]), "the full search on the card is not the one worked out here"
    at, n = 0, 0
    alone = [check(ranks, rows, np.array([i]), want, 1) for i in range(MOST)]
    for n in (16, 8, 9, 3, 15, 7, 12, 1):
        ask = np.arange(at, at + n) % len(rows) if n != 12 else dice.integers(0, len(rows), n)
        said = check(ranks, rows, ask, want, 2)
        if n in (16, 9) and at == 0:
            for i in range(n):
                assert all(same(said[key][i], alone[i][key][0]) for key in PAGE.names), f"row {i} is told of otherwise beside {n - 1} others than alone"
        at += n if n != 16 else 0
    for at in range(0, len(rows), MOST):
        check(ranks, rows, np.arange(at, min(at + MOST, len(rows))), want, 0)
    print(f"{len(rows)} real rows, the best word of each on four cards, in launches of 1 to 16; a row is told of alone as beside others", flush=True)
    more, names, changed, silent = hard(matrices, rows)
    for r in ranks:
        r.free()
    for r, (m, (codes, scales)) in enumerate(zip(matrices, made)):  # the strips in which a word has changed are coded again
        strips = np.unique(PLACE[[w % WORDS for w in changed if w // WORDS == r]] // 8)
        places = (strips[:, None] * 8 + np.arange(8)).ravel()
        codes[strips], scales[places] = encode(m[ORDER[places]], 6, tuple(np.flatnonzero(places == PLACE[silent % WORDS])) if silent // WORDS == r else ())
    ranks = [Head(card, kind, r, *of) for r, of in enumerate(zip(matrices, made))]
    more = np.concatenate([more, rows[: MOST - len(more) % MOST]])
    want = words_of(ranks, more)
    for i, name in enumerate(names):
        check(ranks, more, np.array([i]), want, 1)
        print("right:", name, flush=True)
    for at in range(0, len(more), MOST):
        check(ranks, more, np.arange(at, at + MOST), want, 0)
    print("PASS")


def times(given: argparse.Namespace) -> None:
    card = Card(given.card)
    matrix, x = np.array(Pack(given.pack / "rank0.hpk").head()), np.fromfile(given.rows, HALF).reshape(-1, WIDTH)
    x = x[np.isfinite(x).all(1) & (np.abs(x).max(1) > 0)]
    x = x[np.random.default_rng(1).permutation(len(x))[:32]]
    codes, scales = encode(matrix[ORDER], 6)
    room = lambda *shape, kind=FLOAT: Room(card, np.zeros(shape, kind))  # noqa: E731
    hidden, ask, words = Room(card, x), Room(card, np.arange(32, dtype=np.int32)), Room(card, matrix)
    on = dict(codes=Room(card, codes.reshape(WORDS, -1)), scales=Room(card, scales), matrix=words)
    post, state, best = room(POST.itemsize + 4096, kind=np.uint8), room(256, kind=np.uint8), room(MOST, kind=np.int32)
    goes = {}
    for spec in given.times:
        name, _, rest = spec.partition("=")
        libs, _, n = rest.partition(":")
        n, kind = int(n or 8), Kind(card, Path(libs), "head")
        # the card is told its own words as those of the three others
        goes[f"{name} {n} rows"] = kind.door("nano_sift", rank=0, rows=n, count=32, state=state, ask=ask, input=hidden, best=best, **on, **{f"post{k}": post.at + k * BLOCKS * 4 for k in range(CARDS)})
    laps: dict[str, list[float]] = {name: [] for name in goes}
    for _ in range(17):
        for name, go in goes.items():
            card.wait()
            time.sleep(0.008)
            laps[name].append(card.microseconds(go, 1))
    for name, took in laps.items():
        print(f"{name:20} {np.median(took[1:]):7.1f} us ({min(took[1:]):.1f} to {max(took[1:]):.1f})", flush=True)
    assert not state.get().any(), "a fault"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("libs", type=Path)
    cli.add_argument("rows", type=Path)
    cli.add_argument("pack", type=Path)
    cli.add_argument("--card", type=int, default=0)
    cli.add_argument("--many", type=int, default=160, help="real rows")
    cli.add_argument("--times", nargs="+")
    given = cli.parse_args()
    times(given) if given.times else main(given)
