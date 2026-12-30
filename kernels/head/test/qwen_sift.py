# SPDX-License-Identifier: Apache-2.0
"""qwen_sift.py LIBS ROWS PACKS: the next word of up to sixteen rows over four cards, found by six-bit codes of the words, held against a full search.
qwen_sift.py - ROWS PACKS --times NAME=LIBS[:ROWS]...: how long, on a V100; 8 rows if nothing is said. For a name that begins with "old" the program that multiplies all words.

ROWS is hf.npz: what Transformers had behind the last layer for a text of 162 words. PACKS holds the four cards' packs, with the last mixer and the words of the head.
One card plays the four ranks one after the other: a trial says what each tells the others, and then all have the others' words before they start. Every product of a row and a word comes from
head_greedy_half, which is held against numpy here, product for product in the same order. The next word is the best of these, whatever the codes say. What the cards tell each other is compared
too: a block's first word has to be one that looks best by the codes, and its last one the block's best if that is as high as the best of all first ones.
Beside the real rows there are some for which a search by codes is easily wrong: equal words in one strip, block and card and on four cards, thousands of equal ones, a word whose codes are all 0
though it lies along the row, two words that are their codes and differ by less than a half can say, words behind the last real one that would beat all others, and rows of zeros, of numbers that a
half hardly holds, and with something in them that is no number."""
from __future__ import annotations

import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

KERNELS = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(KERNELS / p) for p in ("test", "links/tests", "experts/test")]
from card import Card, Kind, Room  # noqa: E402
from head_guess import encode, in_full  # noqa: E402
from qwen_letters import CARDS, FLOAT, HALF, HIDDEN, MOST, ROWS, mixed, same  # noqa: E402
from qwen_moe import Pack, mixer, record  # noqa: E402

WORDS, COLUMNS, BLOCKS = 248077, 62080, 80
LEAST, NOBODY = np.float32(np.finfo(FLOAT).min), 0xFFFFFFFF
PLACES = (MOST, CARDS, BLOCKS)
PAGE = np.dtype([("bars", FLOAT, PLACES), ("scores", FLOAT, PLACES), ("words", np.uint32, PLACES)])
POST = np.dtype([("turn", np.uint32), ("through", np.uint32), ("spare", np.uint32, 62), ("pages", PAGE, 2)])
assert POST.itemsize == 123136
ORDER = (np.arange(BLOCKS)[:, None] + BLOCKS * np.arange(COLUMNS // BLOCKS)).ravel()  # a card's words as the codes have them: every block's behind each other
PLACE = np.argsort(ORDER)
LIVE = [min(COLUMNS, WORDS - r * COLUMNS) for r in range(CARDS)]


def last_rows(file: Path, pack: Pack) -> np.ndarray:
    """What the head gets: the captured streams behind the last layer, mixed."""
    wide = np.load(file)["rows"][3].reshape(-1, 4, HIDDEN).astype(FLOAT)
    w = {"norm": pack.half("hyper_connection_mixer.hc_norm.weight"), "down": pack.half("hyper_connection_mixer.input_mix_weight_down.weight"), "up": pack.half("hyper_connection_mixer.input_mix_weight_up.weight")}
    w = {"norm": w["norm"].reshape(4, HIDDEN), "down": w["down"].reshape(256, 8192), "up": w["up"].reshape(8192, 256), "block": np.zeros((4, 8192), HALF)}
    return mixed(wide, np.zeros((len(wide), 4), FLOAT), np.zeros((len(wide), HIDDEN)), w)["hidden"].astype(HALF)


def coded(matrix: np.ndarray, silent: tuple[int, ...] = (), before: tuple[np.ndarray, ...] | None = None) -> tuple[np.ndarray, ...]:
    """The words with their codes and scales; of words that were coded before, only the strips are made anew in which one has changed."""
    if before is None:
        return matrix.copy(), *encode(matrix[ORDER], 6)
    old, codes, scales = before
    strips = np.unique(PLACE[(matrix != old).any(1)] // 8)
    words = ORDER[(strips[:, None] * 8 + np.arange(8)).ravel()]
    codes[strips], scales[PLACE[words]] = encode(matrix[words], 6, tuple(int(np.flatnonzero(words == w)[0]) for w in silent))
    return matrix, codes, scales


class Head:
    """A rank with its words."""

    def __init__(self, card: Card, kind: Kind, rank: int, matrix: np.ndarray, codes: np.ndarray, scales: np.ndarray) -> None:
        self.card, self.kind, self.rank, self.codes, self.scales = card, kind, rank, codes, scales
        self.on = {k: Room(card, v) for k, v in (("matrix", matrix), ("codes", self.codes.reshape(COLUMNS, -1)), ("scales", self.scales))}
        self.posts = [Room(card, np.zeros(POST.itemsize, np.uint8)) for _ in range(CARDS)]
        self.state, self.turn = Room(card, np.zeros(256, np.uint8)), 0
        self.said = self.read(codes)

    @staticmethod
    def read(codes: np.ndarray) -> np.ndarray:
        """The codes as numbers, in the words' own order."""
        high, low = np.ascontiguousarray(codes[:, :, :512]).view(np.uint32), np.ascontiguousarray(codes[:, :, 512:]).view(np.uint32)
        high = high.reshape(-1, HIDDEN // 128, 4, 8, 4)  # [strip][step][quarter][word][four words of eight codes]
        low = low.reshape(-1, HIDDEN // 128, 4, 8, 2)
        out = np.empty((COLUMNS, HIDDEN), np.int8)
        order = [0, 2, 4, 6, 1, 3, 5, 7]
        for part in range(4):
            for i, place in enumerate(order):
                four = high[..., part] >> np.uint32(4 * i) & np.uint32(15)
                two = low[..., part // 2] >> np.uint32(part % 2 * 8 + 2 * (i % 4) + 16 * (i // 4)) & np.uint32(3)
                value = (four << np.uint32(2) | two).astype(np.int16) - 32  # [strip][step][quarter][word]
                for quarter in range(4):
                    at = quarter * (HIDDEN // 4) + np.arange(HIDDEN // 128) * 32 + part * 8 + place
                    out[ORDER.reshape(-1, 8)[:, :, None], at] = value[:, :, quarter].transpose(0, 2, 1)
        return out

    def scores(self, rows: np.ndarray) -> np.ndarray:
        """All products in full, as the program before has them."""
        out = []
        for at in range(0, len(rows), ROWS):
            some = rows[at : at + ROWS]
            room, best = Room(self.card, np.full((len(some), COLUMNS), 7, FLOAT)), Room(self.card, np.zeros(len(some), np.int32))
            self.kind.door("greedy_half", rows=len(some), columns=COLUMNS, first=self.rank * COLUMNS, input=Room(self.card, some), matrix=self.on["matrix"], scores=room, best=best)()
            self.card.wait()
            out.append(room.get())
        return np.concatenate(out)

    def run(self, rows: np.ndarray, others: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """One launch. `others`: a page with what all ranks tell; gives what this one tells, and the words."""
        n, page = len(rows), self.turn % 2
        mine = np.zeros(1, POST)
        mine["turn"] = self.turn
        for key in PAGE.names:
            mine["pages"][key][0, page, :n] = others[key][:n]
            mine["pages"][key][0, page, :n, self.rank] = 0
            mine["pages"][key][0, 1 - page] = 3  # what the turn before has left
        for k, post in enumerate(self.posts):
            post.put((mine if k == self.rank else np.zeros(1, POST)).view(np.uint8))
        best = Room(self.card, np.full(n, 12345, np.int32))
        self.kind.door("qwen_sift", rank=self.rank, rows=n, columns=LIVE[self.rank], state=self.state, input=Room(self.card, rows), best=best, **self.on, **{f"post{k}": p for k, p in enumerate(self.posts)})()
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
        return told[0], best.get()


def check(ranks: list[Head], rows: np.ndarray, full: np.ndarray, sizes: tuple[int, ...]) -> int:
    """`full`: all products, [row][word] over four cards. Gives how many of these rows were looked at."""
    done = 0
    looks = [(rows.astype(FLOAT) @ r.said.astype(FLOAT).T) * r.scales[PLACE, 0] for r in ranks]
    while done < len(rows):
        for n in sizes:
            some = rows[done : done + n]
            if not len(some):
                break
            n, all_ = len(some), np.zeros((), PAGE)
            for key, value in (("bars", LEAST), ("scores", LEAST), ("words", 1)):
                all_[key][:n] = value
            for keys in (("bars",), ("scores", "words")):
                said = [r.run(some, all_)[0] for r in ranks]
                for key in keys:
                    for r, one in zip(ranks, said):
                        all_[key][:n, r.rank] = one[key][:n, r.rank]
            for r in ranks:
                told, best = r.run(some, all_)
                assert same(told["bars"][:n, r.rank], all_["bars"][:n, r.rank]) and same(told["scores"][:n, r.rank], all_["scores"][:n, r.rank]) and same(told["words"][:n, r.rank], all_["words"][:n, r.rank]), "a second launch tells something else"
                for i in range(n):
                    mine = full[done + i]
                    want = -1 if not np.isfinite(mine).all() else int(mine[:WORDS].argmax())
                    assert best[i] == want, f"rank {r.rank}, {n} rows, row {done + i}: word {best[i]} and not {want}"
                    if want >= 0:
                        first_and_last(r, i, mine[r.rank * COLUMNS :][:COLUMNS], looks[r.rank][done + i], all_)
            done += n
    return done


def first_and_last(r: Head, i: int, mine: np.ndarray, look: np.ndarray, said: np.ndarray) -> None:
    """What each block told of a row."""
    live = np.arange(COLUMNS) < LIVE[r.rank]
    of = lambda a, none: np.where(live, a, none).reshape(-1, BLOCKS).T  # noqa: E731  [block][word of the block]
    score, look = of(mine, -np.inf), of(look, -np.inf)
    bars, scores, words = (said[k][i, r.rank] for k in ("bars", "scores", "words"))
    top = look.max(1, keepdims=True)
    near = look >= np.where(top > 65000, 65000, top - np.abs(top) * 2.0**-9 - 2.0**-22)  # what is alike when it is written down as a half
    assert ((score == bars[:, None]) & near).any(1).all(), f"rank {r.rank}, row {i}: a bar that is not of a word that looks best"
    bar, best = said["bars"][i].max(), score.argmax(1)
    high = score.max(1) >= bar
    assert (words >= 1).all() and (words <= WORDS).all()
    word = words.astype(np.int64) - 1 - r.rank * COLUMNS
    assert (word % BLOCKS == np.arange(BLOCKS)).all() and (mine[word] == scores).all(), "a score that is not its word's"
    assert (word[high] == best[high] * BLOCKS + np.arange(BLOCKS)[high]).all(), f"rank {r.rank}, row {i}: a block has a better word"
    assert (scores >= bars).all()


def hard(matrices: list[np.ndarray], rows: np.ndarray) -> tuple[np.ndarray, list[tuple[int, ...]], list[str]]:
    """Changes some words, and gives rows for which these matter; and each card's words whose codes are to be 0."""
    out, names, dice = [], [], np.random.default_rng(5)
    real = rows.astype(FLOAT)

    def towards(row: np.ndarray, share: float) -> np.ndarray:
        noise = dice.standard_normal(HIDDEN, FLOAT)
        return (1.2 * (share * row / np.linalg.norm(row) + np.sqrt(1 - share * share) * noise / np.linalg.norm(noise))).astype(HALF)

    def put(what: np.ndarray, *words: int) -> None:
        for w in words:
            matrices[w // COLUMNS][w % COLUMNS] = what

    def row(name: str, x: np.ndarray) -> None:
        names.append(name), out.append(x.astype(HALF))

    put(towards(real[3], .6), 200123, 100000, 62080 + 7, 62080 + 7 + 80, 62080 + 7 + 8 * 80, 190000)
    row("equal words on four cards, in one strip and in one block", real[3])
    put(towards(real[4], .5), *range(70000, 73000))
    row("3,000 equal words", real[4])
    put(towards(real[5], .6), 0), row("the first word", real[5])
    put(towards(real[6], .6), WORDS - 1), row("the last word", real[6])
    put(towards(real[7], .7), *range(WORDS, CARDS * COLUMNS)), row("words behind the last one would be the best", real[7])
    put(towards(real[8], .8), 40000), put(towards(real[8], .9), 130000), row("a word whose codes are all 0, better than a very good one", real[8])
    for x in real[14:].astype(np.float64):
        code = np.clip(np.rint(x / np.sqrt(np.square(x).mean()) * 7), -31, 31)
        code[np.abs(x).argmax()] = 31 * np.sign(x[np.abs(x).argmax()])  # so that the search for a scale finds 1/256
        more, at = code.copy(), np.flatnonzero((np.abs(code) > 3) & (np.abs(code) < 9))[0]
        more[at] += np.sign(x[at])
        low, high = code @ x / 256, more @ x / 256
        if HALF(low) == HALF(high) and HALF(high) + 1e-4 * np.linalg.norm(x) * np.linalg.norm(more / 256) < low:
            break
    else:
        raise AssertionError("no row for two words between which only the rounding of a look stands")
    put(code / 256, 62080 + 100 * 80 + 5), put(more / 256, 62080 + 200 * 80 + 5)
    row("the second of two words that are their codes, alike as halves and both below the first one's score", x)
    row("zeros", np.zeros(HIDDEN))
    row("numbers that a half hardly holds", real[9] * 2.0**-16)
    row("numbers as large as a half can be", np.sign(real[10]) * 65000)
    row("no number", np.where(np.arange(HIDDEN) == 100, np.nan, real[11]))
    row("more than any number", np.where(np.arange(HIDDEN) == 2047, np.inf, real[12]))
    row("against all words", -real[13])
    return np.array(out), [(), (), (130000 - 2 * COLUMNS,), ()], names


def main(libs: Path, file: Path, folder: Path) -> None:
    packs, card = [Pack(folder / f"rank{r}.hpk") for r in range(CARDS)], Card(0)
    print(card.name, flush=True)
    kind, rows = Kind(card, libs, "head"), last_rows(file, packs[0])
    matrices = [np.array(p.half("lm_head.weight")) for p in packs]
    pool = ThreadPoolExecutor(CARDS)
    codes = list(pool.map(coded, matrices))
    ranks = [Head(card, kind, r, *of) for r, of in enumerate(codes)]
    full = np.concatenate([r.scores(rows) for r in ranks], 1)
    for row in (0, 77):
        assert same(full[row], np.concatenate([in_full(rows[row], m) for m in matrices])), "the program before this one adds up in another order"
    n = check(ranks, rows, full, (16, 8, 1, 3, 12))
    print(f"{n} real rows, the best word of each on four cards, in launches of 1 to 16", flush=True)
    more, silent, names = hard(matrices, rows)
    for r in ranks:
        for room in (*r.on.values(), *r.posts, r.state):
            room.free()
    codes = list(pool.map(coded, matrices, silent, codes))
    ranks = [Head(card, kind, r, *of) for r, of in enumerate(codes)]
    more = np.concatenate([more, rows[: MOST - len(more)]])
    full = np.concatenate([r.scores(more) for r in ranks], 1)
    for i, name in enumerate(names):
        check(ranks, more[i : i + 1], full[i : i + 1], (1,))
        print("right:", name, flush=True)
    check(ranks, more, full, (16,))
    print("PASS")


def times(file: Path, folder: Path, specs: list[str]) -> None:
    card, pack = Card(0), Pack(folder / "rank0.hpk")
    x, matrix = last_rows(file, pack), np.array(pack.half("lm_head.weight"))
    codes, scales = encode(matrix[ORDER], 6)
    room = lambda *shape, kind=FLOAT: Room(card, np.zeros(shape, kind))  # noqa: E731
    hidden, on = Room(card, x[:32]), {k: Room(card, v) for k, v in (("matrix", matrix), ("codes", codes.reshape(COLUMNS, -1)), ("scales", scales))}
    post, state, best, scores = room(POST.itemsize + 4096, kind=np.uint8), room(256, kind=np.uint8), room(MOST, kind=np.int32), room(ROWS, COLUMNS)
    labels, goes = [], []
    for spec in specs:
        name, _, rest = spec.partition("=")
        libs, _, n = rest.partition(":")
        n, kind = int(n or 8), Kind(card, Path(libs), "head")
        if name.startswith("old"):
            line = [kind.door("greedy_half", rows=min(ROWS, n - at), columns=COLUMNS, first=0, input=hidden.at + at * 4096, matrix=on["matrix"], scores=scores, best=best) for at in range(0, n, ROWS)]
        else:  # the card is told its own words as those of the three others
            line = [kind.door("qwen_sift", rank=0, rows=n, columns=COLUMNS, state=state, input=hidden, best=best, **on, **{f"post{k}": post.at + k * BLOCKS * 4 for k in range(CARDS)})]
        labels.append(f"{name} {n} rows"), goes.append(record(card, line))
    laps = []
    for _ in range(17):
        row = []
        for go in goes:
            card.wait()
            time.sleep(0.008)
            row.append(card.microseconds(go, 1))
        laps.append(row)
    laps = np.array(laps[1:])
    for i, name in enumerate(labels):
        print(f"{name:20} {np.median(laps[:, i]):7.1f} us ({laps[:, i].min():.1f} to {laps[:, i].max():.1f})", flush=True)
    assert not state.get().any(), "a fault"


if __name__ == "__main__":
    if sys.argv[4:5] == ["--times"]:
        times(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[5:])
    else:
        main(*(Path(p) for p in sys.argv[1:4]))
