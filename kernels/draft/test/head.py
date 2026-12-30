# SPDX-License-Identifier: Apache-2.0
"""head.py OURS [OLD] DATA [--times]: the head in five bits and the words that come of it, beside the full head's.

OURS holds libhoneypot_draft.so, DATA vocabulary.npy (the published head, input by input, in halves) and residuals.npz (vocabulary_inputs.py).
Every one of the four cards' quarters is tried on one card; the other three have already written their mails. Expected values: the full
scores are spark_logits', the words are the largest of them over all 129,280, found here. The rows are real ones; from them others are made
whose two best words are nearly alike, and some without any word that stands out. In this head the word for a picture's row speaks louder than
the first row's own word, and nobody may say it. --times: old and new by turns, on a V100."""
from __future__ import annotations

import ctypes as C
import statistics
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[2] / "test"))
from card import Card, Kind, Room  # noqa: E402

HIDDEN, WORDS, QUARTER, HALF = 5120, 129280, 32320, np.float16
BOX, EMPTY, NOBODY = 1280, 0x7F7F7F7F, 0x7FFFFFFF
PICTURE = 129264  # <｜deepseek_image｜>


def noise(seed: int, place: int) -> np.ndarray:
    """The draw's noise for every word: a uniform in the middle of each 23-bit bucket (coupled_draw.py of the vLLM build)."""
    u = lambda v: np.atleast_1d(np.asarray(v, np.uint32))  # noqa: E731  (arrays, for older numpy makes 64 bits of single numbers)

    def mix(x: np.ndarray) -> np.ndarray:
        x = (x ^ (x >> u(16))) * u(0x7FEB352D)
        x = (x ^ (x >> u(15))) * u(0x846CA68B)
        return x ^ (x >> u(16))

    with np.errstate(over="ignore"):
        high = mix(u((seed >> 32) ^ 0x9E3779B9))
        row = mix(mix(u(seed & 0xFFFFFFFF) ^ high) ^ u(place))
        h = mix(mix(row ^ np.arange(WORDS, dtype=np.uint32)) ^ (row + u(0x6A09E667)))
    return -np.log(-np.log(((h >> 9).astype(np.float32) + 0.5) / 8388608))


def rows_of(data: Path, head: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Rows as spark_head leaves them: six of the target, five of the drafter; thirty whose two best words are a hair apart; seven at random."""
    d = np.load(data / "residuals.npz")
    normal = lambda x, w: x / np.sqrt(np.square(x).mean(1, keepdims=True)) * w  # noqa: E731
    real = np.concatenate([normal(d["target"], d["norm"]), normal(d["draft"], d["final"])]).astype(np.float32)
    near = []
    for i in range(30):
        x = real[i % len(real)].copy()
        s = x @ head
        a, b = np.argsort(s)[-2:]
        way = head[:, b] - head[:, a]
        near.append(x - way * ((s[b] - s[a] + rng.uniform(-0.1, 0.1)) / (way @ way)))
    loose = [real[i] * rng.choice([-1, 1], HIDDEN) for i in range(7)]
    return np.concatenate([real, np.stack(near), np.stack(loose)]).astype(HALF)


def without(scores: np.ndarray, word: int) -> np.ndarray:
    """The scores when nobody may say this word. -1: every word may be said."""
    out = scores.copy()
    if word >= 0:
        out[:, word] = -np.inf
    return out


def woven(rows: np.ndarray) -> np.ndarray:
    """Rows as spark_scan and spark_sift read them: eight inputs of row 0, the same of row 1, and so on. What is not there is not a number."""
    eight = np.full((8, HIDDEN), np.nan, HALF)
    eight[: len(rows)] = rows
    return np.ascontiguousarray(eight.reshape(8, 640, 8).transpose(1, 0, 2))


def chained(words: np.ndarray) -> np.ndarray:
    """Full numbers [n, 5120] as spark_sift reads them: of the half h of a word's links, lanes 8 c + i of a warp have the inputs i, i + 8 ... of
    the links 80 c to 80 c + 79, sixteen bytes a lane and load."""
    links = words.reshape(-1, 2, 4, 10, 8, 8)  # half, lanes, load, link, chain
    return np.ascontiguousarray(links.transpose(0, 1, 3, 2, 5, 4)).reshape(len(words), HIDDEN)


def numbers(panel: np.ndarray) -> np.ndarray:
    """The words of a panel as [32320, 5120] halves: what few.cuh says of its form, in exact arithmetic."""
    blocks = panel.reshape(1010, 80, 1344)
    low = blocks[..., :1024].copy().view(np.uint32).reshape(1010, 80, 2, 32, 4)
    high = blocks[..., 1024:1280].copy().view(np.uint32).reshape(1010, 80, 32, 2)
    byte = blocks[..., 1280:].reshape(1010, 80, 32, 2).astype(np.uint16)
    scale = (byte << 6).view(HALF).astype(np.float64)
    less = (-47.5 * scale).astype(HALF).astype(np.float64)
    out = np.empty((32320, 5120), HALF)
    word = np.array([8 * (lane >> 2 & 3) + (lane & 3) + 4 * (lane >> 4) for lane in range(32)])
    for h in range(2):
        for k in range(32):
            j, p, upper = k // 8, k % 8 // 2, k % 2
            q = low[:, :, h, :, j] >> (4 * p + 16 * upper) & 15 | (high[..., h] >> (4 * j + p + 16 * upper) & 1) << 4
            v = ((32.0 + q) * scale[..., h] + less[..., h]).astype(HALF)  # [tile, pair, lane]
            out.reshape(1010, 32, 80, 64)[:, word, :, 32 * h + k] = v.transpose(2, 0, 1).transpose(0, 1, 2)
    return out


def same(what: str, got: np.ndarray, want: np.ndarray) -> None:
    bad = np.flatnonzero(got.reshape(-1).view(np.uint8) != want.reshape(-1).view(np.uint8))
    if len(bad):
        raise AssertionError(f"{what}: {len(bad)} of {got.nbytes} bytes differ, the first at {bad[0]}")


class Quarter:
    """One card's part: the full head as it was and as spark_panel leaves it, the panel, and what all of them say of the rows."""

    def __init__(self, card: Card, draft: Kind, head: np.ndarray, rank: int, rows: np.ndarray, room: Room) -> None:
        own = np.ascontiguousarray(head[:, rank * QUARTER : (rank + 1) * QUARTER])
        self.before, self.words = Room(card, own), Room(card, own)
        self.panel, self.miss = Room(card, np.zeros((1010, 80, 1344), np.uint8)), Room(card, np.zeros(QUARTER, np.float32))
        draft.door("spark_panel", matrix=self.words, room=room, panel=self.panel, miss=self.miss)()
        card.wait()
        same(f"card {rank}, the full numbers word by word", self.words.get(), chained(own.T))
        assert not room.get().any(), "the room is not empty"
        few = numbers(self.panel.get())
        lost = np.sqrt(np.square(own.T.astype(np.float32) - few.astype(np.float32), dtype=np.float32).sum(1, dtype=np.float64))
        whole, miss = np.sqrt(np.square(own.T, dtype=np.float32).sum(1, dtype=np.float64)), self.miss.get()
        assert (miss >= lost + 7e-4 * whole).all() and (miss <= 1.003 * (lost + 7e-4 * whole)).all(), "the bound is not the distance"
        assert np.median(lost / whole) < 0.045, f"five bits, and {np.median(lost / whole):.3f} of a word is lost"
        self.full, rough = np.empty((len(rows), QUARTER), HALF), np.empty((len(rows), QUARTER), HALF)
        self.barred = PICTURE - rank * QUARTER if rank == PICTURE // QUARTER else -1
        for at in range(0, len(rows), 6):
            x, out = Room(card, rows[at : at + 6]), Room(card, np.full((6, QUARTER), 77, HALF))
            sizes = (6, 6, 1 + at // 6 % 5)
            some = [Room(card, woven(rows[at : at + n])) for n in sizes]
            draft.door("spark_logits", rows=6, columns=QUARTER, input=x, matrix=self.before, output=out)()
            card.wait()
            self.full[at : at + 6] = out.get()
            for n, there, barred in zip(sizes, some, (-1, self.barred, (at * 1117 + rank) % QUARTER)):
                out.put(np.full((6, QUARTER), 77, HALF))
                draft.door("spark_scan", rows=n, barred=barred, input=there, panel=self.panel, output=out)()
                card.wait()
                got = out.get()
                assert (got[n:] == 77).all(), "a missing row was written"
                if there is some[0]:
                    six = got
                    rough[at : at + 6] = got
                else:
                    same(f"card {rank}, {n} rows as beside six, and nobody says {barred}", got[:n], without(six[:n], barred))
            for r in (x, out, *some):
                r.free()
        wide = rows.astype(np.float32)
        exact = wide @ few.astype(np.float32).T
        assert np.abs(exact - rough).max() < 0.02, f"a scan is off by {np.abs(exact - rough).max()}"
        gap, most = np.abs(self.full.astype(np.float32) - rough), np.linalg.norm(wide, axis=1)[:, None] * miss
        most = most + np.abs(rough) / 1024
        assert (gap <= most).all(), "a score misses by more than its bound"
        print(f"card {rank}: {np.median(lost / whole):.4f} of a word lost; a score misses by {gap[:11].std():.4f}, at most {gap.max():.3f}; bound {most[:11].mean():.2f}, never more than {(gap / most).max():.3f} of it")
        self.rough = without(rough, self.barred)
        self.before.free()


def packets(values: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """Two rows a packet of 16 bytes: value, word, value, word. A row that is not there: 0, 0."""
    n = (len(values) + 1) // 2
    out = np.zeros(4 * n, np.uint32)
    out[0 : 2 * len(values) : 2], out[1 : 2 * len(values) : 2] = values.astype(np.float32).view(np.uint32), ids.astype(np.uint32)
    return out


def box(epoch: int, sent: dict[int, np.ndarray]) -> np.ndarray:
    words = np.full(BOX // 4, EMPTY, np.uint32)
    words[:4] = [epoch, 0, 0, 0]
    words[260:] = 0
    for rank, p in sent.items():
        at = 4 + (epoch * 4 + rank) * 32
        words[at : at + len(p)] = p
    return words


def alike(what: str, got: np.ndarray, want: np.ndarray) -> None:
    """Two boxes: every word the same, but for the last bit of a value: the noise is a logarithm, and the card's may round another way."""
    values = np.zeros(len(got), bool)
    values[4:260:2] = True
    values &= want != EMPTY
    same(what, np.where(values, 0, got), np.where(values, 0, want))
    a, b = got[values].view(np.float32), want[values].view(np.float32)
    assert (np.abs(a - b) <= 1e-6 * np.abs(b)).all(), f"{what}: {np.abs(a - b).max()} beside a value"


def best(values: np.ndarray, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Row by row the largest value, the lowest word on a tie. values [rows, n], ids [n] or [rows, n]."""
    where = values.argmax(1)
    return values[np.arange(len(values)), where], np.broadcast_to(ids, values.shape)[np.arange(len(values)), where]


def weave(card: Card, draft: Kind, data: Path) -> None:
    """spark_head's two orders hold the same numbers."""
    d = np.load(data / "residuals.npz")
    for x, w in ((d["target"], d["norm"]), (d["draft"], d["final"])):
        x, w = x.astype(np.float32), w.astype(np.float32)
        out = [Room(card, np.full(s, np.nan, HALF)) for s in ((len(x), HIDDEN), (640, 8, 8))]
        for room, name in zip(out, ("output", "woven")):
            draft.door("spark_head", rows=len(x), input=(a := Room(card, x)), norm=(b := Room(card, w)), projection=None, trust=None, **{"output": None, "woven": None, name: room})()
            card.wait()
            a.free(), b.free()
        same(f"{len(x)} rows woven", out[1].get(), woven(out[0].get()))


def main() -> None:
    ours, *_, data = (Path(a) for a in sys.argv[1:] if a != "--times")  # check.sh names the reference's programs too: there is none for this
    card = Card(0)
    print(card.name)
    draft, rng = Kind(card, ours, "draft"), np.random.default_rng(41)
    weave(card, draft, data)
    head, d = np.load(data / "vocabulary.npy"), np.load(data / "residuals.npz")
    head[:, PICTURE] = head[:, (d["target"][0] * d["norm"] @ head.astype(np.float32)).argmax()] * HALF(1.25)
    rows = rows_of(data, head.astype(np.float32), rng)
    room = Room(card, np.zeros((QUARTER, HIDDEN), HALF))
    four = [Quarter(card, draft, head, rank, rows, room) for rank in range(4)]
    room.free()
    full, rough = (np.concatenate([getattr(q, n) for q in four], 1).astype(np.float32) for n in ("full", "rough"))
    assert (full.argmax(1) == PICTURE).sum() >= 3, "no row would say a picture's word: nothing to bar"
    full = without(full, PICTURE)
    changed = (full.argmax(1) != rough.argmax(1)).sum()
    assert changed >= 5, "in five bits the same word wins in nearly every row: nothing to find"
    work = Room(card, np.zeros(838800, np.uint8))
    cases, opened, several = 0, [], 0
    for at in range(0, len(rows), 6):
        x = Room(card, woven(rows[at : at + 6]))
        for case, (temperature, count) in enumerate(((0.0, 6), (0.7, 6), (1.0, 1 + at // 6 % 5), (0.05, 6))):
            key, first = int(rng.integers(0, 2**63)), int(rng.integers(0, 2**20))
            places = np.arange(first, first + count, dtype=np.int64)
            n = np.arange(at, at + count)
            extra = np.stack([noise(key, int(p) + 1) for p in places]) if temperature else 0
            value = lambda s: (s / np.float32(temperature) + extra).astype(np.float32) if temperature else s  # noqa: E731
            f, few = value(full[n]), value(rough[n])
            want_value, want = best(f, np.arange(WORDS))
            # What each card tells the others: the full score of its best few-bit word, then the best that it has made.
            ids = np.stack([few[:, r * QUARTER : (r + 1) * QUARTER].argmax(1) + r * QUARTER for r in range(4)], 1)
            one = np.take_along_axis(f, ids, 1)
            sure = best(np.sort(one, 1)[:, ::-1], ids)[0]
            known = [min(int(w) for v, w in zip(one[r], ids[r]) if v == sure[r]) for r in range(count)]
            several += int((want != np.array(known)).sum())
            right = int(rng.integers(0, count))  # so many guesses hold, the next one does not, those behind it would again
            drafts = np.concatenate([[7], want[:-1]]).astype(np.int32)
            drafts[right + 1 : right + 2] ^= 1
            for rank in range(4):
                q, epoch = four[rank], (cases + rank) % 2
                mine, my = best(f[:, rank * QUARTER : (rank + 1) * QUARTER], np.arange(rank * QUARTER, (rank + 1) * QUARTER))
                second = {}
                for r in range(4):
                    v, w = best(f[:, r * QUARTER : (r + 1) * QUARTER], np.arange(r * QUARTER, (r + 1) * QUARTER))
                    ahead = (v > sure) | ((v == sure) & (w < known))
                    second[r] = packets(np.where(ahead, v, sure), np.where(ahead, w, known))
                begin = {r: packets(one[:, r], ids[:, r]) for r in range(4)}
                mails = []
                for r in range(4):
                    sent = lambda all_: {k: v for k, v in all_.items() if k != rank} if r == rank else {}  # noqa: E731
                    mails.append(Room(card, np.concatenate([box(epoch, sent(begin)), box(1 - epoch, sent(second))])[: 2320 // 4]))
                counts, status = Room(card, np.zeros(5, np.uint32)), Room(card, np.zeros(1, np.uint32))
                tokens, kept = Room(card, np.full(6, 5, np.int64)), Room(card, np.zeros(1, np.int32))
                few_bits = Room(card, q.rough[at : at + 6])
                rooms = [counts, status, tokens, kept, few_bits, *mails]
                rooms += [t := Room(card, np.array([temperature], np.float32)), k := Room(card, np.array([key], np.uint64)), p := Room(card, places), g := Room(card, drafts)]
                draft.door("spark_sift", status=status, rank=rank, rows=count, **{f"mail{i}": m for i, m in enumerate(mails)}, input=x, rough=few_bits, words=q.words, miss=q.miss,
                           temperature=t, key=k, positions=p, drafts=g, counts=counts, room=work, tokens=tokens, kept=kept)()
                card.wait()
                what = f"rows {at} to {at + count - 1}, T {temperature}, card {rank}"
                assert not status.get().any(), f"{what}: it reports a fault"
                same(f"{what}, words", tokens.get()[: right + 1], want[: right + 1].astype(np.int64))
                assert (tokens.get()[right + 1 : count] == -1).all() and (tokens.get()[count:] == 5).all(), f"{what}: the words behind the last"
                assert kept.get()[0] == right + 1, f"{what}: {kept.get()[0]} kept, not {right + 1}"
                for r, mail in enumerate(mails):
                    lies = mail.get().view(np.uint32)
                    for part, (e, own) in enumerate(((epoch, begin), (1 - epoch, second))):
                        w = np.concatenate([lies, np.zeros(BOX // 2 - len(lies), np.uint32)]).reshape(2, -1)[part]
                        after = box(e, {}) if r == rank else box(e, {rank: own[rank]})
                        if r == rank:
                            after[0] = e ^ 1
                        alike(f"{what}, mail {part + 1} of card {r}", w, after)
                opened.append(int(counts.get()[3]))
                for r in rooms:
                    r.free()
                cases += 1
        x.free()
    assert several >= 10, "the best few-bit word was the word nearly always: the second exchange was not tried"
    print(f"PASS  {cases} draws of up to six rows, every word the full head's; open words a card: median {statistics.median(opened)}, most {max(opened)}; in {several} rows the best few-bit word was not the word")
    if "--times" in sys.argv:
        times(card, draft, four[0], rows[:6], head)
    print("ALL HELD")


def laps(card: Card, what: str, old: Callable[[], None], new: Callable[[], None], times: int = 40) -> None:
    pairs = [(card.microseconds(old, times), card.microseconds(new, times)) for _ in range(9)][1:]
    a, b = (statistics.median(p[i] for p in pairs) for i in (0, 1))
    gains = [x - y for x, y in pairs]
    print(f"TIME  {what}: {a:.2f} -> {b:.2f} us, {statistics.median(gains):+.2f} less (laps {min(gains):+.2f} to {max(gains):+.2f})")


def times(card: Card, draft: Kind, q: Quarter, rows: np.ndarray, head: np.ndarray) -> None:
    """Card 0 has the most open words. The others' mails say what they would say at T = 0."""
    whole = Room(card, np.ascontiguousarray(head[:, :QUARTER]))
    x, weave, scores, few = Room(card, rows), Room(card, woven(rows)), Room(card, q.full[:6]), Room(card, q.rough[:6])
    zeros = lambda n, kind: Room(card, np.zeros(n, kind))  # noqa: E731
    for n in (6, 5, 3, 1):
        laps(card, f"{n} rows, the full head against five bits", draft.door("spark_logits", rows=n, columns=QUARTER, input=x, matrix=whole, output=scores),
             draft.door("spark_scan", rows=n, barred=q.barred, input=weave, panel=q.panel, output=few))
    for n in (6, 3, 1):
        sent = {r: packets(np.full(n, -1.0), np.full(n, r * QUARTER)) for r in range(1, 4)}
        ready = Room(card, np.concatenate([box(0, sent), box(0, sent)])[: 2320 // 4])
        mails = [Room(card, np.zeros(2320, np.uint8)) for _ in range(4)]
        counts, status, tokens, kept = zeros(5, np.uint32), zeros(1, np.uint32), zeros(6, np.int64), zeros(1, np.int32)
        common = dict(temperature=zeros(1, np.float32), key=zeros(1, np.uint64), positions=zeros(6, np.uint64), drafts=zeros(6, np.int32), tokens=tokens, kept=kept)
        blank, work, scratch, arrived = zeros(5, np.uint32), zeros(838800, np.uint8), zeros(6 * 16 * 2, np.int32), zeros(1, np.int32)

        def refill() -> None:
            for to, from_, size in ((mails[0], ready, 2320), (counts, blank, 20)):
                card("cuMemcpyDtoDAsync_v2", C.c_uint64(to.at), C.c_uint64(from_.at), C.c_size_t(size), card.queue)

        old = draft.door("spark_verify_four", rows=n, dead=-1, rank=0, **{f"box{i}": m for i, m in enumerate(mails)}, logits=scores, scratch=scratch, arrived=arrived, **common)
        new = draft.door("spark_sift", status=status, rank=0, rows=n, **{f"mail{i}": m for i, m in enumerate(mails)}, input=weave, rough=few, words=q.words, miss=q.miss, counts=counts, room=work, **common)
        alone = min(card.microseconds(refill, 40) for _ in range(5))
        laps(card, f"{n} rows, the words of all scores against the open ones ({alone:.2f} us of each fill the mails)", lambda: (refill(), old()), lambda: (refill(), new()))
        print(f"      {counts.get()[3]} open words")
        assert not status.get().any()


if __name__ == "__main__":
    main()
