#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Nano's head by codes of a few bits: head_sift gives the best word of each row and its score to the last bit as the full search does, head_guess the words that its rule names.

  head_sift.py PRESENT [--card 0] [--pack PACK --recorded ROUNDS [--reduced M768]] [--time]

The full search is worked out here in FP32, product for product in the order of the program, and for many rows taken from head_shortlist, which is held against that first. PACK: rank*.hpk of a
pack for four cards; ROUNDS: recorded rounds of the drafter (eight numbers and three rows of 3,072 halves each); M768: its reduced basis.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from card import Card, Kind, Room

WORDS, WIDTH, REDUCED, SLOTS, BLOCKS = 65536, 3072, 768, 128, 80
NOBODY = 0xFFFFFFFF
SILENT = 45678  # a word whose codes are all zero


def encode(matrix: np.ndarray, bits: int, silent: tuple[int, ...] = ()) -> tuple[np.ndarray, np.ndarray]:
    """The codes as the program reads them, and for each word its scale and the length of what they get wrong with the margin for the program's own rounding. The codes of a silent word are all zero:
    only the length says that it may be the best."""
    words, width = matrix.shape
    most = 2 ** (bits - 1) - 1
    codes = np.zeros((words // 8, width // 128, 768 if bits == 6 else 512), np.uint8)
    scales = np.zeros((words, 2), np.float32)
    for at in range(0, words, 4096):
        full = matrix[at : at + 4096].astype(np.float32)
        peak = np.maximum(np.abs(full).max(1, keepdims=True), 1e-30)
        best = np.full((len(full), 1), np.inf)
        kept, scale = np.zeros_like(full), np.zeros((len(full), 1), np.float32)
        for part in np.array([1 + 0.5 / most, 1.0, 0.85, 0.75, 0.65, 0.55], np.float32):  # with the first one the largest input is the largest code
            step = (peak * part / (most + 0.5)).astype(np.float32)
            code = np.clip(np.rint(full / step), -most, most)
            wrong = np.square(full.astype(np.float64) - code.astype(np.float64) * step.astype(np.float64)).sum(1, keepdims=True)
            better = wrong < best
            best, kept, scale = np.where(better, wrong, best), np.where(better, code, kept), np.where(better, step, scale)
        for word in silent:
            if at <= word < at + len(full):
                kept[word - at], best[word - at] = 0, np.square(full[word - at].astype(np.float64)).sum()
        scales[at : at + 4096, 0] = scale[:, 0]
        scales[at : at + 4096, 1] = np.sqrt(best[:, 0]) * (1 + 1e-6) + 4e-5 * np.linalg.norm(full.astype(np.float64), axis=1)
        stored = (kept + 2 ** (bits - 1)).astype(np.uint32)  # [word][input]
        # [strip][step][quarter][word of the strip][four words of eight codes][the inputs 0 2 4 6 1 3 5 7 of these]
        by = stored.reshape(-1, 8, 4, width // 128, 4, 8).transpose(0, 3, 2, 1, 4, 5)[..., [0, 2, 4, 6, 1, 3, 5, 7]]
        low = bits - 4
        high = ((by >> low) << (4 * np.arange(8, dtype=np.uint32))).sum(-1, dtype=np.uint32)
        codes[at // 8 : at // 8 + len(by), :, :512] = np.ascontiguousarray(high).view(np.uint8).reshape(len(by), width // 128, 512)
        if low:
            place = np.array([0, 2, 4, 6, 16, 18, 20, 22], np.uint32)
            two = ((by & 3) << place).sum(-1, dtype=np.uint32)
            pairs = two[..., 0::2] | two[..., 1::2] << 8
            codes[at // 8 : at // 8 + len(by), :, 512:] = np.ascontiguousarray(pairs).view(np.uint8).reshape(len(by), width // 128, 256)
    return codes, scales


def in_full(row: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """The FP32 products of a row with these words: 32 sums, each from its first product to its last, then halves onto halves. A product of two halves is exact in FP32."""
    total = np.zeros((len(matrix), 32), np.float32)
    for j in range(0, len(row), 32):
        total += matrix[:, j : j + 32].astype(np.float32) * row[j : j + 32].astype(np.float32)
    for stride in (16, 8, 4, 2, 1):
        total[:, :stride] += total[:, stride : 2 * stride]
    return total[:, 0]


def best_of(offers: np.ndarray) -> np.ndarray:
    """Of each row's offers the greatest score, of equal ones the lowest word; the word NOBODY if one of them is no number. As [score bits, word]."""
    score, word = (offers >> np.uint64(32)).astype(np.uint32).view(np.float32), (offers & np.uint64(NOBODY)).astype(np.uint32)
    out = np.zeros((len(offers), 2), np.uint32)
    for r in range(len(offers)):
        if (word[r] == NOBODY).any() or not np.isfinite(score[r]).all():
            out[r] = 0, NOBODY
            continue
        top = score[r].max()
        out[r] = np.float32(top + 0.0).view(np.uint32), word[r][score[r] == top].min()
    return out


class Head:
    def __init__(self, card: Card, folder: Path, matrix: np.ndarray, first: int, reduced: tuple[np.ndarray, np.ndarray] | None, silent: tuple[int, ...] = ()) -> None:
        self.card, self.kind, self.first, self.matrix = card, Kind(card, folder, "head"), first, matrix
        self.codes, self.scales = encode(matrix, 6, silent)
        self.on = {"matrix": Room(card, matrix), "codes": Room(card, self.codes), "scales": Room(card, self.scales), "met": Room(card, np.zeros(1, np.uint32))}
        self.reduced = reduced
        if reduced:
            self.small, self.small_scales = encode(reduced[1], 4)
            self.on |= {"small": Room(card, self.small), "small_scales": Room(card, self.small_scales)}

    def rooms(self, rows: np.ndarray, ask: np.ndarray) -> dict[str, Room]:
        n = len(ask)
        return {"input": Room(self.card, rows), "ask": Room(self.card, ask.astype(np.int32)), "bars": Room(self.card, np.full((n, BLOCKS), np.nan, np.float32)),
                "offers": Room(self.card, np.full((n, SLOTS), 7, np.uint64)), "wide": Room(self.card, np.full((n, WORDS // 64), 7, np.uint64))}

    def sift(self, a: dict[str, Room], n: int, count: int):
        on = self.on
        return self.kind.door("sift", rows=n, count=count, first=self.first, ask=a["ask"], input=a["input"], codes=on["codes"], scales=on["scales"], matrix=on["matrix"], bars=a["bars"], met=on["met"], offers=a["offers"])

    def full(self, a: dict[str, Room], n: int, count: int):
        return self.kind.door("shortlist", rows=n, count=count, columns=WORDS, first=self.first, ask=a["ask"], input=a["input"], matrix=self.on["matrix"], offers=a["wide"])

    def guess(self, a: dict[str, Room], n: int):
        return self.kind.door("guess", rows=n, first=self.first, input=a["input"], projected=a["projected"], codes=self.on["small"], scales=self.on["small_scales"], matrix=self.on["matrix"], offers=a["offers"])


class Said:
    bad = 0

    def __call__(self, good: bool, what: str, more: str = "") -> None:
        self.bad += not good
        print(("good " if good else "FAIL ") + what + (f": {more}" if more else ""), flush=True)


def made_up(random: np.random.Generator) -> tuple[np.ndarray, np.ndarray, dict[int, str]]:
    """Words and rows with everything in them that a search by codes could get wrong."""
    matrix = (random.standard_normal((WORDS, WIDTH), np.float32) / np.sqrt(WIDTH)).astype(np.float16)
    rows = random.standard_normal((40, WIDTH), np.float32).astype(np.float16)
    names: dict[int, str] = {}

    def towards(row: int, share: float) -> np.ndarray:
        way = rows[row].astype(np.float32)
        return (share * way / np.linalg.norm(way) + np.sqrt(1 - share * share) * random.standard_normal(WIDTH, np.float32) / np.sqrt(WIDTH)).astype(np.float16)

    matrix[40000] = matrix[123] = matrix[65535] = towards(0, 0.4)
    names[0] = "three equal words in three parts"
    matrix[[9, 10, 11]] = towards(1, 0.4)
    names[1] = "three equal words in a strip"
    near = towards(2, 0.4)
    for i, word in enumerate((64000, 30001, 30002, 5)):
        matrix[word] = near
        matrix[word, 17 + i] = np.nextafter(near[17 + i], np.float16(np.inf if rows[2, 17 + i] > 0 else -np.inf), dtype=np.float16)
    names[2] = "four words a last bit apart"
    many = towards(3, 0.3)
    matrix[20000:23000] = many
    names[3] = "3,000 equal words"
    matrix[0] = towards(4, 0.5)
    names[4] = "the first word"
    matrix[WORDS - 1] = matrix[65535] = towards(5, 0.5)
    names[5] = "the last word"
    rows[6] = 0
    names[6] = "a row of zeros"
    rows[7, 100] = np.nan
    names[7] = "a row with a nan"
    rows[8, 3071] = np.inf
    names[8] = "a row with an infinity"
    rows[9] = np.where(rows[9] > 0, np.float16(65504), np.float16(-65504))
    names[9] = "a row of the largest halves"
    rows[10] = (rows[10].astype(np.float32) * 1e-6).astype(np.float16)
    names[10] = "a row of the smallest halves"
    rows[11, 5] = 3000
    names[11] = "a row with one input far above the others"
    matrix[777] = 0
    matrix[778] = 0
    matrix[778, 5] = np.float16(1.5)
    names[12] = "an ordinary row"
    matrix[SILENT] = towards(13, 0.4)
    names[13] = "the best word has codes that say nothing"
    for row in range(14, 22):
        near = np.stack([towards(row, 0.4)] * 64).astype(np.float32)
        near += 0.01 / np.sqrt(WIDTH) * random.standard_normal(near.shape, np.float32)
        step = np.abs(near).max(1, keepdims=True) / 31
        matrix[row * 3000 : row * 3000 + 64] = np.rint(near / step) * step
        names[row] = "64 words much alike that their codes give exactly"
    return matrix, rows, names


def try_made_up(said: Said, card: Card, folder: Path) -> None:
    random = np.random.default_rng(3)
    matrix, rows, names = made_up(random)
    down = np.linalg.qr(random.standard_normal((WIDTH, REDUCED)))[0].T.astype(np.float32)
    table = (matrix.astype(np.float32) @ down.T).astype(np.float16)
    head = Head(card, folder, matrix, 65536, (down, table), (SILENT,))
    n = len(names)
    with np.errstate(all="ignore"):
        exact = np.array([in_full(row, matrix) for row in rows[:n]])
        want = np.zeros((n, 2), np.uint32)
        for r, score in enumerate(exact):
            want[r] = (np.float32(score.max() + 0.0).view(np.uint32), 65536 + np.flatnonzero(score == score.max())[0]) if np.isfinite(score).all() else (0, NOBODY)
    a = head.rooms(rows, np.arange(n))
    head.full(a, n, len(rows))()
    head.sift(a, n, len(rows))()
    card.wait()
    known, found = best_of(a["wide"].get()), best_of(a["offers"].get())
    said(np.array_equal(known, want), "the full search on the card is the one worked out here")
    for r in names:
        said(np.array_equal(found[r], want[r]), f"by codes, {names[r]}", f"word {want[r, 1]}, found {found[r, 1]}")
    # Any number of rows, asked for in any order, some twice.
    launches = 1
    alone: dict[int, np.ndarray] = {}
    for n in (1, 2, 3, 7, 8, 9, 16, 31, 96, 160):
        ask = random.integers(0, len(rows), n)
        a = head.rooms(rows, ask)
        head.full(a, n, len(rows))()
        head.sift(a, n, len(rows))()
        card.wait()
        launches += 1
        offers = a["offers"].get()
        said(np.array_equal(best_of(a["wide"].get()), best_of(offers)), f"{n} rows in any order: the same words and scores")
        same = True
        for i, r in enumerate(ask):
            if int(r) not in alone:
                one = head.rooms(rows, np.array([r]))
                head.sift(one, 1, len(rows))()
                card.wait()
                launches += 1
                alone[int(r)] = one["offers"].get()[0]
            same &= np.array_equal(alone[int(r)], offers[i])
        said(same, f"{n} rows: every offer of a row as if it were alone")
    said(int(head.on["met"].get()[0]) == launches * 2048, "the count of the meetings goes on by 2,048 a launch")
    head.on["met"].put(np.array([2**32 - 2048], np.uint32))
    head.sift(a, 160, len(rows))()
    head.sift(a, 9, len(rows))()
    card.wait()
    said(int(head.on["met"].get()[0]) == 2048 and np.array_equal(best_of(a["offers"].get()), best_of(a["wide"].get())), "the count runs over and nothing happens")
    try_guess(said, head, rows[[0, 1, 2, 3, 4, 5, 6, 12, 13, 14, 15, 23, 24, 25, 26, 27, 28]], "made-up rows")


def parts() -> list[tuple[int, int]]:
    """The words of each half of a block."""
    out = []
    for block in range(BLOCKS):
        first, last = block * 8192 // BLOCKS, (block + 1) * 8192 // BLOCKS
        middle = first + (last - first) // 2
        out += [(first * 8, middle * 8), (middle * 8, last * 8)]
    return out


def try_guess(said: Said, head: Head, rows: np.ndarray, name: str) -> np.ndarray:
    down, _ = head.reduced
    small = (rows.astype(np.float32) @ down.T).astype(np.float16)
    n = len(rows)
    a = head.rooms(rows, np.arange(n)) | {"projected": Room(head.card, small)}
    head.guess(a, n)()
    head.card.wait()
    offers = a["offers"].get()
    score, word = (offers[:, :BLOCKS] >> np.uint64(32)).astype(np.uint32).view(np.float32), (offers[:, :BLOCKS] & np.uint64(NOBODY)).astype(np.int64) - head.first
    # What the codes say, worked out from the stored codes in FP64.
    said_by_codes = decode(head.small, head.small_scales, 4)
    good, ruled, best = True, True, True
    for r in range(n):
        looks = said_by_codes @ small[r].astype(np.float64)
        slack = 1e-5 * np.linalg.norm(small[r].astype(np.float64)) * np.linalg.norm(said_by_codes, axis=1).max()
        for block in range(BLOCKS):
            offered, sure = [], []
            for lo, hi in parts()[2 * block : 2 * block + 2]:
                order = np.sort(looks[lo:hi])[::-1]
                offered += [lo + int(i) for i in np.flatnonzero(looks[lo:hi] >= order[1] - slack)]
                sure += [lo + int(i) for i in np.flatnonzero(looks[lo:hi] > order[2] + slack)]
            ruled &= int(word[r, block]) in offered
            if r < 4 and sure:
                best &= bool(score[r, block] >= in_full(rows[r], head.matrix[sure]).max())
        if r < 9:
            good &= np.array_equal(in_full(rows[r], head.matrix[word[r]]).view(np.uint32), score[r].view(np.uint32))
    said(ruled, f"guesses, {name}: each part offers one of the two words that its codes put first")
    said(good, f"guesses, {name}: an offer's score is the word's full product")
    said(best, f"guesses, {name}: it offers the better of them")
    apart = True
    for r in range(min(n, 6)):
        one = head.rooms(rows[r : r + 1], np.arange(1)) | {"projected": Room(head.card, small[r : r + 1])}
        head.guess(one, 1)()
        head.card.wait()
        apart &= np.array_equal(one["offers"].get()[0], offers[r])
    said(apart, f"guesses, {name}: a row alone offers what it does beside others")
    return best_of(offers)


def decode(codes: np.ndarray, scales: np.ndarray, bits: int) -> np.ndarray:
    """The words that the stored codes stand for, FP64: a second reading of the layout, code by code."""
    strips, steps = codes.shape[:2]
    width = steps * 128
    high = codes[:, :, :512].reshape(strips, steps, 4, 8, 16)
    out = np.zeros((strips * 8, width))
    for i in range(32):  # of a step: input i of a quarter
        eight, inside = i // 8, i % 8
        nibble = inside // 2 + inside % 2 * 4
        code = high[..., eight * 4 + nibble // 2].astype(int) >> (nibble % 2 * 4) & 15
        if bits == 6:
            low = codes[:, :, 512:].reshape(strips, steps, 4, 8, 8)
            place = eight % 2 * 8 + inside // 2 * 2 + inside % 2 * 16
            code = code * 4 + (low[..., eight // 2 * 4 + place // 8].astype(int) >> place % 8 & 3)
        value = code - 2 ** (bits - 1)
        for quarter in range(4):
            for step in range(steps):
                out[:, quarter * width // 4 + step * 32 + i] = value[:, step, quarter, :].reshape(-1)
    return out * scales[:, :1].astype(np.float64)


def try_codes(said: Said) -> None:
    random = np.random.default_rng(5)
    for bits, width in ((6, WIDTH), (4, REDUCED)):
        matrix = random.standard_normal((64, width), np.float32).astype(np.float16)
        codes, scales = encode(matrix, bits)
        wrong = np.linalg.norm(matrix.astype(np.float64) - decode(codes, scales, bits), axis=1)
        length = np.linalg.norm(matrix.astype(np.float64), axis=1)
        said(bool((wrong <= scales[:, 1]).all()) and float((wrong / length).max()) < (0.05 if bits == 6 else 0.2), f"{bits}-bit codes read back code by code", f"{(wrong / length).mean():.4f} of a word's length is wrong")


class Pack:
    def __init__(self, file: Path) -> None:
        import json

        self.file = file
        with file.open("rb") as f:
            lead = f.read(24)
            assert lead[:8] == b"HONEYPK\0"
            size = int.from_bytes(lead[12:16], "little")
            head = json.loads(f.read(size))
        base = (24 + size + 2097151) // 2097152 * 2097152
        self.at = {one["name"]: (base + one["offset"], one["bytes"]) for one in head["tensors"]}

    def head(self) -> np.ndarray:
        at, size = self.at["output.weight"]
        return np.fromfile(self.file, np.float16, size // 2, offset=at).reshape(WORDS, WIDTH)


def try_recorded(said: Said, card: Card, folder: Path, pack: Path, recorded: Path, reduced: Path | None, timed: bool) -> None:
    rows = np.fromfile(recorded, np.uint8).reshape(-1, 32 + 6 * WIDTH)[:, 32:].copy().view(np.float16).reshape(-1, WIDTH)[:960]
    small = None
    full, codes, guesses = [], [], []
    for rank in range(4):
        basis = None
        if reduced:
            raw = np.fromfile(reduced / f"rank{rank}.bin", np.uint8)
            start = 16 + REDUCED * WIDTH * 2
            basis = (raw[16:start].copy().view(np.float16).reshape(REDUCED, WIDTH).astype(np.float32), raw[start + WIDTH * 2 :].copy().view(np.float16).reshape(WORDS, REDUCED))
            small = (rows.astype(np.float32) @ basis[0].T).astype(np.float16)
        head = Head(card, folder, Pack(pack / f"rank{rank}.hpk").head(), rank * WORDS, basis)
        parts_: tuple[list, list, list] = ([], [], [])
        for at in range(0, len(rows), 24):
            some = rows[at : at + 24]
            a = head.rooms(some, np.arange(len(some)))
            head.full(a, len(some), len(some))()
            head.sift(a, len(some), len(some))()
            card.wait()
            parts_[0].append(best_of(a["wide"].get()))
            parts_[1].append(best_of(a["offers"].get()))
            if small is not None:
                a["projected"] = Room(card, small[at : at + 24])
                head.guess(a, len(some))()
                card.wait()
                parts_[2].append(best_of(a["offers"].get()))
            for room in a.values():
                room.free()
        for to, part in zip((full, codes, guesses), parts_):
            if part:
                to.append(np.concatenate(part))
        said(np.array_equal(full[-1], codes[-1]), f"card {rank}: the best word of {len(rows)} recorded rows by codes and in full")
        if timed and rank == 0:
            times(head, rows, small)
        for room in head.on.values():
            room.free()

    def over_all(cards: list[np.ndarray]) -> np.ndarray:
        score = np.stack([c[:, 0].copy().view(np.float32) for c in cards])
        return np.stack([c[:, 1] for c in cards])[score.argmax(0), np.arange(score.shape[1])]

    if guesses:
        words = over_all(full)
        print(f"guesses of {len(rows)} recorded rows that are not the full search's word: {int((over_all(guesses) != words).sum())}", flush=True)


def times(head: Head, rows: np.ndarray, small: np.ndarray | None) -> None:
    """Old and new by turns, microseconds a launch."""
    chance = np.random.default_rng(1)
    for n in (1, 4, 8, 16, 32, 96):
        a = head.rooms(rows[:n], np.arange(n))
        ways = {"in full": head.full(a, n, n), "by codes": head.sift(a, n, n)}
        if small is not None and n <= 24:
            a["projected"] = Room(head.card, small[:n])
            ways["guess"] = head.guess(a, n)
        for way in ways.values():
            way()
        found: dict[str, list[float]] = {name: [] for name in ways}
        for _ in range(15):
            for name in chance.permutation(list(ways)):
                found[str(name)].append(head.card.microseconds(ways[str(name)], 1))
        print(f"{n:3d} rows, us: " + "   ".join(f"{name} {np.median(took):7.1f}" for name, took in found.items()), flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("present", type=Path)
    parser.add_argument("--card", type=int, default=0)
    parser.add_argument("--pack", type=Path)
    parser.add_argument("--recorded", type=Path)
    parser.add_argument("--reduced", type=Path)
    parser.add_argument("--time", action="store_true")
    parser.add_argument("--only-recorded", action="store_true")
    given = parser.parse_args()
    card, said = Card(given.card), Said()
    print(card.name, flush=True)
    if not given.only_recorded:
        try_codes(said)
        try_made_up(said, card, given.present)
    if given.pack:
        try_recorded(said, card, given.present, given.pack, given.recorded, given.reduced, given.time)
    print(f"{said.bad} cases did not hold" if said.bad else "every case held")
    return 1 if said.bad else 0


if __name__ == "__main__":
    sys.exit(main())
