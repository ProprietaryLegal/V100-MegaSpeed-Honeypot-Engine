#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""The drafter's guesses by codes of four bits: head_guess gives the words that its rule names, with the scores of the full products. And the codes themselves, of four bits and of six, read back
number by number; head/test/nano_sift.py and qwen_sift.py make theirs here too.

  head_guess.py PRESENT [--card 0] [--pack PACK --recorded ROUNDS --reduced M768] [--time]

Scores in full are worked out here in FP32, product for product in the order of the program. PACK: rank*.hpk of a pack for four cards; ROUNDS: recorded rounds of the drafter (eight numbers and
three rows of 3,072 halves each); M768: its reduced basis. There the guesses are counted that are not the word of the full search, head_shortlist.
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
    def __init__(self, card: Card, folder: Path, matrix: np.ndarray, first: int, down: np.ndarray, table: np.ndarray) -> None:
        self.card, self.kind, self.first, self.matrix, self.down = card, Kind(card, folder, "head"), first, matrix, down
        self.small, self.small_scales = encode(table, 4)
        self.on = {"matrix": Room(card, matrix), "small": Room(card, self.small), "small_scales": Room(card, self.small_scales)}

    def rooms(self, rows: np.ndarray) -> dict[str, Room]:
        n = len(rows)
        return {"input": Room(self.card, rows), "ask": Room(self.card, np.arange(n, dtype=np.int32)), "projected": Room(self.card, (rows.astype(np.float32) @ self.down.T).astype(np.float16)),
                "offers": Room(self.card, np.full((n, SLOTS), 7, np.uint64)), "wide": Room(self.card, np.full((n, WORDS // 64), 7, np.uint64))}

    def full(self, a: dict[str, Room], n: int):
        return self.kind.door("shortlist", rows=n, count=n, columns=WORDS, first=self.first, ask=a["ask"], input=a["input"], matrix=self.on["matrix"], offers=a["wide"])

    def guess(self, a: dict[str, Room], n: int):
        return self.kind.door("guess", rows=n, first=self.first, input=a["input"], projected=a["projected"], codes=self.on["small"], scales=self.on["small_scales"], matrix=self.on["matrix"], offers=a["offers"])


class Said:
    bad = 0

    def __call__(self, good: bool, what: str, more: str = "") -> None:
        self.bad += not good
        print(("good " if good else "FAIL ") + what + (f": {more}" if more else ""), flush=True)


def try_made_up(said: Said, card: Card, folder: Path) -> None:
    """Words and rows as chance has them, with some that are easily guessed wrong: words like each other near a row's best, rows of zeros, of one large number and of very small ones."""
    random = np.random.default_rng(3)
    matrix = (random.standard_normal((WORDS, WIDTH), np.float32) / np.sqrt(WIDTH)).astype(np.float16)
    rows = random.standard_normal((25, WIDTH), np.float32).astype(np.float16)

    def towards(row: int, share: float) -> np.ndarray:
        way = rows[row].astype(np.float32)
        return (share * way / np.linalg.norm(way) + np.sqrt(1 - share * share) * random.standard_normal(WIDTH, np.float32) / np.sqrt(WIDTH)).astype(np.float16)

    matrix[40000] = matrix[123] = matrix[65535] = towards(0, 0.4)  # equal words in three parts
    matrix[[9, 10, 11]] = towards(1, 0.4)  # and in a strip
    near = towards(2, 0.4)
    for i, word in enumerate((64000, 30001, 30002, 5)):  # a last bit apart
        matrix[word] = near
        matrix[word, 17 + i] = np.nextafter(near[17 + i], np.float16(np.inf if rows[2, 17 + i] > 0 else -np.inf), dtype=np.float16)
    matrix[20000:23000] = towards(3, 0.3)
    matrix[0], matrix[WORDS - 1] = towards(4, 0.5), towards(5, 0.5)
    for row in range(6, 14):
        near = np.stack([towards(row, 0.4)] * 64).astype(np.float32)
        near += 0.01 / np.sqrt(WIDTH) * random.standard_normal(near.shape, np.float32)
        step = np.abs(near).max(1, keepdims=True) / 31
        matrix[row * 3000 : row * 3000 + 64] = np.rint(near / step) * step
    rows[14] = 0
    rows[15, 5] = 3000
    rows[16] = (rows[16].astype(np.float32) * 1e-6).astype(np.float16)
    down = np.linalg.qr(random.standard_normal((WIDTH, REDUCED)))[0].T.astype(np.float32)
    try_guess(said, Head(card, folder, matrix, 65536, down, (matrix.astype(np.float32) @ down.T).astype(np.float16)), rows, "made-up rows")


def parts() -> list[tuple[int, int]]:
    """The words of each half of a block."""
    out = []
    for block in range(BLOCKS):
        first, last = block * 8192 // BLOCKS, (block + 1) * 8192 // BLOCKS
        middle = first + (last - first) // 2
        out += [(first * 8, middle * 8), (middle * 8, last * 8)]
    return out


def try_guess(said: Said, head: Head, rows: np.ndarray, name: str) -> None:
    n = len(rows)
    a = head.rooms(rows)
    small = a["projected"].get()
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
        one = head.rooms(rows[r : r + 1])
        head.guess(one, 1)()
        head.card.wait()
        apart &= np.array_equal(one["offers"].get()[0], offers[r])
    said(apart, f"guesses, {name}: a row alone offers what it does beside others")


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


def try_recorded(card: Card, folder: Path, pack: Path, recorded: Path, reduced: Path, timed: bool) -> None:
    rows = np.fromfile(recorded, np.uint8).reshape(-1, 32 + 6 * WIDTH)[:, 32:].copy().view(np.float16).reshape(-1, WIDTH)[:960]
    full, guesses = [], []
    for rank in range(4):
        raw = np.fromfile(reduced / f"rank{rank}.bin", np.uint8)
        start = 16 + REDUCED * WIDTH * 2
        down, table = raw[16:start].copy().view(np.float16).reshape(REDUCED, WIDTH).astype(np.float32), raw[start + WIDTH * 2 :].copy().view(np.float16).reshape(WORDS, REDUCED)
        head = Head(card, folder, Pack(pack / f"rank{rank}.hpk").head(), rank * WORDS, down, table)
        found: tuple[list, list] = ([], [])
        for at in range(0, len(rows), 24):
            some = rows[at : at + 24]
            a = head.rooms(some)
            head.full(a, len(some))()
            head.guess(a, len(some))()
            card.wait()
            found[0].append(best_of(a["wide"].get()))
            found[1].append(best_of(a["offers"].get()))
            for room in a.values():
                room.free()
        full.append(np.concatenate(found[0]))
        guesses.append(np.concatenate(found[1]))
        if timed and rank == 0:
            times(head, rows)
        for room in head.on.values():
            room.free()

    def over_all(cards: list[np.ndarray]) -> np.ndarray:
        score = np.stack([c[:, 0].copy().view(np.float32) for c in cards])
        return np.stack([c[:, 1] for c in cards])[score.argmax(0), np.arange(score.shape[1])]

    print(f"guesses of {len(rows)} recorded rows that are not the full search's word: {int((over_all(guesses) != over_all(full)).sum())}", flush=True)


def times(head: Head, rows: np.ndarray) -> None:
    """In full and by codes by turns, microseconds a launch."""
    for n in (1, 4, 8, 16, 24):
        a = head.rooms(rows[:n])
        ways = {"in full": head.full(a, n), "by codes": head.guess(a, n)}
        for way in ways.values():
            way()
        found: dict[str, list[float]] = {name: [] for name in ways}
        for _ in range(15):
            for name, way in ways.items():
                found[name].append(head.card.microseconds(way, 1))
        print(f"{n:3d} rows, us: " + "   ".join(f"{name} {np.median(took):7.1f}" for name, took in found.items()), flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("present", type=Path)
    parser.add_argument("--card", type=int, default=0)
    parser.add_argument("--pack", type=Path)
    parser.add_argument("--recorded", type=Path)
    parser.add_argument("--reduced", type=Path)
    parser.add_argument("--time", action="store_true")
    given = parser.parse_args()
    card, said = Card(given.card), Said()
    print(card.name, flush=True)
    try_codes(said)
    try_made_up(said, card, given.present)
    if given.pack:
        try_recorded(card, given.present, given.pack, given.recorded, given.reduced, given.time)
    print(f"{said.bad} cases did not hold" if said.bad else "every case held")
    return 1 if said.bad else 0


if __name__ == "__main__":
    sys.exit(main())
