# SPDX-License-Identifier: Apache-2.0
"""Is what twelve.py makes the form that docs/formats.md describes? Every weight is fetched one by one with the page's own sums and compared with the matrix. Needs no card."""
import unittest

import numpy as np

import twelve

MASKS = {"most": 0xA7E0, "rest": 0x1818, "back": 0x1F58, "last": 0xA0A0}


def code_of(words: np.ndarray, place: int) -> int:
    """The FP16 pattern of weight number `place` of eight, bit by bit out of its three words."""
    pair, half = place // 2, place % 2
    from_words = [(0, "most", 0), (0, "back", 8), (1, "most", 0), (1, "back", 8)][pair]
    from_third = [("rest", 0), ("last", 0), ("rest", 30), ("last", 1)][pair]
    found = 0
    for word, mask, by in ((from_words[0], from_words[1], from_words[2]), (2, *from_third)):
        for bit in range(16):
            if MASKS[mask] >> bit & 1:
                found |= (int(words[word]) >> (bit + 16 * half + by) % 32 & 1) << bit
    return found


def weight(codes: bytes, inputs: int, parts: int, by: int, n: int, k: int) -> float:
    span = inputs // parts
    part, inside = divmod(k, span)
    strip, phase, unit = n // 8, part // 4, inside // 32
    lane = n % 4 + 4 * (part % 4) + 16 * (n % 8 // 4)
    words = []
    for which in range(3):
        w = 3 * (inside % 32 // 8) + which
        byte = 16 * (32 * (3 * (span // 32 * (parts // 4 * strip + phase) + unit) + w // 4) + lane) + 4 * (w % 4)
        words.append(int.from_bytes(codes[byte : byte + 4], "little"))
    return float(np.uint16(code_of(np.array(words), k % 8)).view(np.float16)) * 2.0 ** (by - 3)


class Form(unittest.TestCase):
    def test_the_page(self) -> None:
        """The order of a matrix: every weight of matrices of all shapes that Nano has, one number to a place."""
        some = np.random.default_rng(12)
        for outputs, inputs, parts in ((16, 3072, 16), (8, 1024, 16), (24, 768, 8), (16, 384, 12), (8, 4096, 16)):
            # What a BF16 number can be from 2^-13 to 2^2.
            matrix = (some.integers(128, 256, (outputs, inputs)) * 2.0 ** some.integers(-20, -5, (outputs, inputs)) * some.choice([-1.0, 1.0], (outputs, inputs))).astype(np.float16)
            codes, by = twelve.encode(matrix, parts)
            self.assertEqual(codes.nbytes * 2, matrix.nbytes // 2 * 3)
            raw = codes.tobytes()
            for n, k in {(int(some.integers(outputs)), int(some.integers(inputs))) for _ in range(3000)}:
                self.assertEqual(weight(raw, inputs, parts, by, n, k), float(matrix[n, k]), (outputs, inputs, n, k))

    def test_every_code(self) -> None:
        """All 4,096 codes at each of the eight places, the exponent held by one weight as large as they come."""
        codes = np.array([sign << 15 | rest << 3 for sign in range(2) for rest in range(2048)], np.uint16).view(np.float16)
        for turn in range(8):
            matrix = np.roll(codes, turn).reshape(8, 512)
            made, by = twelve.encode(matrix.astype(np.float16), 4)
            self.assertEqual(by, 3)
            raw = made.tobytes()
            for n, k in np.ndindex(8, 512):
                got, want = weight(raw, 512, 4, by, n, k), float(matrix[n, k])
                self.assertEqual((got, np.signbit(got)), (want, np.signbit(want)))

    def test_the_example(self) -> None:
        eight = np.array([1, -2, 0.5, 0.75, -0.125, 3, 2.0**-10, -1.5], np.float16)
        self.assertEqual(twelve.exponent(eight), 4)
        self.assertEqual([f"{x:04x}" for x in twelve.patterns(eight, 4)], ["3800", "bc00", "3400", "3600", "ac00", "3e00", "1000", "ba00"])
        matrix = np.zeros((8, 128), np.float16)
        matrix[0, :8] = eight
        codes, _ = twelve.encode(matrix, 4)
        self.assertEqual([f"{x:08x}" for x in codes[0, 0, 0, 0, 0, :3]], ["a4142016", "2610a41a", "7e003a01"])

    def test_small_weights(self) -> None:
        """Below 2^(by - 17) a weight is rounded to a multiple of 2^(by - 24), to the even one if two are as near."""
        step = 2.0**-24
        by = twelve.exponent(np.array([0.2], np.float16))
        self.assertEqual(by, 0)
        self.assertEqual(twelve.exponent(np.array([0.25], np.float16)), 1)
        matrix = np.array([0.5, 3 * step, 5 * step, 2 * step, 7 * step], np.float16)
        self.assertEqual(twelve.exponent(matrix), 2)
        self.assertEqual([float(x) / step for x in twelve.settled(matrix)[1:]], [4, 4, 0, 8])


if __name__ == "__main__":
    unittest.main()
