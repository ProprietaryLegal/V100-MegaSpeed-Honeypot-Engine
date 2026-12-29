# SPDX-License-Identifier: Apache-2.0
"""Independent NumPy oracle. Sort whole rows, take a cumulative sum in float64."""
from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import NamedTuple

import numpy as np


class Dice(NamedTuple):
    temperature: float = 1.
    p: float = .95
    minimum: float = 0.
    k: int = 64
    seed: int = 7
    place: int = 70

    def packed(self) -> bytes:
        return struct.pack("<fffIQQ", *self)


def witness() -> np.ndarray:
    # The five recorded log probabilities per prompt differ from logits by one constant.
    # Subtract it before conversion so that every recorded log ratio survives exactly.
    path = Path(__file__).resolve().parents[2] / "tools/witness/reference.json"
    logs = np.array([list(question["best"].values()) for question in json.loads(path.read_text())])
    relative = logs - logs[:, :1]
    half = relative.astype(np.float16)
    np.testing.assert_array_equal(relative, half)
    return half


def philox(seed: int, place: int | np.ndarray, ids: np.ndarray) -> np.ndarray:
    """Random123 Philox4x32-10, vectorized over word numbers."""
    mask = 2**32 - 1
    low, high = seed & mask, seed >> 32
    a, b, c, d = np.broadcast_arrays(np.asarray(place & mask, np.uint64), np.asarray(place >> 32, np.uint64),
                                     np.asarray(ids, dtype=np.uint64), np.uint64(0))
    for _ in range(10):
        left = a * 0xD2511F53
        right = c * 0xCD9E8D57
        a, b, c, d = (right >> 32) ^ b ^ low, right & mask, (left >> 32) ^ d ^ high, left & mask
        low = (low + 0x9E3779B9) & mask
        high = (high + 0xBB67AE85) & mask
    return np.stack((a, b, c, d))


def distribution(row: np.ndarray, dice: Dice, full: bool = False) -> tuple[np.ndarray, np.ndarray]:
    scores = row.astype(np.float64)
    if np.isnan(scores).any() or np.isposinf(scores).any():
        return np.array([], dtype=int), np.array([], dtype=float)
    ids = np.flatnonzero(np.isfinite(scores))
    if not len(ids):
        return ids, np.array([], dtype=float)
    ids = ids[np.argsort(-scores[ids], kind="stable")]
    t, p, minimum, k, _, _ = struct.unpack("<fffIQQ", dice.packed())
    greedy = t == 0 or k == 1
    log_w = (scores[ids] - scores[ids[0]]) / (1. if greedy else t)
    if not full:
        if greedy:
            return ids[:1], np.zeros(1)
        if k:
            ids, log_w = ids[:k], log_w[:k]
        keep = np.exp(log_w) >= minimum
        ids, log_w = ids[keep], log_w[keep]
        if p < 1:
            prefix = np.cumsum(np.exp(log_w))
            last = np.searchsorted(prefix, p * prefix[-1])
            tied = scores[ids] >= scores[ids[last]]
            ids, log_w = ids[tied], log_w[tied]
    return ids, log_w - np.log(np.exp(log_w).sum())


def at_positions(ids: np.ndarray, logs: np.ndarray, seed: int, places: int | np.ndarray) -> np.ndarray:
    bits = philox(seed, places, ids)
    u = ((bits[0] << 20) + (bits[1] >> 12) + .5) / 2**52
    return ids[np.argmax(logs - np.log(-np.log(u)), axis=-1)]


def draw(row: np.ndarray, dice: Dice) -> int:
    ids, logs = distribution(row, dice)
    if not len(ids):
        return -1
    return int(at_positions(ids, logs, dice.seed, dice.place))


def chi_square(counts: np.ndarray, probabilities: np.ndarray) -> None:
    # For df 2 or 4 the chi-square survival functions are elementary.
    assert sum(counts) == 500_000 and len(counts) in (3, 5)
    expected = 500_000 * probabilities
    assert np.min(expected) >= 5
    x = float(np.sum((counts - expected)**2 / expected))
    tail = math.exp(-x / 2) * (1 if len(counts) == 3 else 1 + x / 2)
    assert tail >= 1e-5, (counts, expected, x, tail)
    print(f"{counts.tolist()}  chi-square={x:.5f} df={len(counts)-1} p={tail:.6g}")


def verify() -> None:
    # Random123 known-answer vectors (tests/kat_vectors, philox4x32 10).
    np.testing.assert_array_equal(philox(0, 0, np.array([0]))[:, 0],
                                  [0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8])
    row = witness()[0]
    np.testing.assert_array_equal(distribution(row, Dice(k=2))[0], [0, 1])
    ties = np.array([0., 1., 0., -np.inf, 0.])
    np.testing.assert_array_equal(distribution(ties, Dice(p=.6, k=3))[0], [1, 0, 2])
    assert draw(ties, Dice(temperature=0.)) == 1
    assert draw(np.array([1., np.nan]), Dice()) == -1
    try:
        chi_square(np.array([500_000, 0, 0]), np.full(3, 1/3))
    except AssertionError:
        print("Rejected spoiled counts")
    else:
        raise AssertionError("accepted spoiled counts")


if __name__ == "__main__":
    verify()
