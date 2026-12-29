# SPDX-License-Identifier: Apache-2.0
"""The chain or the tree of guesses that kernels/draft/search.cuh must grow, worked out in FP64, with the chance of each guess."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Odds:
    """What a score and the noise count, and how often the word is none of the sixteen: the fields of the propose doors."""
    sharp: float = .643
    luck: float = .442
    tail: float = 1.387
    miss: float = 4.585
    warm: float = .578
    deeper: float = .496


@dataclass(frozen=True)
class Dice:
    """How a chat draws, and the place of the first word it draws in this round."""
    temperature: float = 0
    seed: int = 0
    place: int = 0
    accepted: int = 0

    def letter(self) -> np.ndarray:
        numbers = np.array([self.temperature, 1, 0], np.float32).view(np.uint32)
        half = [self.seed & 0xffffffff, self.seed >> 32, self.place & 0xffffffff, self.place >> 32]
        return np.concatenate([numbers, np.array([0 if self.temperature else 1, *half], np.uint32)])


def philox(counter: tuple[int, int, int, int], key: tuple[int, int]) -> tuple[int, int, int, int]:
    """Philox4x32-10 as J. Salmon and others define it (SC11), with whole numbers."""
    a, b, c, d = counter
    k, l = key
    for _ in range(10):
        p, q = 0xd2511f53 * a, 0xcd9e8d57 * c
        a, b, c, d = (q >> 32) ^ b ^ k, q & 0xffffffff, (p >> 32) ^ d ^ l, p & 0xffffffff
        k, l = (k + 0x9e3779b9) & 0xffffffff, (l + 0xbb67ae85) & 0xffffffff
    return a, b, c, d


# The generator's published answers (Random123, kat_vectors).
assert philox((0, 0, 0, 0), (0, 0)) == (0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8)
assert philox((0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344), (0xa4093822, 0x299f31d0)) == (0xd16cfe09, 0x94fdcceb, 0x5001e420, 0x24126ea1)


def noise(dice: Dice, step: int, word: int) -> float:
    """What the target adds to this word when it draws the word `step` places behind the anchor, which is a draw of this round itself."""
    place = dice.place + dice.accepted + 1 + step
    high, low, *_ = philox((place & 0xffffffff, place >> 32, word, 0), (dice.seed & 0xffffffff, dice.seed >> 32))
    return -np.log(-np.log(((high << 20) + (low >> 12) + .5) / 2**52))


def shares(scores: np.ndarray, ids: np.ndarray, step: int, dice: Dice, odds: Odds) -> np.ndarray:
    """Of each of the sixteen the chance that it is the target's word, when the words before it are right."""
    value = odds.sharp * (scores.astype(np.float64) - scores.max())
    none = (1 - odds.tail) * np.log(np.exp(value).sum()) + odds.tail * value.min() + odds.miss + odds.warm * dice.temperature + odds.deeper * step
    if dice.temperature:
        value = value + odds.luck * dice.temperature * np.array([noise(dice, step, int(word)) for word in ids])
    return np.exp(value) / (np.exp(value).sum() + np.exp(none))


def grow(ids: np.ndarray, edges: np.ndarray, tree: bool, dice: Dice, odds: Odds) -> tuple[list[tuple[int, int, int]], np.ndarray]:
    """edges: [step][candidate of the step before][candidate]. Of each guess its step, its candidate and the row it hangs on (0 is the word that waits), and its chance."""
    waiting: list[tuple[float, int, int, int]] = []
    found, chances = [], []
    step = last = 0
    chance = 1.
    for row in range(len(edges)):
        if not tree:
            waiting = []
        waiting += [(chance * share, row, j, step + 1) for j, share in enumerate(shares(edges[step, last], ids[step], step, dice, odds))]
        best = max(waiting, key=lambda one: one[0])
        waiting.remove(best)
        chance, parent, last, step = best
        found.append((step - 1, last, parent))
        chances.append(chance)
    return found, np.array(chances)


def check(answer: np.ndarray, anchor: int, ids: np.ndarray, edges: np.ndarray, tree: bool, dice: Dice = Dice(), odds: Odds = Odds()) -> None:
    """One chat's part of the answer: count, anchor, words, parents, chances."""
    steps = len(ids)
    assert answer.shape == (2 + 3 * steps,) and tuple(answer[:2]) == (steps, anchor), answer
    found, chances = grow(ids, edges, tree, dice, odds)
    words, parents, said = answer[2:2 + steps], answer[2 + steps:2 + 2 * steps], answer[2 + 2 * steps:].view(np.float32)
    assert list(words) == [ids[step, one] for step, one, _ in found] and list(parents) == [parent for *_, parent in found], (answer, found)
    np.testing.assert_allclose(said, chances, rtol=1e-4)
    assert (np.diff(said) <= 0).all() and 0 <= said[-1] and said[0] <= 1, said
