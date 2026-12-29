# SPDX-License-Identifier: Apache-2.0
"""Does the judge of beside.py see what is wrong? It must fail comparisons that are spoiled or empty. Needs no card."""
import unittest
from pathlib import Path
from typing import cast
from unittest import mock

import numpy as np

from beside import Bench
from card import Card
from present import Present

HALF = np.float16


class Judge(unittest.TestCase):
    def setUp(self) -> None:
        with mock.patch.object(Bench, "__post_init__"):
            self.bench = Bench(cast(Card, None), cast(Present, None), Path(), False, False)

    def fails(self, *case: object, **more: object) -> bool:
        kind, *rest = case
        getattr(self.bench, str(kind))("case", *rest, **more)
        failed, held = bool(self.bench.failed), self.bench.held
        self.bench.failed.clear()
        self.bench.held = 0
        self.assertNotEqual(failed, bool(held))
        return failed

    def test_equal(self) -> None:
        some = np.array([1, 2, 3], HALF)
        self.assertFalse(self.fails("equal", some, some.copy()))
        self.assertTrue(self.fails("equal", some, some + HALF(0.001)))
        self.assertTrue(self.fails("equal", some[:0], some[:0], False))
        self.assertTrue(self.fails("equal", some, some.astype(np.float32)))
        self.assertTrue(self.fails("equal", np.array([np.nan], HALF), np.array([np.nan], HALF)))
        self.assertTrue(self.fails("equal", np.ones(3, HALF), np.ones(3, HALF)))

    def test_near(self) -> None:
        exact = np.random.default_rng(1).standard_normal((4, 50))
        some, first = exact.astype(HALF), (np.s_[:1], exact[:1])
        self.assertFalse(self.fails("near", some, some, *first, 0.0))
        spoiled = some.copy()
        spoiled[3, 7] += HALF(0.1)
        self.assertTrue(self.fails("near", spoiled, some, *first, 0.0))
        spoiled = some.copy()
        spoiled[0, 7] *= HALF(1.004)  # near the present one, but not the exact one rounded
        self.assertTrue(self.fails("near", spoiled, some, *first, 0.0))
        spoiled = some.copy()
        spoiled[3, 7] = np.nan
        self.assertTrue(self.fails("near", spoiled, some, *first, 0.0))
        self.assertTrue(self.fails("near", some, some, np.s_[:0], exact[:0], 0.0))
        self.assertTrue(self.fails("near", some, some, np.s_[:1], exact[:1] * np.nan, 0.0))
        self.assertTrue(self.fails("near", some * HALF(0), some * HALF(0), np.s_[:1], exact[:1] * 0, 0.0))

    def test_near_beside_one_large_number(self) -> None:
        exact = np.array([[65504.0, 1, 2]])
        some = exact.astype(HALF)
        swapped = some[:, [0, 2, 1]]

        def work_out(row: np.ndarray, column: np.ndarray) -> np.ndarray:
            return exact[row, column]

        case = (np.s_[:, :1], exact[:, :1], 0.0)
        self.assertFalse(self.fails("near", some, some, *case, work_out=work_out))
        self.assertTrue(self.fails("near", swapped, some, *case, work_out=work_out))
        self.assertTrue(self.fails("near", swapped, some, *case, usual=exact))


if __name__ == "__main__":
    unittest.main()
