# SPDX-License-Identifier: Apache-2.0
"""Check draft_spark_confirm_wide on one card: full match, seam break-off, early break-off, and nonfinite propagation.

Usage: python3 kernels/test/spark_confirm_wide_test.py LIBDIR
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from card import Card, Kind, Room  # noqa: E402


def run_case(
    card: Card,
    draft: Kind,
    rows: int,
    first: int,
    drafts_h: list[int],
    n0: int,
    t0: list[int],
    n1: int,
    t1: list[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    piece_lo, piece_hi = 0x11223344, 0x00000005
    meta = Room(card, np.array([1, first, 9, 0, piece_lo, piece_hi, 2, rows], np.int32))
    drafts = Room(card, np.array(drafts_h, np.int32))
    kept0 = Room(card, np.array([n0], np.int32))
    tokens0 = Room(card, np.array(t0, np.uint64))
    kept1 = Room(card, np.array([n1], np.int32))
    tokens1 = Room(card, np.array(t1, np.uint64))
    report = Room(card, np.full((2, 14), -7, np.int32))
    following = Room(card, np.full(8, -7, np.int32))
    noise = Room(card, np.full(5, -7, np.int32))

    draft.door(
        "spark_confirm_wide",
        rows=rows,
        meta=meta,
        drafts=drafts,
        kept0=kept0,
        tokens0=tokens0,
        kept1=kept1,
        tokens1=tokens1,
        report=report,
        following=following,
        noise=noise,
    )()
    card.wait()
    return report.get(), following.get(), noise.get()


def main() -> None:
    libdir = Path(sys.argv[1])
    card = Card(0)
    draft = Kind(card, libdir, "draft")

    piece = [0x11223344, 0x00000005]
    for rows in (7, 8):
        first = 256
        drafts_h = [100 + i for i in range(rows)]
        t1_len = rows - 6
        full_t0 = [101, 102, 103, 104, 105, 106]
        full_t1 = [107 + i for i in range(t1_len)]

        # 1. Full match crossing seam (total = rows).
        rep, fol, noi = run_case(card, draft, rows, first, drafts_h, 6, full_t0, t1_len, full_t1)
        assert rep[0, :9].tolist() == piece + [6] + full_t0
        assert rep[0, 9:].tolist() == [-1] * 5
        assert rep[1, :3 + t1_len].tolist() == piece + [t1_len] + full_t1
        assert rep[1, 3 + t1_len :].tolist() == [-1] * (11 - t1_len)
        assert fol.tolist() == [1, first + rows, 9, 0, piece[0], piece[1], 2, 5]
        assert noi.tolist() == [full_t1[-1], 128799, 128799, 128799, 128799]

        # 2. Break-off inside slice 1 (only on rows == 8: n1 == 1 -> total = 7).
        if rows == 8:
            rep, fol, noi = run_case(card, draft, 8, first, drafts_h, 6, full_t0, 1, [777, 0xFFFFFFFFFFFFFFFF])
            assert rep[0, :9].tolist() == piece + [6] + full_t0
            assert rep[1].tolist() == piece + [1, 777] + [-1] * 10
            assert fol[1] == first + 7
            assert noi[0] == 777

        # 3. Seam break-off (n0 == 6, t0[5] != drafts[6]): slice 1 ignored even if n1 == 0!
        seam_t0 = [101, 102, 103, 104, 105, 888]
        for n1 in (t1_len, 0):
            rep, fol, noi = run_case(card, draft, rows, first, drafts_h, 6, seam_t0, n1, full_t1)
            assert rep[0, :9].tolist() == piece + [6] + seam_t0
            assert rep[1].tolist() == piece + [0] + [-1] * 11
            assert fol[1] == first + 6
            assert noi[0] == 888

        # 4. Early break-off inside slice 0 (n0 = 1..5): slice 1 ignored even if n1 == 0!
        for n0 in range(1, 6):
            early_t0 = [101 + i for i in range(n0 - 1)] + [999] + [0xFFFFFFFFFFFFFFFF] * (6 - n0)
            for n1 in (t1_len, 0):
                rep, fol, noi = run_case(card, draft, rows, first, drafts_h, n0, early_t0, n1, full_t1)
                assert rep[0, :3 + n0].tolist() == piece + [n0] + early_t0[:n0]
                assert rep[0, 3 + n0 :].tolist() == [-1] * (11 - n0)
                assert rep[1].tolist() == piece + [0] + [-1] * 11
                assert fol[1] == first + n0
                assert noi[0] == 999

        # 5. Nonfinite in slice 0 (n0 == 0) -> sticky error rep[0, 2] == 0.
        rep, fol, _ = run_case(card, draft, rows, first, drafts_h, 0, [0] * 6, t1_len, full_t1)
        assert rep[0, 2] == 0 and rep[1, 2] == 0 and fol[1] == first

        # 6. Nonfinite in slice 1 when seam IS crossed -> sticky error rep[0, 2] == 0.
        rep, fol, _ = run_case(card, draft, rows, first, drafts_h, 6, full_t0, 0, [0] * t1_len)
        assert rep[0, 2] == 0 and rep[1, 2] == 0 and fol[1] == first

    print("PASS draft_spark_confirm_wide (rows 7/8, full match, slice-1 break-off, seam break-off, early break-off, nonfinite)")


if __name__ == "__main__":
    main()
