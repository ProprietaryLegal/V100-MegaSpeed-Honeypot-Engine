# SPDX-License-Identifier: Apache-2.0
"""Where the time inside the joined programs of a layer goes (stamps.cuh), on two or four cards. No test: it judges nothing.

    stamps.py LIBRARIES PACK [ROWS...]        LIBRARIES built with MORE=-DSTAMPS
"""
from __future__ import annotations

import ctypes as C
import sys
import warnings
from pathlib import Path

import numpy as np

from features import open_group
from rounds import Behind, Round, fault_of, mails, together

PROGRAMS, WARPS, PLACES = 64, 1280, 8
NAMES = ("begins", "its piece of O or down sent", "its piece of the rows normed", "its piece of the next matrix written")


def main(folder: Path, pack: Path, sizes: list[int]) -> None:
    ranks = open_group(folder, pack)
    mail = mails(ranks)
    o, down = Round(ranks, mail, "self_attn.o_proj", 1), Round(ranks, mail, "mlp.down_proj", 2)
    silu, split = Behind(ranks, "silu"), Behind(ranks, "split")
    warnings.filterwarnings("ignore", message="All-NaN|Mean of empty")
    for rows in sizes:
        work = {}
        for r in ranks:
            r.select()
            work[r.rank] = []
            for one, behind in ((o, silu), (down, split)):
                parts = next(p for p in (8, 4, 2, 1) if (behind.columns + behind.kv) // (32 if behind.what == "silu" else 16) * p <= 8 * 160)
                work[r.rank].append(one.door(r, rows, "gemma", behind.fields(r, parts, behind.rooms(r, rows), (down if one is o else o).matrix))[0])
        together(ranks, work, laps=100)
        for r in ranks:
            assert fault_of(r) == 0
        r = ranks[0]
        r.select()
        kept = np.zeros((PROGRAMS, WARPS, PLACES, 2), np.uint64)
        r.links.lib.links_stamps.argtypes = [C.c_void_p]
        assert r.links.lib.links_stamps(kept.ctypes.data) == 0
        ns = kept[..., 0].astype(np.float64)
        ns[ns == 0] = np.nan
        first = np.nanmin(ns[:, :, 0], axis=1)
        order = np.argsort(first)  # programs in the order of time
        ns, first = ns[order], first[order]
        ns[ns < first[:, None, None]] = np.nan  # of an older program in the same place
        for kind, name in enumerate(("O, then gate and up", "down, then Q gate K V")):
            # The last program of all is down's.
            these = range(PROGRAMS - 2 + kind, 7, -2)
            took = np.mean([np.nanmax(ns[i]) - first[i] for i in these]) / 1000
            gap = np.nanmean([first[i + 1] - np.nanmax(ns[i]) for i in these if i + 1 < PROGRAMS]) / 1000
            print(f"{rows} rows, {name}: {took:.1f} us, {gap:.1f} until the next begins")
            for place, what in enumerate(NAMES):
                at = np.array([np.nanpercentile(ns[i, :, place] - first[i], (0, 10, 50, 90, 100)) for i in these]) / 1000
                print(f"    {what:38}" + " ".join(f"{x:6.1f}" for x in at.mean(axis=0)))
        for r in ranks:
            r.release()


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), [int(x) for x in sys.argv[3:]] or [1, 8])
