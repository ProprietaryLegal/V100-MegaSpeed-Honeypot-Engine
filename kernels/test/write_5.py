# SPDX-License-Identifier: Apache-2.0
"""write 5: attention_latent_best_remap accepts groups > 16384 despite blocks[rows][2048].

doors.def (f9b3646d) bounds `blocks` to `in i32 [rows][2048]` (covering at most 2048 * 8 = 16,384
places), yet both doors.def and latent_best.cu:236 allow `groups` up to 524,800. Calling the door
with groups=16385 and position 16384 indexes `blk[16384 >> 3] = blk[2048]`, reading past the end of
`blocks` (into Room's guard memory, or illegal memory access at larger groups).

Usage: python3 kernels/test/write_5.py LIBDIR
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from card import Card, Kind, Room  # noqa: E402


def main() -> None:
    libdir = Path(sys.argv[1])
    card = Card(0)
    attn = Kind(card, libdir, "attention")

    # Minimal valid-per-door-contract call at groups=16385, rows=1, blocks=[1][2048], pos=16384.
    status_r = Room(card, np.zeros(1, np.uint32))
    pos_r = Room(card, np.array([16384, 0, 0, 0, 0, 0], np.uint64))
    val_r = Room(card, np.array([1, 0, 0, 0, 0, 0], np.uint8))
    # Build valid Mail (512 entries/card since owned(16385, c) > 1024) with place 16384 as highest score!
    mail = np.zeros(196704 // 4, np.uint32)
    counts = mail[:24].reshape(4, 6)
    places = mail[24:].reshape(4, 6, 1024, 2)
    for c in range(4):
        ids = [b * 512 + c * 128 + j for b in range(4) for j in range(128)]
        if c == 0:
            ids[-1] = 16384
        for k, pid in enumerate(ids):
            places[c, 0, k, 0] = pid + 1
            places[c, 0, k, 1] = (65000 if pid == 16384 else 40000 + k) | 65536
        counts[c, 0] = len(ids) + 1
    mail_r = Room(card, mail.view(np.uint8))
    blocks_r = Room(card, np.arange(2048, dtype=np.int32).reshape(1, 2048))
    chosen_r = Room(card, np.full((6, 512), -1, np.int32))

    try:
        try:
            attn.door(
                "latent_best_remap",
                status=status_r, rows=1, groups=16385, ratio=1,
                positions=pos_r, valid=val_r, mail=mail_r, blocks=blocks_r, chosen=chosen_r,
            )()
            card.wait()
        except RuntimeError:
            # Expected: door refuses groups > 16384 before reading blocks[2048] out of bounds.
            return
        st = int(status_r.get()[0])
        got = chosen_r.get()[0]
        raise AssertionError(
            f"latent_best_remap accepted groups=16385 with blocks[1][2048] (status={st}) "
            f"and read out-of-bounds blk[2048] -> chosen[511]={got[511]}"
        )
    finally:
        for r in (status_r, pos_r, val_r, mail_r, blocks_r, chosen_r):
            r.free()


if __name__ == "__main__":
    main()
