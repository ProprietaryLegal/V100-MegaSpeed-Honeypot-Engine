# SPDX-License-Identifier: Apache-2.0
"""write 2: links_stage_eight refuses groups < total rows on valid small-cap multi-chat rounds.

DeepSeek::fit accepts longest=7 with chats>=4 and Share::audit_shapes (share.rs:638) audits
[(0, 4), (1, 4)] (total rows=8) whenever cap >= 6, because each chat only has 4 rows <= 7.
kernels/links/eight_stage.cu:272 checks `d->groups < d->rows` instead of `d->groups < max(rs[c])`,
so links_stage_eight refuses this audited shape at runtime.

Usage: python3 kernels/test/write_2.py LIBDIR
"""
from __future__ import annotations

from pathlib import Path
import struct
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from card import Card, Kind, Room  # noqa: E402


def main() -> None:
    libdir = Path(sys.argv[1])
    card = Card(0)
    links = Kind(card, libdir, "links")

    stride = 65536
    box_bytes = 256 + 6 * stride
    boxes = [Room(card, np.zeros(box_bytes, np.uint8)) for _ in range(4)]

    # Cap = 7 positions, two chats each writing 4 rows (rows0=4 <= 7, rows1=4 <= 7, total rows=8 > 7).
    groups = 7
    rows, chats = 8, 2
    m0 = Room(card, np.array([1, 2, 1, 0, 5, 0, 0, 4], np.uint32))
    m1 = Room(card, np.array([1, 3, 2, 0, 5, 0, 1, 4], np.uint32))
    rail_r = Room(card, np.zeros(64 + rows * 23133, np.uint8))
    checks_r = Room(card, np.zeros(512, np.uint32))
    wide_r = Room(card, np.ones((rows, 4, 5120), np.float32))
    pre_r = Room(card, np.ones((rows, 4), np.float32))

    try:
        links.door(
            "stage_eight",
            rank=0, peer=4, stride=stride,
            box0=boxes[0], box1=boxes[1], box2=boxes[2], box3=boxes[3],
            rows=rows, chats=chats, send=1, groups=groups,
            rows0=4, rows1=4, rows2=0, rows3=0,
            meta0=m0, meta1=m1, meta2=None, meta3=None,
            rail=rail_r, checks=checks_r, wide=wide_r, pre=pre_r,
            mirror0=None, mirror1=None, mirror2=None, mirror3=None,
            blocks=None, chosen=None,
        )()
        card.wait()
        state = struct.unpack("<I", rail_r.get().tobytes()[:4])[0]
        assert state == 1, f"expected Ready(1), got {state}"
    finally:
        for r in (*boxes, m0, m1, rail_r, checks_r, wide_r, pre_r):
            r.free()


if __name__ == "__main__":
    main()
