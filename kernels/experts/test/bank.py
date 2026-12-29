# SPDX-License-Identifier: Apache-2.0
"""bank.py OURS: the reference bank says the same of experts in panels as of the same experts in the published order.

Drawn codes and scales, 128 experts, three routes a row, each of the four cards' quarters. OURS holds libhoneypot_experts.so."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[2] / "test"))
from card import Card, Kind, Room  # noqa: E402
from six import HALF, HIDDEN, MIDDLE, panels, same  # noqa: E402

COUNT, PICKS, ROWS = 128, 3, 5


def main() -> None:
    card = Card(0)
    print(card.name)
    experts, draw = Kind(card, Path(sys.argv[1]), "experts"), np.random.default_rng(12)
    byte = lambda low, high, *shape: draw.integers(low, high, shape, np.uint8)  # noqa: E731
    parts = [[(byte(0, 256, n, k // 2), byte(116, 122, n, k // 32)) for n, k in ((MIDDLE, HIDDEN), (MIDDLE, HIDDEN), (HIDDEN, MIDDLE))] for _ in range(COUNT)]
    shared = []
    for n, k in ((MIDDLE, HIDDEN), (MIDDLE, HIDDEN), (HIDDEN, MIDDLE)):  # FP8: numbers up to 1 under one scale for 32 x 32
        shared += [byte(0, 57, n, k) | byte(0, 2, n, k) << 7, byte(114, 118, n // 32, k // 32)]
    bytes_ = lambda arrays: np.concatenate([np.pad(a.reshape(-1), (0, -a.size % 256)) for a in arrays])  # noqa: E731
    head = bytes_(shared)
    record = bytes_([a for pair in parts[0] for a in pair]).size
    native = np.concatenate([head] + [bytes_([a for pair in p for a in pair]) for p in parts])
    lines = np.array([[0, head.size + e * record, record, 15] for e in range(COUNT)], np.int32)
    laid = []
    for which in ((0, 1), (2,)):
        both = [panels(np.concatenate([p[i][0] for i in which]), np.concatenate([p[i][1] for i in which])) for p in parts]
        laid.append(np.concatenate([b[0] for b in both] + [b[1] for b in both]))
    ids = np.sort(np.stack([draw.choice(COUNT, PICKS, False) for _ in range(ROWS)]), 1).astype(np.int32)
    order = np.argsort(ids.reshape(-1), kind="stable").astype(np.int32)
    chosen, starts = np.unique(ids, return_counts=True)
    fill = ROWS * PICKS - len(chosen)
    room = lambda a: Room(card, np.ascontiguousarray(a))  # noqa: E731
    fixed = dict(rows=ROWS, picks=PICKS, count=COUNT, hidden=room(draw.normal(0, 1, (ROWS, HIDDEN)).astype(HALF)), gains=room(draw.uniform(0.2, 0.9, (ROWS, PICKS)).astype(np.float32)),
                 perm=room(order), ids=room(np.concatenate([chosen, np.full(fill, -1)]).astype(np.int32)),
                 offsets=room(np.concatenate([[0], np.cumsum(starts), np.full(fill, ROWS * PICKS)]).astype(np.int32)), temp=room(np.zeros((ROWS, 8192), np.float32)))
    out, big, small, up, down = room(np.zeros((ROWS, HIDDEN), HALF)), room(native), room(head), room(laid[0].reshape(COUNT, 1152, 2720)), room(laid[1].reshape(COUNT, HIDDEN, 306))
    table = room(lines)
    for rank in range(4):
        said = []
        for more in (dict(lines=table, up=None, down=None, matrix=big, blocks=native.size // 256), dict(lines=None, up=up, down=down, matrix=small, blocks=head.size // 256)):
            out.put(np.zeros(out.shape, HALF))
            experts.door("bank", rank=rank, partial=out, **fixed, **more)()
            card.wait()
            said.append(out.get())
        assert np.isfinite(said[0]).all() and (said[0] != 0).mean() > 0.99, "the bank says nothing"
        same(f"card {rank}, panels", said[1], said[0])
    print("PASS  the same bytes from panels as from the published order")


if __name__ == "__main__":
    main()
