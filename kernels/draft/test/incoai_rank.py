# SPDX-License-Identifier: Apache-2.0
"""Compare Qwen4's peer merge on real head rows with a stable full-vocabulary sort."""
from __future__ import annotations

import ctypes as C
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "test"))
from card import Card, Kind, Room

WORDS, VOCAB, STRIDE = 248077, 248320, 112 * 8 * 16 * 8


class Rank:
    def __init__(self, index: int, count: int, clean: Path, damaged: Path, stride: int = STRIDE) -> None:
        self.card = Card(index)
        self.context = C.c_void_p()
        self.card("cuCtxGetCurrent", C.byref(self.context))
        self.box = Room(self.card, np.zeros(256 + 2 * (count - 1) * stride, np.uint8))
        self.good = Kind(self.card, clean, "links")
        self.bad = Kind(self.card, damaged, "links")

    def select(self) -> None:
        self.card("cuCtxSetCurrent", self.context)


def check(ranks: list[Rank], scores: np.ndarray, broken: bool, epoch: int) -> None:
    rows, cards = len(scores), len(ranks)
    expected = np.argsort(-scores[:, :WORDS], kind="stable")[:, :16]
    values = np.take_along_axis(scores, expected, axis=1).astype(np.float32)
    boxes = {f"box{i}": ranks[i].box if i < cards else None for i in range(4)}
    work = []
    for i, (rank, shard) in enumerate(zip(ranks, np.hsplit(scores, cards), strict=True)):
        rank.select()
        data = dict(logits=Room(rank.card, np.ascontiguousarray(shard)),
                    partial=Room(rank.card, np.zeros((rows, 8, 16), np.uint64)),
                    ids=Room(rank.card, np.empty((rows, 16), np.int32)),
                    scores=Room(rank.card, np.empty((rows, 16), np.float32)))
        lib = rank.bad if broken else rank.good
        launch = lib.door("qwen_rank", rows=rows, rank=i, cards=cards, stride=STRIDE, **boxes, **data)
        work.append((rank, launch, data))
    for rank, launch, _ in work:
        rank.select()
        launch()
    for rank, _, data in work:
        rank.select()
        rank.card.wait()
        header = rank.box.get()[:16].view("<u4")
        if tuple(header) != (0, 0, epoch, 0):
            raise ValueError(("exchange failed", header))
        ids = data["ids"].get()
        got = data["scores"].get()
        if not np.array_equal(got.view("<u4"), values.view("<u4")):
            raise ValueError("score bits differ from the captured half scores")
        if not np.array_equal(ids, expected ^ int(broken)):
            raise ValueError(("unexpected IDs", ids[0], expected[0]))
        for room in data.values():
            room.get()
            room.free()


def main(count: int, clean: Path, damaged: Path, capture: Path) -> None:
    ranks = [Rank(i, count, clean, damaged) for i in range(count)]
    for rank in ranks:
        rank.select()
        for peer in ranks:
            if rank is not peer:
                rank.card("cuCtxEnablePeerAccess", peer.context, 0)
    real = np.fromfile(capture / "head_greedy_half.scores.out", "<f4").reshape(8, VOCAB).astype("<f2")
    if not np.isfinite(real[:, :WORDS]).all():
        raise ValueError("nonfinite live capture")
    # Equal best scores in every slice exercise the tie break. Keep the
    # strongest captured score in padding as well, above all live words.
    tied = np.tile(real[:, :VOCAB // 32], (1, 32))
    tied[:, WORDS:] = real.max()
    epoch = 0
    for rows in (real[:1], real[:7], np.tile(real, (14, 1)), tied):
        for damaged_run in (True, False):
            epoch += 1
            check(ranks, rows, damaged_run, epoch)
        print(count, "cards", len(rows), "rows matched and caught spoiled IDs", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), *map(Path, sys.argv[2:]))
