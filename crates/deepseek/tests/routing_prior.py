# SPDX-License-Identifier: Apache-2.0
"""routing_prior.py ROUTES_DIR OUT [BANDS [USES]] uses only V-4's public c1 fit split."""
import argparse
from pathlib import Path

import numpy as np


def bands(picks: np.ndarray, ranks: np.ndarray, fit: list[tuple[int, int]]) -> bytes:
    """Price another 16 slots by the distinct fetches they could save per turn."""
    layer = np.arange(40)[:, None]
    hits = np.zeros((40, 24), np.int64)
    turns = 0
    for start, stop in fit:
        score = np.zeros((40, 384), np.int64)
        mid = (start + stop) // 2
        for row in range(start, stop):
            if row >= mid and (row - mid) % 6 == 0 and row + 6 <= stop:
                # Estimate the value of the next six rows with only the
                # history available at their start. Break ties by fit rank.
                order = np.argsort(ranks - 1024 * score, axis=1)
                band = np.empty_like(order)
                band[layer, order] = np.arange(384) // 16
                selected = np.zeros_like(score, dtype=bool)
                selected[layer, picks[:, row:row+6].reshape(40, 36)] = True
                ids, experts = np.nonzero(selected)
                np.add.at(hits, (ids, band[ids, experts]), 1)
                turns += 1
            score -= (3 * score + 1023) >> 10
            score[layer, picks[:, row]] += 65536
    assert turns and (hits.sum(axis=1) <= turns * 36).all()
    # A later band requires all earlier ones. Put the first 16 slots
    # in every layer before spending the balance by decreasing value.
    prices = np.minimum.accumulate(hits, axis=1)[:, 1:]
    layers = np.argsort(-prices.ravel(), kind="stable") // 23
    print(turns, "fit turns, 40 x 23 bands")
    return layers.astype(np.uint8).tobytes()


def initial(picks: np.ndarray, ranks: np.ndarray, fit: list[tuple[int, int]]) -> np.ndarray:
    """Keep the hottest half by hits. Rank the rest by distinct reads saved."""
    spans = np.zeros_like(ranks)
    layers = np.arange(40)[:, None]
    for start, stop in fit:
        for row in range(start, stop, 512):
            seen = np.zeros_like(spans, dtype=bool)
            seen[layers, picks[:, row:min(row + 512, stop)].reshape(40, -1)] = True
            spans += seen
    # One expert transfer suffices for all the picks in a span. Break
    # equal span counts by total hits, then by ascending expert number.
    key = np.where(ranks < 192, ranks, (spans.max() + 1 - spans) * 384 + ranks)
    return np.argsort(np.argsort(key, axis=1), axis=1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("bands", type=Path, nargs="?")
    parser.add_argument("uses", type=Path, nargs="?")
    args = parser.parse_args()
    folder = args.folder
    header, *docs = (folder / "routes.docs").read_text().splitlines()
    rows, n = map(int, header.split())
    assert len(docs) == n
    picks = np.memmap(folder / "routes.ids", "<u2", "r", shape=(40, rows, 6))
    counts = np.zeros((40, 384), np.int64)
    fit = []
    count = 0
    end = 0
    for line in docs:
        a, b, split, _ = line.split()
        start, stop = int(a), int(b)
        assert split in {"fit", "judge"} and start == end < stop <= rows
        end = stop
        if split != "fit":
            continue
        fit.append((start, stop))
        count += stop - start
        for i, layer in enumerate(picks):
            counts[i] += np.bincount(layer[start:stop].ravel(), minlength=384)
    assert end == rows and count > 0 and np.all(counts.sum(axis=1) == count * 6)
    # Slot rank by expert. Ascending expert number breaks ties.
    ranks = np.argsort(np.argsort(-counts, axis=1, kind="stable"), axis=1)
    args.out.write_bytes(initial(picks, ranks, fit).astype("<u2").tobytes())
    print(count, "fit rows, 40 x 384 ranks")
    if args.bands is not None:
        args.bands.write_bytes(bands(picks, ranks, fit))
    if args.uses is not None:
        # How often a row uses an expert, in parts of 65,535 (src/keeper/rule.rs).
        args.uses.write_bytes(np.rint(counts * 65535 / count).astype("<u2").tobytes())


if __name__ == "__main__":
    main()
