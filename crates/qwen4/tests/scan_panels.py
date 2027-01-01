# SPDX-License-Identifier: Apache-2.0
"""Compare both QPN4 outputs and the exact scores with the served SM70 library."""
import argparse
import ctypes as C
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pack/tests"))
from qwen4_panels import Card, Image, Room, compare
from card import Kind
from older import Older


class Scan(C.Structure):
    _fields_ = [(name, C.c_void_p) for name in ("input", "codes", "scales", "fp16", "hot", "scores", "ids")] + [
        (name, C.c_int32) for name in ("rows", "columns", "width", "first")]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("capture", type=Path)
    parser.add_argument("library", type=Path, help="folder with the older build's library")
    parser.add_argument("test", type=Path)
    parser.add_argument("--slices", action="store_true", help="check all one-, two- and four-rank slices of the TP1 head")
    args = parser.parse_args()
    image = Image(args.image, False)
    card = Card(0)
    head = Kind(card, args.test, "head")
    ref = Older(args.library)
    x = np.fromfile(args.capture / "head_greedy_half.input.in", np.float16).reshape(8, 2048)
    raw = image.data("lm_head.weight")
    data = image.data("lm_head.qpn4")
    if args.slices:
        if image.head["cards"] != 1:
            raise ValueError("rank slicing needs the one-card pack")
        codes, scales = data[:248320 * 1024], data[248320 * 1024:]
        for parts in (1, 2, 4):
            columns = 248320 // parts
            for rank in range(parts):
                first = rank * columns
                end = first + columns
                part = np.concatenate((codes[1024*first:1024*end], scales[64*first:64*end]))
                verify(card, head, ref, x, raw[4096*first:4096*end], part, columns, first)
                print("TP", parts, "rank", rank, "passed", flush=True)
    else:
        columns = 248320 // image.head["cards"]
        verify(card, head, ref, x, raw, data, columns, columns * image.head["rank"])


def verify(card: Card, head: Kind, ref: Older, x: np.ndarray, weights: np.ndarray, packed: np.ndarray,
           columns: int, first: int) -> None:
    matrix = Room(card, weights)
    panel = Room(card, packed)
    partial = Room(card, np.zeros((8, 320, 8), np.uint32))
    assert matrix.bytes == columns * 4096 and panel.bytes == columns * 1088
    for take in (1, 16):
        src = Room(card, x)
        scores = Room(card, np.full((8, take), np.nan, np.float32))
        ids = Room(card, np.full((8, take), -1, np.int32))
        desc = Scan(src.at, panel.at, panel.at + columns * 2048 // 2, matrix.at,
                    None, scores.at, ids.at, 8, columns, 2048, first)
        if take == 1:
            rc = ref.fn("lm_head_int4_qpn4_certify_fp16_sm70")(C.byref(desc), None)
        else:
            rc = ref.fn("lm_head_int4_qpn4_topk_sm70")(C.byref(desc), take, None)
        if rc:
            raise ValueError(f"the reference head returned {rc}")
        card("cuCtxSynchronize")
        want, logits = ids.get(), scores.get()
        if not np.isfinite(logits).all() or np.any(want < first) or np.any(want >= first + columns):
            raise ValueError("invalid ID or score in reference")
        for live in sorted({columns, min(columns, 248077 - first)}):
            for rows in range(1, 9):
                indices = (np.arange(8) + rows) % 8
                src.put(x[indices])
                ids.put(np.full_like(want, -1))
                scores.put(np.full_like(logits, np.nan))
                run = head.door("scan", rows=rows, columns=columns, live=live, first=first, take=take,
                                input=src, panel=panel, matrix=matrix, partial=partial, scores=scores, ids=ids)
                run()
                card.wait()
                compare("words", ids.get()[:rows].view(np.uint8).reshape(-1), want[indices[:rows]])
                compare("scores", scores.get()[:rows].view(np.uint8).reshape(-1), logits[indices[:rows]])
                if np.any(ids.get()[:rows] >= first + live):
                    raise AssertionError("padded vocabulary won")
            print("matched", take, "per row at", live, flush=True)
        # Keep all inputs and output spans valid. Spoil just one
        # activation. An invalid score must never turn into a word.
        bad = x.copy()
        bad[0, 0] = np.nan
        src.put(bad)
        run()
        card.wait()
        np.testing.assert_array_equal(ids.get()[0], -1)
        assert np.isnan(scores.get()[0]).all()
        np.testing.assert_array_equal(ids.get()[1:], want[1:])
        np.testing.assert_array_equal(scores.get()[1:], logits[1:])
        print("rejected one bad activation, other rows unchanged", flush=True)
        for room in (src, scores, ids):
            room.free()
    for room in (matrix, panel, partial):
        room.free()


if __name__ == "__main__":
    main()
