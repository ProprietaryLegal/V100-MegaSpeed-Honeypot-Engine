# SPDX-License-Identifier: Apache-2.0
"""Alternate the existing half and panel doors on the same captured input."""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pack/tests"))
from qwen4_panels import Card, Image, Room
from card import Kind


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("half", "panel", "capture", "libraries"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--old-m8", type=Path, help="time a second M8 implementation and compare the raw bits")
    args = parser.parse_args()
    old, new = (Image(path, False) for path in (args.half, args.panel))
    card = Card(0)
    state = Kind(card, args.libraries, "state")
    earlier = Kind(card, args.old_m8, "state") if args.old_m8 else None

    def report(name, rows, before, after, count):
        pairs = [[round(card.microseconds(f, count), 2) for f in (before, after)] for _ in range(3)]
        print(name, rows, "old/new us", pairs, flush=True)

    prefix = "layers.1.attn_hyper_connection."
    def weights(h, key):
        return Room(card, h.data(prefix + key))

    raw = np.fromfile(args.capture / "state_mix.wide.in", np.float32).reshape(8, 8192)
    norm = weights(old, "hc_norm.weight")
    down, up = [weights(old, f"input_mix_weight_{key}.weight") for key in ("down", "up")]
    block = weights(old, "block_inject_weight.weight")
    a, b = [weights(new, f"{key}.m8") for key in ("down", "up")]
    for rows in ((8, 64, 256, 1024, 4096) if earlier else (1, 2, 4, 8, 256)):
        x = Room(card, raw[np.arange(rows) % 8])
        y = Room(card, np.full((rows, 2048), np.nan, np.float16))
        gains = Room(card, np.full((rows, 4), np.nan, np.float32))
        scratch = Room(card, np.full(rows * 8448, np.nan, np.float32))
        both = dict(rows=rows, wide=x, norm=norm, hidden=y, gains=gains, scratch=scratch)
        if earlier:
            before = earlier.door("m8", **both, down=a, up=b, inject=1)
        else:
            before = state.door("mix", **both, down=down, up=up, block=block)
        after = state.door("m8", **both, down=a, up=b, inject=1)
        before()
        card.wait()
        old_y, old_g = y.get(), gains.get()
        y.put(np.full_like(old_y, np.nan))
        gains.put(np.full_like(old_g, np.nan))
        after()
        card.wait()
        if earlier:
            np.testing.assert_array_equal(y.get().view(np.uint16), old_y.view(np.uint16))
            np.testing.assert_array_equal(gains.get().view(np.uint32), old_g.view(np.uint32))
        delta = np.abs(y.get().astype(np.float32) - old_y)
        dg = np.abs(gains.get() - old_g)
        assert np.isfinite(delta).all() and np.isfinite(dg).all()
        print("mix", rows, "max/mean/gain", float(delta.max()), float(delta.mean()), float(dg.max()))
        report("mix", rows, before, after, 64 if rows <= 8 else 8)
        for room in (x, y, gains, scratch):
            room.free()
    for room in (a, b, down, up, block, norm):
        room.free()

    if earlier:
        return
    head = Kind(card, args.libraries, "head")
    raw = np.fromfile(args.capture / "head_greedy_half.input.in", np.float16)
    x = Room(card, raw)
    exact = Room(card, new.data("lm_head.weight"))
    panel = Room(card, new.data("lm_head.qpn4"))
    scores = Room(card, np.full((8, 248077), np.nan, np.float32))
    best = Room(card, np.full(8, -1, np.int32))
    partial = Room(card, np.zeros((8, 320, 8), np.uint32))
    for rows in (1, 2, 4, 8):
        both = dict(rows=rows, input=x, first=0, matrix=exact, scores=scores)
        before = head.door("greedy_half", **both, columns=248077, best=best)
        after = head.door("scan", **both, columns=248320, panel=panel, ids=best,
                          live=248077, take=1, partial=partial)
        before()
        card.wait()
        winners = best.get()[:rows]
        after()
        card.wait()
        selected = best.get()[:rows]
        print("head", rows, "winner changes", int(np.sum(winners != selected)))
        report("head", rows, before, after, 16)
    for room in (x, exact, panel, scores, best, partial):
        room.free()


if __name__ == "__main__":
    main()
