# SPDX-License-Identifier: Apache-2.0
"""Verify and time eight_clock against per-chat latent_clock launches (indexed and non-indexed).

PYTHONPATH=kernels/test python3 crates/deepseek/tests/round_eight_clock.py BUILD_DIR [--times]
"""
from __future__ import annotations

from pathlib import Path
from statistics import median
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "kernels/test"))
from card import Card, Kind, Room


def equal_bytes(label: str, got: np.ndarray, want: np.ndarray) -> None:
    assert got.shape == want.shape and got.dtype == want.dtype, (label, got.shape, want.shape)
    bad = np.flatnonzero(got.ravel().view(np.uint8) != want.ravel().view(np.uint8))
    assert not len(bad), f"{label}: {len(bad)} differing bytes starting at offset {int(bad[0])}"


def check_case(card: Card, attn: Kind, label: str, specs: list[tuple[int, int]], both: bool) -> None:
    counts = tuple([rc for rc, _ in specs] + [0] * (4 - len(specs)))
    rooms: list[Room] = []
    def put(a: np.ndarray) -> Room:
        r = Room(card, a)
        rooms.append(r)
        return r

    try:
        metas = [None] * 4
        pi8, vi8, ai8 = [None] * 4, [None] * 4, [None] * 4
        pn8, vn8, an8 = [None] * 4, [None] * 4, [None] * 4
        ref = []
        for ci, (rc, pos0) in enumerate(specs):
            m = np.zeros(8, dtype=np.int32)
            m[1] = pos0
            metas[ci] = put(m)
            pi8[ci] = put(np.full(6, 99, dtype=np.uint64))
            vi8[ci] = put(np.full(6, 9, dtype=np.uint8))
            ai8[ci] = put(np.full((6, 64), np.nan, dtype=np.float32))
            if both:
                pn8[ci] = put(np.full(6, 99, dtype=np.uint64))
                vn8[ci] = put(np.full(6, 9, dtype=np.uint8))
                an8[ci] = put(np.full((6, 64), np.nan, dtype=np.float32))
            # Reference per-chat latent_clock.
            pi_r = put(np.zeros(6, dtype=np.uint64))
            vi_r = put(np.zeros(6, dtype=np.uint8))
            ai_r = put(np.zeros((6, 64), dtype=np.float32))
            attn.door("latent_clock", rows=rc, first=0, indexed=True, meta=metas[ci],
                      positions=pi_r, valid=vi_r, angles=ai_r, scores=None, taken=None, made=None)()
            pn_r = vn_r = an_r = None
            if both:
                pn_r = put(np.zeros(6, dtype=np.uint64))
                vn_r = put(np.zeros(6, dtype=np.uint8))
                an_r = put(np.zeros((6, 64), dtype=np.float32))
                attn.door("latent_clock", rows=rc, first=0, indexed=False, meta=metas[ci],
                          positions=pn_r, valid=vn_r, angles=an_r, scores=None, taken=None, made=None)()
            ref.append((pi_r, vi_r, ai_r, pn_r, vn_r, an_r))

        attn.door(
            "eight_clock",
            counts=counts,
            both=both,
            meta0=metas[0], meta1=metas[1], meta2=metas[2], meta3=metas[3],
            positions0=pi8[0], positions1=pi8[1], positions2=pi8[2], positions3=pi8[3],
            valid0=vi8[0], valid1=vi8[1], valid2=vi8[2], valid3=vi8[3],
            angles0=ai8[0], angles1=ai8[1], angles2=ai8[2], angles3=ai8[3],
            near_positions0=pn8[0], near_positions1=pn8[1], near_positions2=pn8[2], near_positions3=pn8[3],
            near_valid0=vn8[0], near_valid1=vn8[1], near_valid2=vn8[2], near_valid3=vn8[3],
            near_angles0=an8[0], near_angles1=an8[1], near_angles2=an8[2], near_angles3=an8[3],
        )()
        card.wait()
        for ci, (pi_r, vi_r, ai_r, pn_r, vn_r, an_r) in enumerate(ref):
            equal_bytes(f"{label} chat{ci} pos_i", pi8[ci].get(), pi_r.get())
            equal_bytes(f"{label} chat{ci} val_i", vi8[ci].get(), vi_r.get())
            equal_bytes(f"{label} chat{ci} ang_i", ai8[ci].get(), ai_r.get())
            if both:
                equal_bytes(f"{label} chat{ci} pos_n", pn8[ci].get(), pn_r.get())
                equal_bytes(f"{label} chat{ci} val_n", vn8[ci].get(), vn_r.get())
                equal_bytes(f"{label} chat{ci} ang_n", an8[ci].get(), an_r.get())
        print(f"OK {label}: counts={counts} both={both}")
    finally:
        for r in rooms:
            r.free()


def check_faults(card: Card, attn: Kind) -> None:
    rooms: list[Room] = []
    def put(a: np.ndarray) -> Room:
        r = Room(card, a)
        rooms.append(r)
        return r

    try:
        m0, m1 = put(np.zeros(8, dtype=np.int32)), put(np.zeros(8, dtype=np.int32))
        p0, p1 = put(np.zeros(6, dtype=np.uint64)), put(np.zeros(6, dtype=np.uint64))
        v0, v1 = put(np.zeros(6, dtype=np.uint8)), put(np.zeros(6, dtype=np.uint8))
        a0, a1 = put(np.zeros((6, 64), dtype=np.float32)), put(np.zeros((6, 64), dtype=np.float32))
        base = dict(
            counts=(2, 2, 0, 0), both=False,
            meta0=m0, meta1=m1, meta2=None, meta3=None,
            positions0=p0, positions1=p1, positions2=None, positions3=None,
            valid0=v0, valid1=v1, valid2=None, valid3=None,
            angles0=a0, angles1=a1, angles2=None, angles3=None,
            near_positions0=None, near_positions1=None, near_positions2=None, near_positions3=None,
            near_valid0=None, near_valid1=None, near_valid2=None, near_valid3=None,
            near_angles0=None, near_angles1=None, near_angles2=None, near_angles3=None,
        )
        for bad in ({"counts": (0, 2, 0, 0)}, {"counts": (2, 0, 2, 0)}, {"meta1": None}, {"both": True}):
            try:
                attn.door("eight_clock", **{**base, **bad})()
                raise AssertionError(f"eight_clock accepted {bad}")
            except RuntimeError:
                pass
        print("OK faults: 4 refusal cases caught")
    finally:
        for r in rooms:
            r.free()


def bench_v100(card: Card, attn: Kind) -> None:
    reps = 16
    for both, board in ((True, "boardX(both)"), (False, "boardYP(idx)")):
        for label, specs in (
            ("2chats(4+4)", [(4, 24000), (4, 12000)]),
            ("3chats(3+3+2)", [(3, 28000), (3, 14000), (2, 1800)]),
            ("4chats(2+2+2+2)", [(2, 30000), (2, 18000), (2, 6000), (2, 900)]),
        ):
            counts = tuple([rc for rc, _ in specs] + [0] * (4 - len(specs)))
            rooms: list[Room] = []
            def put(a: np.ndarray) -> Room:
                r = Room(card, a)
                rooms.append(r)
                return r
            try:
                old_fns, new_fns = [], []
                for _ in range(reps):
                    metas = [None] * 4
                    pi, vi, ai = [None] * 4, [None] * 4, [None] * 4
                    pn, vn, an = [None] * 4, [None] * 4, [None] * 4
                    for ci, (rc, pos0) in enumerate(specs):
                        m = np.zeros(8, dtype=np.int32)
                        m[1] = pos0
                        metas[ci] = put(m)
                        pi[ci] = put(np.zeros(6, dtype=np.uint64))
                        vi[ci] = put(np.zeros(6, dtype=np.uint8))
                        ai[ci] = put(np.zeros((6, 64), dtype=np.float32))
                        if both:
                            pn[ci] = put(np.zeros(6, dtype=np.uint64))
                            vn[ci] = put(np.zeros(6, dtype=np.uint8))
                            an[ci] = put(np.zeros((6, 64), dtype=np.float32))
                            old_fns.append(attn.door("latent_clock", rows=rc, first=0, indexed=False, meta=metas[ci],
                                                     positions=pn[ci], valid=vn[ci], angles=an[ci], scores=None, taken=None, made=None))
                        old_fns.append(attn.door("latent_clock", rows=rc, first=0, indexed=True, meta=metas[ci],
                                                 positions=pi[ci], valid=vi[ci], angles=ai[ci], scores=None, taken=None, made=None))
                    new_fns.append(attn.door(
                        "eight_clock", counts=counts, both=both,
                        meta0=metas[0], meta1=metas[1], meta2=metas[2], meta3=metas[3],
                        positions0=pi[0], positions1=pi[1], positions2=pi[2], positions3=pi[3],
                        valid0=vi[0], valid1=vi[1], valid2=vi[2], valid3=vi[3],
                        angles0=ai[0], angles1=ai[1], angles2=ai[2], angles3=ai[3],
                        near_positions0=pn[0], near_positions1=pn[1], near_positions2=pn[2], near_positions3=pn[3],
                        near_valid0=vn[0], near_valid1=vn[1], near_valid2=vn[2], near_valid3=vn[3],
                        near_angles0=an[0], near_angles1=an[1], near_angles2=an[2], near_angles3=an[3],
                    ))

                def run_all(fns: list) -> None:
                    for fn in fns:
                        fn()

                run_all(old_fns)
                run_all(new_fns)
                card.wait()
                t_old, t_new = [], []
                for lap in range(7):
                    order = ((old_fns, t_old), (new_fns, t_new)) if lap % 2 == 0 else ((new_fns, t_new), (old_fns, t_old))
                    for fns, dst in order:
                        dst.append(card.microseconds(lambda f=fns: run_all(f), 20) / reps)
                mo, mn = median(t_old), median(t_new)
                print(
                    f"TIME clock {board:13s} {label:16s} old={mo:5.2f} us  new={mn:5.2f} us  delta={mo - mn:+5.2f} us ({mo / mn:.2f}x)",
                    flush=True,
                )
            finally:
                for r in rooms:
                    r.free()


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: round_eight_clock.py BUILD_DIR [--times]")
    build = Path(sys.argv[1])
    times = "--times" in sys.argv[2:]
    card = Card(0)
    print(f"{card.name} {build}", flush=True)
    attn = Kind(card, build, "attention")

    check_case(card, attn, "2chats_both", [(4, 0), (4, 500000)], both=True)
    check_case(card, attn, "3chats_both", [(3, 15), (3, 1048570), (2, 200)], both=True)
    check_case(card, attn, "4chats_idx", [(2, 1), (2, 256), (2, 65536), (2, 1048574)], both=False)
    check_case(card, attn, "1chat_idx", [(6, 4096)], both=False)
    check_faults(card, attn)
    if times:
        if "V100" not in card.name:
            raise SystemExit("--times requires a V100")
        bench_v100(card, attn)
    print("ALL PASS", flush=True)


if __name__ == "__main__":
    main()
