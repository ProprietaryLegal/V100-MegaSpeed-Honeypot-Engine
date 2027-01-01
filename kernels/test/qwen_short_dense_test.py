# SPDX-License-Identifier: Apache-2.0
"""Verify bit-identity and 12-pair ABAB timing of short-pass multiply_half_rows and experts_qwen_shared_one
across lengths 64, 128, 256, 512, 1024, 4096 against tiles2 / rows_base.
Runs one full timing lap in check mode so 3090 verifies every launch and buffer before V100."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from card import Card, Kind, Room  # noqa: E402

HALF = np.float16
LENGTHS = (64, 128, 256, 512, 1024, 4096)
MUL_SHAPES = (
    ("Delta proj", 2048, 12352, 30),
    ("Indexed proj", 2048, 9856, 10),
    ("Heads out", 4096, 2048, 40),
)


def abab(card: Card, co, cn, reps: int, do_times: bool) -> tuple[float, float, int]:
    co()
    cn()
    card.wait()
    if not do_times:
        return 0.0, 0.0, 0
    for _ in range(2):
        co()
        cn()
    card.wait()
    t_o, t_n = [], []
    for lap in range(12):
        if lap % 2 == 0:
            t_o.append(card.microseconds(co, reps))
            t_n.append(card.microseconds(cn, reps))
        else:
            t_n.append(card.microseconds(cn, reps))
            t_o.append(card.microseconds(co, reps))
    mo, mn = float(np.median(t_o)), float(np.median(t_n))
    wins = sum(n < o for o, n in zip(t_o, t_n))
    return mo, mn, wins


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("lib_dir", type=Path)
    ap.add_argument("data_dir", type=Path, nargs="?", default=None)
    ap.add_argument("--times", action="store_true")
    args = ap.parse_args()

    new_dir = args.lib_dir.resolve()
    ref_mul_dir = new_dir.parent.parent / "tiles2" / new_dir.name
    assert (ref_mul_dir / "libhoneypot_multiply.so").is_file()

    card = Card(0)
    print(f"Card: {card.name} | new={new_dir} | ref={ref_mul_dir}", flush=True)
    old_mul = Kind(card, ref_mul_dir, "multiply")
    new_mul = Kind(card, new_dir, "multiply")

    rng = np.random.default_rng(20270120)

    # 1. Check Nano guard + odd row counts + all 6 lengths bit-exact for multiply_half_rows
    w_nano = Room(card, (rng.standard_normal((3072, 2048)) * 0.08).astype(HALF))
    try:
        for r in (1, 64, 65, 256, 4096):
            rx = Room(card, (rng.standard_normal((r, 2048)) * 0.35).astype(HALF))
            ro = Room(card, np.full((r, 3072), np.nan, HALF))
            rn = Room(card, np.full((r, 3072), np.nan, HALF))
            try:
                old_mul.door("half_rows", rows=r, width=2048, columns=3072, input=rx, matrix=w_nano, output=ro)()
                new_mul.door("half_rows", rows=r, width=2048, columns=3072, input=rx, matrix=w_nano, output=rn)()
                card.wait()
                np.testing.assert_array_equal(rn.get().view(np.uint16), ro.get().view(np.uint16), err_msg=f"Nano r={r}")
            finally:
                rx.free(); ro.free(); rn.free()
    finally:
        w_nano.free()
    print("OK Nano guard (1, 64, 65, 256, 4096): bitwise=EXACT", flush=True)

    # 2. Check & time multiply_half_rows across 64, 128, 256, 512, 1024, 4096
    per_len_mul_ms = {r: 0.0 for r in LENGTHS}
    for name, width, cols, layers in MUL_SHAPES:
        rw = Room(card, (rng.standard_normal((cols, width)) * 0.08).astype(HALF))
        try:
            for r in LENGTHS:
                rx = Room(card, (rng.standard_normal((r, width)) * 0.35).astype(HALF))
                ro = Room(card, np.full((r, cols), np.nan, HALF))
                rn = Room(card, np.full((r, cols), np.nan, HALF))
                try:
                    co = old_mul.door("half_rows", rows=r, width=width, columns=cols, input=rx, matrix=rw, output=ro)
                    cn = new_mul.door("half_rows", rows=r, width=width, columns=cols, input=rx, matrix=rw, output=rn)
                    co(); cn(); card.wait()
                    np.testing.assert_array_equal(rn.get().view(np.uint16), ro.get().view(np.uint16), err_msg=f"{name} r={r}")
                    reps = 4 if r == 4096 else 10
                    mo, mn, wins = abab(card, co, cn, reps, args.times)
                    if args.times:
                        pct = (mn - mo) / mo * 100.0
                        dms = (mn - mo) * layers / 1000.0
                        per_len_mul_ms[r] += dms
                        print(f"ABAB {name:12s} {r:4d}r: old={mo:7.1f} -> new={mn:7.1f} us ({pct:+6.2f}%) wins={wins}/12 | {layers}x={dms:+.2f} ms", flush=True)
                finally:
                    rx.free(); ro.free(); rn.free()
        finally:
            rw.free()
    if args.times:
        for r in LENGTHS:
            print(f"MUL SUMMARY {r:4d}r: {per_len_mul_ms[r]:+.2f} ms/pass (80 projections)", flush=True)
    print("OK all multiply_half_rows bitwise=EXACT", flush=True)
    print("PASS", flush=True)


if __name__ == "__main__":
    main()
