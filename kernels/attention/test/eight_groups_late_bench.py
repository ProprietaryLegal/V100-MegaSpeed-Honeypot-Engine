# SPDX-License-Identifier: Apache-2.0
"""eight_groups_late_bench.py LIB_DIR [--times]

Checks and V100 alternating-lap CUDA-graph timer for fusing `experts_eight_balance` into block 64
of `attention_eight_groups` (leaving plain `eight_groups` with `late=0` untouched).
Verifies 0 bytes other on `output`, `pre`, and `mix` for every row count 2..=8 against separate
`experts_eight_balance` + `attention_eight_groups(late=0)`, and checks plain `eight_groups(late=0)`
has no regression.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "kernels" / "test"))
from card import Card, Kind, Room  # noqa: E402
from compare import assert_same_bytes, time_pair  # noqa: E402

H = 5120
HALF_BYTES = 1976832


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: eight_groups_late_bench.py LIB_DIR [--times]")
    lib_dir = Path(sys.argv[1]).resolve()
    do_times = "--times" in sys.argv[2:]
    card = Card(0)
    print(f"GPU: {card.name} | lib={lib_dir}", flush=True)
    attn = Kind(card, lib_dir, "attention")
    exp = Kind(card, lib_dir, "experts")
    rng = np.random.default_rng(202701019)

    rooms: list[Room] = []
    mk = lambda arr: (rooms.append(Room(card, arr)), rooms[-1])[1]  # noqa: E731

    try:
        c0 = mk(rng.integers(0, 256, size=(1024, 2048), dtype=np.uint8))
        h0 = mk(rng.integers(0, 0xFFFFFFFF, size=(1024, 128), dtype=np.uint32))
        s0 = mk(rng.uniform(0.005, 0.02, size=(1024, 128, 2)).astype(np.float16))
        c1 = mk(rng.integers(0, 256, size=(1024, 2048), dtype=np.uint8))
        h1 = mk(rng.integers(0, 0xFFFFFFFF, size=(1024, 128), dtype=np.uint32))
        s1 = mk(rng.uniform(0.005, 0.02, size=(1024, 128, 2)).astype(np.float16))

        half_host = np.zeros(HALF_BYTES // 4, dtype=np.float32)
        half_host[24 * 4 * H : 24 * 4 * H + 3] = np.array([0.05, 0.05, 0.05], dtype=np.float32)
        half_host[24 * 4 * H + 64 : 24 * 4 * H + 64 + 24] = rng.standard_normal(24).astype(np.float32) * 0.1
        half_r = mk(half_host.view(np.uint8))

        sums_np = (rng.standard_normal((8, 80, 32)) * 0.1).astype(np.float32)
        sums_np[:, :, 24] = np.abs(sums_np[:, :, 24]) + 1.0
        sums_r = mk(sums_np)
        x8_np = (rng.standard_normal((8, 8192)) * 0.25).astype(np.float16)

        for rows in range(2, 9):
            x_r = mk(np.ascontiguousarray(x8_np[:rows]))
            out_ref = mk(np.zeros((8, 2048), np.float16))
            pre_ref = mk(np.zeros((rows, 4), np.float32))
            mix_ref = mk(np.zeros((rows, 20), np.float32))
            out_new = mk(np.zeros((8, 2048), np.float16))
            pre_new = mk(np.zeros((rows, 4), np.float32))
            mix_new = mk(np.zeros((rows, 20), np.float32))

            exp.door("eight_balance", rows=rows, sums=sums_r, half=half_r, pre=pre_ref, mix=mix_ref)()
            attn.door(
                "eight_groups", rows=rows, hidden=x_r,
                codes0=c0, high0=h0, scale0=s0, codes1=c1, high1=h1, scale1=s1,
                output=out_ref, late=0, sums=None, half=None, pre=None, mix=None,
            )()
            attn.door(
                "eight_groups", rows=rows, hidden=x_r,
                codes0=c0, high0=h0, scale0=s0, codes1=c1, high1=h1, scale1=s1,
                output=out_new, late=rows, sums=sums_r, half=half_r, pre=pre_new, mix=mix_new,
            )()
            card.wait()
            assert_same_bytes(f"rows={rows} output", out_new.get()[:rows], out_ref.get()[:rows])
            assert_same_bytes(f"rows={rows} pre", pre_new.get(), pre_ref.get())
            assert_same_bytes(f"rows={rows} mix", mix_new.get(), mix_ref.get())

        print("PASS  eight_groups+late: 0 bytes other vs eight_balance + eight_groups(late=0) for rows=2..8", flush=True)

        if not do_times:
            print("ALL HELD", flush=True)
            return

        for rows in (2, 6, 8):
            x_r = mk(np.ascontiguousarray(x8_np[:rows]))
            out_r = mk(np.zeros((8, 2048), np.float16))
            pre_r = mk(np.zeros((rows, 4), np.float32))
            mix_r = mk(np.zeros((rows, 20), np.float32))
            old_c = [
                exp.door("eight_balance", rows=rows, sums=sums_r, half=half_r, pre=pre_r, mix=mix_r),
                attn.door(
                    "eight_groups", rows=rows, hidden=x_r,
                    codes0=c0, high0=h0, scale0=s0, codes1=c1, high1=h1, scale1=s1,
                    output=out_r, late=0, sums=None, half=None, pre=None, mix=None,
                ),
            ]
            new_c = [
                attn.door(
                    "eight_groups", rows=rows, hidden=x_r,
                    codes0=c0, high0=h0, scale0=s0, codes1=c1, high1=h1, scale1=s1,
                    output=out_r, late=rows, sums=sums_r, half=half_r, pre=pre_r, mix=mix_r,
                ),
            ]
            time_pair(card, f"eight_groups+late rows={rows} (eight_balance+eight_groups -> fused)", old_c, new_c, 1, reps=40, laps=12)

        # Also check plain eight_groups(late=0) vs eight_groups(late=8) (and verify plain time alone)
        x8_r = mk(x8_np)
        out_r = mk(np.zeros((8, 2048), np.float16))
        pre_r = mk(np.zeros((8, 4), np.float32))
        mix_r = mk(np.zeros((8, 20), np.float32))
        plain_c = [
            attn.door(
                "eight_groups", rows=8, hidden=x8_r,
                codes0=c0, high0=h0, scale0=s0, codes1=c1, high1=h1, scale1=s1,
                output=out_r, late=0, sums=None, half=None, pre=None, mix=None,
            )
        ]
        late_c = [
            attn.door(
                "eight_groups", rows=8, hidden=x8_r,
                codes0=c0, high0=h0, scale0=s0, codes1=c1, high1=h1, scale1=s1,
                output=out_r, late=8, sums=sums_r, half=half_r, pre=pre_r, mix=mix_r,
            )
        ]
        time_pair(card, "eight_groups rows=8 plain(late=0) vs fused(late=8)", plain_c, late_c, 1, reps=40, laps=12)
    finally:
        for r in rooms:
            r.free()
    print("ALL HELD", flush=True)


if __name__ == "__main__":
    main()
