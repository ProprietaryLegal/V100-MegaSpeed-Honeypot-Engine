# SPDX-License-Identifier: Apache-2.0
"""eight_dense_bench.py LIB_DIR [--times]

Checks and cold 12-layer V100 alternating-lap benchmark for unified single-buffered `eight_dense.cu`:
  - `attention_eight_query`  (8192 x 1280)
  - `attention_eight_groups` (2 x 1024 x 4096, with late=0 and late=rows for rows=2..8)
  - `attention_eight_back`   (5120 x 2048)
  - `attention_eight_engram` (6400 x 6144)
  - Combined 12 cold layers of (eight_query + eight_groups+late + eight_back) vs r8-base.
"""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "kernels" / "test"))
from card import Card, Kind, Room  # noqa: E402
from compare import assert_same_bytes, open_base  # noqa: E402
from layer_text import make_next_half, q5_rooms, time_pair_steady  # noqa: E402

ROWS = 8
N_LAYERS = 12


def main() -> None:
    lib_dir = Path(sys.argv[1]).resolve()
    do_times = "--times" in sys.argv[2:]
    base_dir = (lib_dir.parents[1] / "r8-base" / lib_dir.name).resolve()
    assert base_dir.is_dir() and base_dir != lib_dir, f"missing r8-base at {base_dir}"

    card = Card(0)
    print(f"GPU: {card.name} | lib={lib_dir} | base={base_dir}", flush=True)
    ours = Kind(card, lib_dir, "attention")
    base = open_base(card, base_dir, "attention", ours.forms)
    rng = np.random.default_rng(20270108)

    rooms: list[Room] = []
    mk = lambda arr: (rooms.append(Room(card, np.ascontiguousarray(arr))), rooms[-1])[1]  # noqa: E731

    try:
        # 1. Bit-exact checks for all 4 doors (including rows=1..8 and late=0/rows for eight_groups)
        xq = mk((rng.standard_normal((ROWS, 1280)) * 0.25).astype(np.float16))
        xg = mk((rng.standard_normal((ROWS, 8192)) * 0.25).astype(np.float16))
        xb = mk((rng.standard_normal((ROWS, 2048)) * 0.25).astype(np.float16))
        xe = mk((rng.standard_normal((ROWS, 6144)) * 0.25).astype(np.float16))

        qc, qh, qs = q5_rooms(mk, rng, 8192, 1280)
        gc0, gh0, gs0 = q5_rooms(mk, rng, 1024, 4096)
        gc1, gh1, gs1 = q5_rooms(mk, rng, 1024, 4096)
        bc, bh, bs = q5_rooms(mk, rng, 5120, 2048)
        ec, eh, es = q5_rooms(mk, rng, 6400, 6144)

        sums_np = (rng.standard_normal((ROWS, 80, 32)) * 0.1).astype(np.float32)
        sums_np[:, :, 24] = np.abs(sums_np[:, :, 24]) + 1.0
        sums_r = mk(sums_np)
        half_r = mk(make_next_half(rng))

        for name, door, x, out_dim, w in (
            ("eight_query", "eight_query", xq, 8192, dict(codes0=qc, high0=qh, scale0=qs)),
            ("eight_back", "eight_back", xb, 5120, dict(codes0=bc, high0=bh, scale0=bs)),
            ("eight_engram", "eight_engram", xe, 6400, dict(codes0=ec, high0=eh, scale0=es)),
        ):
            o0 = mk(np.full((ROWS, out_dim), 77, np.float16))
            o1 = mk(np.full((ROWS, out_dim), 77, np.float16))
            base.door(door, hidden=x, output=o0, **w)()
            ours.door(door, hidden=x, output=o1, **w)()
            card.wait()
            got, want = o1.get(), o0.get()
            assert np.isfinite(got).all()
            assert_same_bytes(name, got, want)

        for rows in (1, 2, 5, 6, 7, 8):
            xr = mk(np.ascontiguousarray(xg.get()[:rows]))
            for late in (0, rows):
                o0 = mk(np.full((ROWS, 2048), 77, np.float16))
                o1 = mk(np.full((ROWS, 2048), 77, np.float16))
                p0 = mk(np.full((rows, 4), 77, np.float32))
                p1 = mk(np.full((rows, 4), 77, np.float32))
                m0 = mk(np.full((rows, 20), 77, np.float32))
                m1 = mk(np.full((rows, 20), 77, np.float32))
                kw = dict(rows=rows, hidden=xr, codes0=gc0, high0=gh0, scale0=gs0, codes1=gc1, high1=gh1, scale1=gs1, late=late)
                kw0 = kw | (dict(sums=sums_r, half=half_r, pre=p0, mix=m0) if late else dict(sums=None, half=None, pre=None, mix=None))
                kw1 = kw | (dict(sums=sums_r, half=half_r, pre=p1, mix=m1) if late else dict(sums=None, half=None, pre=None, mix=None))
                base.door("eight_groups", output=o0, **kw0)()
                ours.door("eight_groups", output=o1, **kw1)()
                card.wait()
                assert_same_bytes(f"eight_groups r={rows} l={late} out", o1.get()[:rows], o0.get()[:rows])
                if late:
                    assert_same_bytes(f"eight_groups r={rows} l={late} pre", p1.get(), p0.get())
                    assert_same_bytes(f"eight_groups r={rows} l={late} mix", m1.get(), m0.get())

        print("PASS  eight_{query,groups(late=0/rows,r=1..8),back,engram}: 0 bytes differ vs r8-base", flush=True)
        if not do_times:
            return

        # 2. Cold 12-layer timing (4 disjoint weight copies = 25-31 MB >> 6 MB L2)
        out_q = mk(np.zeros((ROWS, 8192), np.float16))
        out_g = mk(np.zeros((ROWS, 2048), np.float16))
        out_b = mk(np.zeros((ROWS, 5120), np.float16))
        pre_r = mk(np.zeros((ROWS, 4), np.float32))
        mix_r = mk(np.zeros((ROWS, 20), np.float32))

        copies = []
        for _ in range(4):
            copies.append(
                dict(
                    q=q5_rooms(mk, rng, 8192, 1280),
                    g0=q5_rooms(mk, rng, 1024, 4096),
                    g1=q5_rooms(mk, rng, 1024, 4096),
                    b=q5_rooms(mk, rng, 5120, 2048),
                )
            )

        def mk_q(k: Kind):
            return [k.door("eight_query", hidden=xq, codes0=copies[i % 4]["q"][0], high0=copies[i % 4]["q"][1], scale0=copies[i % 4]["q"][2], output=out_q) for i in range(N_LAYERS)]

        def mk_g(k: Kind, late: int):
            kw_l = dict(sums=sums_r, half=half_r, pre=pre_r, mix=mix_r) if late else dict(sums=None, half=None, pre=None, mix=None)
            return [
                k.door(
                    "eight_groups", rows=ROWS, hidden=xg,
                    codes0=copies[i % 4]["g0"][0], high0=copies[i % 4]["g0"][1], scale0=copies[i % 4]["g0"][2],
                    codes1=copies[i % 4]["g1"][0], high1=copies[i % 4]["g1"][1], scale1=copies[i % 4]["g1"][2],
                    output=out_g, late=late, **kw_l,
                )
                for i in range(N_LAYERS)
            ]

        def mk_b(k: Kind):
            return [k.door("eight_back", hidden=xb, codes0=copies[i % 4]["b"][0], high0=copies[i % 4]["b"][1], scale0=copies[i % 4]["b"][2], output=out_b) for i in range(N_LAYERS)]

        def mk_all(k: Kind):
            qs_, gs_, bs_ = mk_q(k), mk_g(k, ROWS), mk_b(k)
            calls = []
            for i in range(N_LAYERS):
                calls.extend([qs_[i], gs_[i], bs_[i]])
            return calls

        time_pair_steady(card, "eight_query (12 cold layers)", mk_q(base), mk_q(ours), N_LAYERS, reps=6, laps=24, warm_s=1.0)
        time_pair_steady(card, "eight_groups plain (12 cold layers)", mk_g(base, 0), mk_g(ours, 0), N_LAYERS, reps=6, laps=24, warm_s=1.0)
        time_pair_steady(card, "eight_groups+late (12 cold layers)", mk_g(base, ROWS), mk_g(ours, ROWS), N_LAYERS, reps=6, laps=24, warm_s=1.0)
        time_pair_steady(card, "eight_back (12 cold layers)", mk_b(base), mk_b(ours), N_LAYERS, reps=6, laps=24, warm_s=1.0)
        time_pair_steady(card, "eight q+g(late)+b (12 cold layers)", mk_all(base), mk_all(ours), N_LAYERS, reps=6, laps=24, warm_s=1.5)
    finally:
        for r in rooms:
            r.free()


if __name__ == "__main__":
    main()
