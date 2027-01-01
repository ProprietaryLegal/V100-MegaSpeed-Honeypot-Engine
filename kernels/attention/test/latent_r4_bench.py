# SPDX-License-Identifier: Apache-2.0
"""latent_r4_bench.py LIB_DIR [--times]

Checks and V100 alternating-lap CUDA-graph timer for Point 2 (`attention` small-program fusions):
  2A. `latent_compress_pair`   vs `base` (`latent_reset` + `latent_pair` + `latent_append`)
  2B. `latent_compress_single` vs `base` (`latent_reset` + `latent_single` + `latent_append`)
  2D. `latent_clock_both`      vs `base` (`latent_clock(false)` + `latent_clock(true)`)
"""
from __future__ import annotations

import ctypes as C
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "kernels" / "test"))
from card import Card, Kind, Room  # noqa: E402
from compare import assert_same_bytes, open_base, time_pair  # noqa: E402

ROWS = 6


def check_compress_pair(card: Card, ours: Kind, base: Kind, rng: np.random.Generator, do_times: bool) -> None:
    rooms: list[Room] = []
    mk = lambda arr: (rooms.append(Room(card, arr)), rooms[-1])[1]  # noqa: E731
    try:
        groups = 8192
        hid_np = (rng.standard_normal((8, 5120)) * 0.4).astype(np.float16)
        # Random finite BF16 weights (avoid NaN/Inf exponent 0x7f80).
        mat_f32 = (rng.standard_normal((64 * 2 * 8 * 2 * 320 * 8,)) * 0.05).astype(np.float32)
        mat_np = (mat_f32.view(np.uint32) >> 16).astype(np.uint16).reshape(64, 2, 8, 2, 320, 8)
        norm_np = rng.uniform(0.5, 1.5, size=(512,)).astype(np.float32)
        knorm_np = rng.uniform(0.5, 1.5, size=(128,)).astype(np.float32)
        wk_np = (rng.standard_normal((8, 4, 16, 32, 4)) * 0.05).astype(np.float32)
        tails0 = (rng.standard_normal((256, 2, 512)) * 0.3).astype(np.float32)
        cache0 = rng.integers(0, 256, size=(groups, 356), dtype=np.uint8)

        mat_r, norm_r, knorm_r, wk_r = mk(mat_np), mk(norm_np), mk(knorm_np), mk(wk_np)
        st_o, st_b = mk(np.zeros(1, np.uint32)), mk(np.zeros(1, np.uint32))

        for rows, first in ((8, 1000), (8, 1001), (7, 1001), (7, 1000), (6, 1000), (6, 1001), (5, 0), (3, 1), (1, 2001), (1, 2000)):
            tiles = (rows + 5) // 6
            state_o, state_b = mk(np.zeros((tiles, 26144), np.uint8)), mk(np.zeros((tiles, 26144), np.uint8))
            hid_r = mk(hid_np[:rows].copy())
            meta_r = mk(np.array([1, first, 0, 0, 0, 0, 0, rows], np.int32))
            tails_o, tails_b = mk(tails0.copy()), mk(tails0.copy())
            cache_o, cache_b = mk(cache0.copy()), mk(cache0.copy())
            pos_o, pos_b = mk(np.zeros(rows, np.uint64)), mk(np.zeros(rows, np.uint64))
            val_o, val_b = mk(np.zeros(rows, np.uint8)), mk(np.zeros(rows, np.uint8))
            ang_o, ang_b = mk(np.zeros((rows + 1, 64), np.float32)), mk(np.zeros((rows + 1, 64), np.float32))
            part_o, part_b = mk(np.zeros((2, 512), np.float32)), mk(np.zeros((2, 512), np.float32))
            cmp_o, cmp_b = mk(np.zeros((rows, 512), np.float16)), mk(np.zeros((rows, 512), np.float16))
            trn_o, trn_b = mk(np.zeros((rows, 128), np.float16)), mk(np.zeros((rows, 128), np.float16))

            base.door("latent_reset", status=st_b, rows=rows, meta=meta_r, state=state_b,
                      positions=pos_b, valid=val_b, angles=ang_b, partial=part_b, tails=tails_b)()
            base.door("latent_pair", rows=rows, hidden=hid_r, matrix=mat_r, state=state_b)()
            base.door("latent_append", status=st_b, rows=rows, ratio=2, groups=groups, state=state_b,
                      positions=pos_b, valid=val_b, angles=ang_b, norm=norm_r, key_norm=knorm_r, wk=wk_r,
                      partial=part_b, tails=tails_b, cache=cache_b, compact=cmp_b, turned=trn_b)()

            ours.door("latent_compress_pair", status=st_o, rows=rows, groups=groups, meta=meta_r,
                      hidden=hid_r, matrix=mat_r, norm=norm_r, key_norm=knorm_r, wk=wk_r,
                      tails=tails_o, cache=cache_o, state=state_o, positions=pos_o, valid=val_o,
                      angles=ang_o, partial=part_o, compact=cmp_o, turned=trn_o)()
            card.wait()
            assert int(st_o.get()[0]) == 0 and int(st_b.get()[0]) == 0
            tag = f"compress_pair rows={rows} first={first}"
            # state is internal scratch between pair and append (never read after compress).
            assert_same_bytes(f"{tag} positions", pos_o.get(), pos_b.get())
            assert_same_bytes(f"{tag} valid", val_o.get(), val_b.get())
            assert_same_bytes(f"{tag} angles", ang_o.get(), ang_b.get())
            assert_same_bytes(f"{tag} partial", part_o.get(), part_b.get())
            assert_same_bytes(f"{tag} compact", cmp_o.get(), cmp_b.get())
            assert_same_bytes(f"{tag} turned", trn_o.get(), trn_b.get())
            assert_same_bytes(f"{tag} tails", tails_o.get(), tails_b.get())
            assert_same_bytes(f"{tag} cache", cache_o.get(), cache_b.get())

        # Fault 14 (bad meta[1]) and Fault 15 (group >= groups) check.
        state_o, state_b = mk(np.zeros((1, 26144), np.uint8)), mk(np.zeros((1, 26144), np.uint8))
        bad_meta = mk(np.array([1, 1048575, 0, 0, 0, 0, 0, 6], np.int32))
        st_o.put(np.zeros(1, np.uint32))
        hid6 = mk(hid_np[:6].copy())
        pos6 = mk(np.zeros(6, np.uint64))
        val6 = mk(np.zeros(6, np.uint8))
        ang6 = mk(np.zeros((7, 64), np.float32))
        part6 = mk(np.zeros((2, 512), np.float32))
        cmp6 = mk(np.zeros((6, 512), np.float16))
        trn6 = mk(np.zeros((6, 128), np.float16))
        tails_w = mk(tails0.copy())
        cache_w = mk(cache0.copy())
        ours.door("latent_compress_pair", status=st_o, rows=6, groups=groups, meta=bad_meta,
                  hidden=hid6, matrix=mat_r, norm=norm_r, key_norm=knorm_r, wk=wk_r,
                  tails=tails_w, cache=cache_w, state=state_o, positions=pos6, valid=val6,
                  angles=ang6, partial=part6, compact=cmp6, turned=trn6)()
        card.wait()
        assert int(st_o.get()[0]) == 14, f"expected fault 14, got {st_o.get()[0]}"

        bad_meta15 = mk(np.array([1, groups * 2, 0, 0, 0, 0, 0, 6], np.int32))
        st_o.put(np.zeros(1, np.uint32))
        ours.door("latent_compress_pair", status=st_o, rows=6, groups=groups, meta=bad_meta15,
                  hidden=hid6, matrix=mat_r, norm=norm_r, key_norm=knorm_r, wk=wk_r,
                  tails=tails_w, cache=cache_w, state=state_o, positions=pos6, valid=val6,
                  angles=ang6, partial=part6, compact=cmp6, turned=trn6)()
        card.wait()
        assert int(st_o.get()[0]) == 15, f"expected fault 15, got {st_o.get()[0]}"

        print("PASS  2A latent_compress_pair: bit-for-bit == base reset+pair+append (rows=1..8, odd/even, faults 14/15)", flush=True)

        if do_times:
            # 2 disjoint 10.5 MB matrices = 21 MB >> 6 MB L2.
            n_layers = 6
            mats = [mat_r, mk(mat_np.copy())]
            for nrows in (6, 8):
                tiles = (nrows + 5) // 6
                st_o_r, st_b_r = mk(np.zeros((tiles, 26144), np.uint8)), mk(np.zeros((tiles, 26144), np.uint8))
                hid_t = mk(hid_np[:nrows].copy())
                meta_t = mk(np.array([1, 1001, 0, 0, 0, 0, 0, nrows], np.int32))
                pos_t = mk(np.zeros(nrows, np.uint64))
                val_t = mk(np.zeros(nrows, np.uint8))
                ang_t = mk(np.zeros((nrows + 1, 64), np.float32))
                cmp_t = mk(np.zeros((nrows, 512), np.float16))
                trn_t = mk(np.zeros((nrows, 128), np.float16))
                st_o.put(np.zeros(1, np.uint32))
                st_b.put(np.zeros(1, np.uint32))
                old_c: list[Callable[[], None]] = []
                new_c: list[Callable[[], None]] = []
                for i in range(n_layers):
                    m_i = mats[i % 2]
                    old_c.append(base.door("latent_reset", status=st_b, rows=nrows, meta=meta_t, state=st_b_r,
                                           positions=pos_t, valid=val_t, angles=ang_t, partial=part6, tails=tails_w))
                    old_c.append(base.door("latent_pair", rows=nrows, hidden=hid_t, matrix=m_i, state=st_b_r))
                    old_c.append(base.door("latent_append", status=st_b, rows=nrows, ratio=2, groups=groups, state=st_b_r,
                                           positions=pos_t, valid=val_t, angles=ang_t, norm=norm_r, key_norm=knorm_r, wk=wk_r,
                                           partial=part6, tails=tails_w, cache=cache_w, compact=cmp_t, turned=trn_t))
                    new_c.append(ours.door("latent_compress_pair", status=st_o, rows=nrows, groups=groups, meta=meta_t,
                                           hidden=hid_t, matrix=m_i, norm=norm_r, key_norm=knorm_r, wk=wk_r,
                                           tails=tails_w, cache=cache_w, state=st_o_r, positions=pos_t, valid=val_t,
                                           angles=ang_t, partial=part6, compact=cmp_t, turned=trn_t))
                time_pair(card, f"2A reset+pair+append -> compress_pair {nrows}r (6 cold layers)", old_c, new_c, n_layers, reps=25, laps=12)
    finally:
        for r in rooms:
            r.free()


def check_compress_single(card: Card, ours: Kind, base: Kind, rng: np.random.Generator, do_times: bool) -> None:
    rooms: list[Room] = []
    mk = lambda arr: (rooms.append(Room(card, arr)), rooms[-1])[1]  # noqa: E731
    try:
        groups = 8192
        hid_np = (rng.standard_normal((8, 5120)) * 0.4).astype(np.float16)
        mat_np = (rng.standard_normal((512, 5120)) * 0.05).astype(np.float16)
        norm_np = rng.uniform(0.5, 1.5, size=(512,)).astype(np.float32)
        knorm_np = rng.uniform(0.5, 1.5, size=(128,)).astype(np.float32)
        wk_np = (rng.standard_normal((8, 4, 16, 32, 4)) * 0.05).astype(np.float32)
        cache0 = rng.integers(0, 256, size=(groups, 356), dtype=np.uint8)

        mat_r, norm_r, knorm_r, wk_r = mk(mat_np), mk(norm_np), mk(knorm_np), mk(wk_np)
        st_o, st_b = mk(np.zeros(1, np.uint32)), mk(np.zeros(1, np.uint32))

        for rows, first in ((8, 1000), (7, 1001), (6, 1000), (3, 0), (1, 2001)):
            tiles = (rows + 5) // 6
            state_o, state_b = mk(np.zeros((tiles, 26144), np.uint8)), mk(np.zeros((tiles, 26144), np.uint8))
            hid_r = mk(hid_np[:rows].copy())
            meta_r = mk(np.array([1, first, 0, 0, 0, 0, 0, rows], np.int32))
            cache_o, cache_b = mk(cache0.copy()), mk(cache0.copy())
            pos_o, pos_b = mk(np.zeros(rows, np.uint64)), mk(np.zeros(rows, np.uint64))
            val_o, val_b = mk(np.zeros(rows, np.uint8)), mk(np.zeros(rows, np.uint8))
            ang_o, ang_b = mk(np.zeros((rows + 1, 64), np.float32)), mk(np.zeros((rows + 1, 64), np.float32))
            cmp_o, cmp_b = mk(np.zeros((rows, 512), np.float16)), mk(np.zeros((rows, 512), np.float16))
            trn_o, trn_b = mk(np.zeros((rows, 128), np.float16)), mk(np.zeros((rows, 128), np.float16))

            base.door("latent_reset", status=st_b, rows=rows, meta=meta_r, state=state_b,
                      positions=pos_b, valid=val_b, angles=ang_b, partial=None, tails=None)()
            base.door("latent_single", rows=rows, hidden=hid_r, matrix=mat_r, state=state_b)()
            base.door("latent_append", status=st_b, rows=rows, ratio=1, groups=groups, state=state_b,
                      positions=pos_b, valid=val_b, angles=ang_b, norm=norm_r, key_norm=knorm_r, wk=wk_r,
                      partial=None, tails=None, cache=cache_b, compact=cmp_b, turned=trn_b)()

            ours.door("latent_compress_single", status=st_o, rows=rows, groups=groups, meta=meta_r,
                      hidden=hid_r, matrix=mat_r, norm=norm_r, key_norm=knorm_r, wk=wk_r,
                      cache=cache_o, state=state_o, positions=pos_o, valid=val_o,
                      angles=ang_o, compact=cmp_o, turned=trn_o)()
            card.wait()
            assert int(st_o.get()[0]) == 0 and int(st_b.get()[0]) == 0
            tag = f"compress_single rows={rows} first={first}"
            # state is internal scratch between single and append (never read after compress).
            assert_same_bytes(f"{tag} positions", pos_o.get(), pos_b.get())
            assert_same_bytes(f"{tag} valid", val_o.get(), val_b.get())
            assert_same_bytes(f"{tag} angles", ang_o.get(), ang_b.get())
            assert_same_bytes(f"{tag} compact", cmp_o.get(), cmp_b.get())
            assert_same_bytes(f"{tag} turned", trn_o.get(), trn_b.get())
            assert_same_bytes(f"{tag} cache", cache_o.get(), cache_b.get())

        print("PASS  2B latent_compress_single: bit-for-bit == base reset+single+append (rows=1..8)", flush=True)

        if do_times:
            # 3 disjoint 5.24 MB matrices = 15.7 MB >> 6 MB L2.
            n_layers = 6
            mats = [mat_r, mk(mat_np.copy()), mk(mat_np.copy())]
            cache_w = mk(cache0.copy())
            for nrows in (6, 8):
                tiles = (nrows + 5) // 6
                st_o_r, st_b_r = mk(np.zeros((tiles, 26144), np.uint8)), mk(np.zeros((tiles, 26144), np.uint8))
                hid_t = mk(hid_np[:nrows].copy())
                meta_t = mk(np.array([1, 1000, 0, 0, 0, 0, 0, nrows], np.int32))
                pos_t = mk(np.zeros(nrows, np.uint64))
                val_t = mk(np.zeros(nrows, np.uint8))
                ang_t = mk(np.zeros((nrows + 1, 64), np.float32))
                cmp_t = mk(np.zeros((nrows, 512), np.float16))
                trn_t = mk(np.zeros((nrows, 128), np.float16))
                old_c: list[Callable[[], None]] = []
                new_c: list[Callable[[], None]] = []
                for i in range(n_layers):
                    m_i = mats[i % 3]
                    old_c.append(base.door("latent_reset", status=st_b, rows=nrows, meta=meta_t, state=st_b_r,
                                           positions=pos_t, valid=val_t, angles=ang_t, partial=None, tails=None))
                    old_c.append(base.door("latent_single", rows=nrows, hidden=hid_t, matrix=m_i, state=st_b_r))
                    old_c.append(base.door("latent_append", status=st_b, rows=nrows, ratio=1, groups=groups, state=st_b_r,
                                           positions=pos_t, valid=val_t, angles=ang_t, norm=norm_r, key_norm=knorm_r, wk=wk_r,
                                           partial=None, tails=None, cache=cache_w, compact=cmp_t, turned=trn_t))
                    new_c.append(ours.door("latent_compress_single", status=st_o, rows=nrows, groups=groups, meta=meta_t,
                                           hidden=hid_t, matrix=m_i, norm=norm_r, key_norm=knorm_r, wk=wk_r,
                                           cache=cache_w, state=st_o_r, positions=pos_t, valid=val_t,
                                           angles=ang_t, compact=cmp_t, turned=trn_t))
                time_pair(card, f"2B reset+single+append -> compress_single {nrows}r (6 cold layers)", old_c, new_c, n_layers, reps=25, laps=12)
    finally:
        for r in rooms:
            r.free()


def check_clock_both(card: Card, ours: Kind, base: Kind, do_times: bool) -> None:
    rooms: list[Room] = []
    mk = lambda arr: (rooms.append(Room(card, arr)), rooms[-1])[1]  # noqa: E731
    try:
        for rows, first in ((6, 1234), (3, 0), (1, 50000)):
            meta_r = mk(np.array([1, first, 0, 0, 0, 0, 0, rows], np.int32))
            p0_o, p0_b = mk(np.zeros(6, np.uint64)), mk(np.zeros(6, np.uint64))
            v0_o, v0_b = mk(np.zeros(6, np.uint8)), mk(np.zeros(6, np.uint8))
            a0_o, a0_b = mk(np.zeros((6, 64), np.float32)), mk(np.zeros((6, 64), np.float32))
            p1_o, p1_b = mk(np.zeros(6, np.uint64)), mk(np.zeros(6, np.uint64))
            v1_o, v1_b = mk(np.zeros(6, np.uint8)), mk(np.zeros(6, np.uint8))
            a1_o, a1_b = mk(np.zeros((6, 64), np.float32)), mk(np.zeros((6, 64), np.float32))

            base.door("latent_clock", rows=rows, first=0, indexed=False, meta=meta_r,
                      positions=p0_b, valid=v0_b, angles=a0_b, scores=None, taken=None, made=None)()
            base.door("latent_clock", rows=rows, first=0, indexed=True, meta=meta_r,
                      positions=p1_b, valid=v1_b, angles=a1_b, scores=None, taken=None, made=None)()
            ours.door("latent_clock_both", rows=rows, first=0, meta=meta_r,
                      positions0=p0_o, valid0=v0_o, angles0=a0_o,
                      positions1=p1_o, valid1=v1_o, angles1=a1_o)()
            card.wait()
            for name, go, gb in (("p0", p0_o, p0_b), ("v0", v0_o, v0_b), ("a0", a0_o, a0_b),
                                 ("p1", p1_o, p1_b), ("v1", v1_o, v1_b), ("a1", a1_o, a1_b)):
                assert_same_bytes(f"clock_both rows={rows} {name}", go.get(), gb.get())
        print("PASS  2D latent_clock_both: bit-for-bit == base 2x latent_clock", flush=True)

        if do_times:
            n_layers = 24
            meta_r = mk(np.array([1, 1234, 0, 0, 0, 0, 0, 6], np.int32))
            p0, v0, a0 = mk(np.zeros(6, np.uint64)), mk(np.zeros(6, np.uint8)), mk(np.zeros((6, 64), np.float32))
            p1, v1, a1 = mk(np.zeros(6, np.uint64)), mk(np.zeros(6, np.uint8)), mk(np.zeros((6, 64), np.float32))
            old_c, new_c = [], []
            for _ in range(n_layers):
                old_c.append(base.door("latent_clock", rows=6, first=0, indexed=False, meta=meta_r,
                                       positions=p0, valid=v0, angles=a0, scores=None, taken=None, made=None))
                old_c.append(base.door("latent_clock", rows=6, first=0, indexed=True, meta=meta_r,
                                       positions=p1, valid=v1, angles=a1, scores=None, taken=None, made=None))
                new_c.append(ours.door("latent_clock_both", rows=6, first=0, meta=meta_r,
                                       positions0=p0, valid0=v0, angles0=a0, positions1=p1, valid1=v1, angles1=a1))
            time_pair(card, "2D 2x latent_clock -> latent_clock_both (24L)", old_c, new_c, n_layers, reps=50, laps=12)
    finally:
        for r in rooms:
            r.free()


def check_position_sweep(card: Card, ours: Kind, base: Kind, rng: np.random.Generator) -> None:
    """Compare angles, turned, compact, and cache across 2,000 first positions over [0, 1048570] (odd & even, ratio 2 & 1)."""
    rooms: list[Room] = []
    mk = lambda arr: (rooms.append(Room(card, arr)), rooms[-1])[1]  # noqa: E731
    try:
        rows = 6
        # 2,000 positions spread across [0, 1048570], alternating even and odd, including 0, 105614..105616, and top end.
        grid = np.linspace(0, 1048568, 2000, dtype=np.int64)
        firsts = [int((p & ~1) | (i & 1)) for i, p in enumerate(grid)]
        firsts[0], firsts[1] = 0, 1
        firsts[200], firsts[201] = 105614, 105615
        firsts[-2], firsts[-1] = 1048568, 1048569

        hid_r = mk((rng.standard_normal((rows, 5120)) * 0.4).astype(np.float16))
        mat2_f32 = (rng.standard_normal((64 * 2 * 8 * 2 * 320 * 8,)) * 0.05).astype(np.float32)
        mat2_r = mk((mat2_f32.view(np.uint32) >> 16).astype(np.uint16).reshape(64, 2, 8, 2, 320, 8))
        mat1_r = mk((rng.standard_normal((512, 5120)) * 0.05).astype(np.float16))
        norm_r = mk(rng.uniform(0.5, 1.5, size=(512,)).astype(np.float32))
        knorm_r = mk(rng.uniform(0.5, 1.5, size=(128,)).astype(np.float32))
        wk_r = mk((rng.standard_normal((8, 4, 16, 32, 4)) * 0.05).astype(np.float32))
        tails_o = mk((rng.standard_normal((256, 2, 512)) * 0.3).astype(np.float32))
        tails_b = mk(tails_o.get().copy())

        groups_max = 1048576
        cache_o = mk(np.zeros((groups_max, 356), np.uint8))
        cache_b = mk(np.zeros((groups_max, 356), np.uint8))
        st_o, st_b = mk(np.zeros(1, np.uint32)), mk(np.zeros(1, np.uint32))
        state_o, state_b = mk(np.zeros(26144, np.uint8)), mk(np.zeros(26144, np.uint8))
        meta_r = mk(np.zeros(8, np.int32))
        pos_o, pos_b = mk(np.zeros(rows, np.uint64)), mk(np.zeros(rows, np.uint64))
        val_o, val_b = mk(np.zeros(rows, np.uint8)), mk(np.zeros(rows, np.uint8))
        ang_o, ang_b = mk(np.zeros((rows + 1, 64), np.float32)), mk(np.zeros((rows + 1, 64), np.float32))
        part_o, part_b = mk(np.zeros((2, 512), np.float32)), mk(np.zeros((2, 512), np.float32))
        cmp_o, cmp_b = mk(np.zeros((rows, 512), np.float16)), mk(np.zeros((rows, 512), np.float16))
        trn_o, trn_b = mk(np.zeros((rows, 128), np.float16)), mk(np.zeros((rows, 128), np.float16))

        for ratio in (2, 1):
            groups = 524288 if ratio == 2 else 1048576
            bad_ang = bad_trn = bad_cmp = bad_cache = 0
            first_diff = None
            for first in firsts:
                meta_r.put(np.array([1, first, 0, 0, 0, 0, 0, rows], np.int32))
                if ratio == 2:
                    base.door("latent_reset", status=st_b, rows=rows, meta=meta_r, state=state_b,
                              positions=pos_b, valid=val_b, angles=ang_b, partial=part_b, tails=tails_b)()
                    base.door("latent_pair", rows=rows, hidden=hid_r, matrix=mat2_r, state=state_b)()
                    base.door("latent_append", status=st_b, rows=rows, ratio=2, groups=groups, state=state_b,
                              positions=pos_b, valid=val_b, angles=ang_b, norm=norm_r, key_norm=knorm_r, wk=wk_r,
                              partial=part_b, tails=tails_b, cache=cache_b, compact=cmp_b, turned=trn_b)()
                    ours.door("latent_compress_pair", status=st_o, rows=rows, groups=groups, meta=meta_r,
                              hidden=hid_r, matrix=mat2_r, norm=norm_r, key_norm=knorm_r, wk=wk_r,
                              tails=tails_o, cache=cache_o, state=state_o, positions=pos_o, valid=val_o,
                              angles=ang_o, partial=part_o, compact=cmp_o, turned=trn_o)()
                else:
                    base.door("latent_reset", status=st_b, rows=rows, meta=meta_r, state=state_b,
                              positions=pos_b, valid=val_b, angles=ang_b, partial=None, tails=None)()
                    base.door("latent_single", rows=rows, hidden=hid_r, matrix=mat1_r, state=state_b)()
                    base.door("latent_append", status=st_b, rows=rows, ratio=1, groups=groups, state=state_b,
                              positions=pos_b, valid=val_b, angles=ang_b, norm=norm_r, key_norm=knorm_r, wk=wk_r,
                              partial=None, tails=None, cache=cache_b, compact=cmp_b, turned=trn_b)()
                    ours.door("latent_compress_single", status=st_o, rows=rows, groups=groups, meta=meta_r,
                              hidden=hid_r, matrix=mat1_r, norm=norm_r, key_norm=knorm_r, wk=wk_r,
                              cache=cache_o, state=state_o, positions=pos_o, valid=val_o,
                              angles=ang_o, compact=cmp_o, turned=trn_o)()
                card.wait()
                ao, ab = ang_o.get().view(np.uint8), ang_b.get().view(np.uint8)
                to, tb = trn_o.get().view(np.uint8), trn_b.get().view(np.uint8)
                co, cb = cmp_o.get().view(np.uint8), cmp_b.get().view(np.uint8)
                g0, g1 = first // ratio, (first + rows - 1) // ratio + 1
                nbytes = (g1 - g0) * 356
                ko = cache_o._down(cache_o.at + g0 * 356, np.empty(nbytes, np.uint8))
                kb = cache_b._down(cache_b.at + g0 * 356, np.empty(nbytes, np.uint8))
                da = not np.array_equal(ao, ab)
                dt = not np.array_equal(to, tb)
                dc = not np.array_equal(co, cb)
                dk = not np.array_equal(ko, kb)
                bad_ang += int(da)
                bad_trn += int(dt)
                bad_cmp += int(dc)
                bad_cache += int(dk)
                if (da or dt or dc or dk) and first_diff is None:
                    first_diff = f"ratio={ratio} first={first} diff(ang={da},trn={dt},cmp={dc},cache={dk})"
            assert int(st_o.get()[0]) == 0 and int(st_b.get()[0]) == 0
            if bad_ang or bad_trn or bad_cmp or bad_cache:
                raise AssertionError(
                    f"sweep ratio={ratio} over 2000 positions FAILED: "
                    f"angles={bad_ang}, turned={bad_trn}, compact={bad_cmp}, cache={bad_cache} (first: {first_diff})"
                )
            print(f"PASS  2S sweep ratio={ratio}: 2000/2000 positions bit-for-bit == base (angles, turned, compact, cache)", flush=True)
    finally:
        for r in rooms:
            r.free()


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: latent_r4_bench.py LIB_DIR [--times]")
    lib_dir = Path(sys.argv[1]).resolve()
    do_times = "--times" in sys.argv[2:]
    base_dir = (lib_dir.parents[1] / "base" / lib_dir.name).resolve()
    assert base_dir.is_dir() and base_dir != lib_dir

    card = Card(0)
    print(f"GPU: {card.name} | lib={lib_dir} | base={base_dir}", flush=True)
    ours = Kind(card, lib_dir, "attention")
    base = open_base(card, base_dir, "attention", ours.forms)
    assert ours.lib._handle != base.lib._handle
    rng = np.random.default_rng(2030)

    check_position_sweep(card, ours, base, rng)
    turns_so = lib_dir / "libturns.so"
    if turns_so.is_file():
        rc = C.CDLL(str(turns_so)).run_turns()
        assert rc == 0, f"turns.cu exhaustive 33.5M-pair check failed (rc={rc})"
        print("PASS  2T turns.cu: 0 other bits across all 1,048,576 x 32 pairs + p=-1", flush=True)
    check_compress_pair(card, ours, base, rng, do_times)
    check_compress_single(card, ours, base, rng, do_times)
    check_clock_both(card, ours, base, do_times)
    print("ALL HELD", flush=True)


if __name__ == "__main__":
    main()
