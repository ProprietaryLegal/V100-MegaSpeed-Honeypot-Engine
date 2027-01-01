# SPDX-License-Identifier: Apache-2.0
"""round_eight_compress.py LIB_DIR [--times]

Checks and V100 alternating-lap CUDA-graph timer for multi-chat KV compressors:
  - `eight_compress_pair`   vs K x `latent_compress_pair`   (ratio 2, 1..4 chats, 1..8 rows)
  - `eight_compress_single` vs K x `latent_compress_single` (ratio 1, 1..4 chats, 1..8 rows)
"""
from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "kernels" / "test"))
from card import Card, Kind, Room  # noqa: E402
from compare import assert_same_bytes, time_pair  # noqa: E402


def run_pair_case(
    card: Card,
    lib: Kind,
    mat_r: Room,
    norm_r: Room,
    knorm_r: Room,
    wk_r: Room,
    hid_list: list[np.ndarray],
    firsts: list[int],
    tails_init: list[np.ndarray],
    cache_init: list[np.ndarray],
    groups: int,
    label: str,
) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray, np.ndarray]:
    k = len(hid_list)
    counts = [h.shape[0] for h in hid_list]
    rows = sum(counts)
    tiles = (rows + 5) // 6
    rooms: list[Room] = []
    mk = lambda arr: (rooms.append(Room(card, arr)), rooms[-1])[1]  # noqa: E731
    try:
        # Reference: K sequential calls to latent_compress_pair.
        ref_tails: list[np.ndarray] = []
        ref_caches: list[np.ndarray] = []
        ref_cmps: list[np.ndarray] = []
        ref_trns: list[np.ndarray] = []
        st_b = mk(np.zeros(1, np.uint32))
        for c in range(k):
            rc = counts[c]
            t_c = (rc + 5) // 6
            hid_c = mk(hid_list[c].copy())
            meta_c = mk(np.array([1, firsts[c], 0, 0, 0, 0, 0, rc], np.int32))
            tails_c = mk(tails_init[c].copy())
            cache_c = mk(cache_init[c].copy())
            state_c = mk(np.zeros((t_c, 26144), np.uint8))
            pos_c = mk(np.zeros(rc, np.uint64))
            val_c = mk(np.zeros(rc, np.uint8))
            ang_c = mk(np.zeros((rc + 1, 64), np.float32))
            part_c = mk(np.zeros((2, 512), np.float32))
            cmp_c = mk(np.zeros((rc, 512), np.float16))
            trn_c = mk(np.zeros((rc, 128), np.float16))
            lib.door(
                "latent_compress_pair",
                status=st_b, rows=rc, groups=groups, meta=meta_c, hidden=hid_c,
                matrix=mat_r, norm=norm_r, key_norm=knorm_r, wk=wk_r,
                tails=tails_c, cache=cache_c, state=state_c, positions=pos_c,
                valid=val_c, angles=ang_c, partial=part_c, compact=cmp_c, turned=trn_c,
            )()
            card.wait()
            assert int(st_b.get()[0]) == 0, f"{label}: ref chat {c} status={st_b.get()[0]}"
            ref_tails.append(tails_c.get())
            ref_caches.append(cache_c.get())
            ref_cmps.append(cmp_c.get())
            ref_trns.append(trn_c.get())

        # New: ONE call to eight_compress_pair.
        st_o = mk(np.zeros(1, np.uint32))
        hid_all = mk(np.concatenate(hid_list, axis=0).copy())
        metas = [mk(np.array([1, firsts[c], 0, 0, 0, 0, 0, counts[c]], np.int32)) for c in range(k)]
        tails_o = [mk(tails_init[c].copy()) for c in range(k)]
        caches_o = [mk(cache_init[c].copy()) for c in range(k)]
        state_o = mk(np.zeros((tiles, 26144), np.uint8))
        pos_o = mk(np.zeros(rows, np.uint64))
        val_o = mk(np.zeros(rows, np.uint8))
        ang_o = mk(np.zeros((4, 9, 64), np.float32))
        part_o = mk(np.zeros((4, 2, 512), np.float32))
        cmp_o = mk(np.zeros((rows, 512), np.float16))
        trn_o = mk(np.zeros((rows, 128), np.float16))
        counts4 = tuple(counts + [0] * (4 - k))
        kwargs: dict[str, object] = dict(
            status=st_o, rows=rows, counts=counts4, groups=groups,
            meta0=metas[0], meta1=None, meta2=None, meta3=None,
            hidden=hid_all, matrix=mat_r, norm=norm_r, key_norm=knorm_r, wk=wk_r,
            tails0=tails_o[0], tails1=None, tails2=None, tails3=None,
            cache0=caches_o[0], cache1=None, cache2=None, cache3=None,
            state=state_o, positions=pos_o, valid=val_o,
            angles=ang_o, partial=part_o, compact=cmp_o, turned=trn_o,
        )
        for c in range(1, k):
            kwargs[f"meta{c}"] = metas[c]
            kwargs[f"tails{c}"] = tails_o[c]
            kwargs[f"cache{c}"] = caches_o[c]
        lib.door("eight_compress_pair", **kwargs)()
        card.wait()
        assert int(st_o.get()[0]) == 0, f"{label}: eight status={st_o.get()[0]}"

        got_tails = [t.get() for t in tails_o]
        got_caches = [ca.get() for ca in caches_o]
        got_cmp = cmp_o.get()
        got_trn = trn_o.get()
        assert_same_bytes(f"{label} compact", got_cmp, np.concatenate(ref_cmps, axis=0))
        assert_same_bytes(f"{label} turned", got_trn, np.concatenate(ref_trns, axis=0))
        for c in range(k):
            assert_same_bytes(f"{label} chat{c} tails", got_tails[c], ref_tails[c])
            assert_same_bytes(f"{label} chat{c} cache", got_caches[c], ref_caches[c])
        return got_tails, got_caches, got_cmp, got_trn
    finally:
        for r in rooms:
            r.free()


def run_single_case(
    card: Card,
    lib: Kind,
    mat_r: Room,
    norm_r: Room,
    knorm_r: Room,
    wk_r: Room,
    hid_list: list[np.ndarray],
    firsts: list[int],
    cache_init: list[np.ndarray],
    groups: int,
    label: str,
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    k = len(hid_list)
    counts = [h.shape[0] for h in hid_list]
    rows = sum(counts)
    tiles = (rows + 5) // 6
    rooms: list[Room] = []
    mk = lambda arr: (rooms.append(Room(card, arr)), rooms[-1])[1]  # noqa: E731
    try:
        ref_caches: list[np.ndarray] = []
        ref_cmps: list[np.ndarray] = []
        ref_trns: list[np.ndarray] = []
        st_b = mk(np.zeros(1, np.uint32))
        for c in range(k):
            rc = counts[c]
            t_c = (rc + 5) // 6
            hid_c = mk(hid_list[c].copy())
            meta_c = mk(np.array([1, firsts[c], 0, 0, 0, 0, 0, rc], np.int32))
            cache_c = mk(cache_init[c].copy())
            state_c = mk(np.zeros((t_c, 26144), np.uint8))
            pos_c = mk(np.zeros(rc, np.uint64))
            val_c = mk(np.zeros(rc, np.uint8))
            ang_c = mk(np.zeros((rc + 1, 64), np.float32))
            cmp_c = mk(np.zeros((rc, 512), np.float16))
            trn_c = mk(np.zeros((rc, 128), np.float16))
            lib.door(
                "latent_compress_single",
                status=st_b, rows=rc, groups=groups, meta=meta_c, hidden=hid_c,
                matrix=mat_r, norm=norm_r, key_norm=knorm_r, wk=wk_r,
                cache=cache_c, state=state_c, positions=pos_c, valid=val_c,
                angles=ang_c, compact=cmp_c, turned=trn_c,
            )()
            card.wait()
            assert int(st_b.get()[0]) == 0, f"{label}: ref chat {c} status={st_b.get()[0]}"
            ref_caches.append(cache_c.get())
            ref_cmps.append(cmp_c.get())
            ref_trns.append(trn_c.get())

        st_o = mk(np.zeros(1, np.uint32))
        hid_all = mk(np.concatenate(hid_list, axis=0).copy())
        metas = [mk(np.array([1, firsts[c], 0, 0, 0, 0, 0, counts[c]], np.int32)) for c in range(k)]
        caches_o = [mk(cache_init[c].copy()) for c in range(k)]
        state_o = mk(np.zeros((tiles, 26144), np.uint8))
        pos_o = mk(np.zeros(rows, np.uint64))
        val_o = mk(np.zeros(rows, np.uint8))
        ang_o = mk(np.zeros((4, 9, 64), np.float32))
        cmp_o = mk(np.zeros((rows, 512), np.float16))
        trn_o = mk(np.zeros((rows, 128), np.float16))
        counts4 = tuple(counts + [0] * (4 - k))
        kwargs: dict[str, object] = dict(
            status=st_o, rows=rows, counts=counts4, groups=groups,
            meta0=metas[0], meta1=None, meta2=None, meta3=None,
            hidden=hid_all, matrix=mat_r, norm=norm_r, key_norm=knorm_r, wk=wk_r,
            cache0=caches_o[0], cache1=None, cache2=None, cache3=None,
            state=state_o, positions=pos_o, valid=val_o,
            angles=ang_o, compact=cmp_o, turned=trn_o,
        )
        for c in range(1, k):
            kwargs[f"meta{c}"] = metas[c]
            kwargs[f"cache{c}"] = caches_o[c]
        lib.door("eight_compress_single", **kwargs)()
        card.wait()
        assert int(st_o.get()[0]) == 0, f"{label}: eight status={st_o.get()[0]}"

        got_caches = [ca.get() for ca in caches_o]
        got_cmp = cmp_o.get()
        got_trn = trn_o.get()
        assert_same_bytes(f"{label} compact", got_cmp, np.concatenate(ref_cmps, axis=0))
        assert_same_bytes(f"{label} turned", got_trn, np.concatenate(ref_trns, axis=0))
        for c in range(k):
            assert_same_bytes(f"{label} chat{c} cache", got_caches[c], ref_caches[c])
        return got_caches, got_cmp, got_trn
    finally:
        for r in rooms:
            r.free()


def check_pair(card: Card, lib: Kind, rng: np.random.Generator, do_times: bool) -> None:
    rooms: list[Room] = []
    mk = lambda arr: (rooms.append(Room(card, arr)), rooms[-1])[1]  # noqa: E731
    try:
        groups = 4096
        mat_f32 = (rng.standard_normal((64 * 2 * 8 * 2 * 320 * 8,)) * 0.05).astype(np.float32)
        mat_np = (mat_f32.view(np.uint32) >> 16).astype(np.uint16).reshape(64, 2, 8, 2, 320, 8)
        norm_np = rng.uniform(0.5, 1.5, size=(512,)).astype(np.float32)
        knorm_np = rng.uniform(0.5, 1.5, size=(128,)).astype(np.float32)
        wk_np = (rng.standard_normal((8, 4, 16, 32, 4)) * 0.05).astype(np.float32)
        mat_r, norm_r, knorm_r, wk_r = mk(mat_np), mk(norm_np), mk(knorm_np), mk(wk_np)

        # 1. Mixed shapes, pos 0/1/odd/even, tail-only 1-row chat, 1..4 chats, <=6 and 7..8 rows.
        shapes = [
            ("1c_1r_pos0_tailonly", [1], [0]),
            ("1c_1r_pos1_pair", [1], [1]),
            ("2c_3_3_even_odd", [3, 3], [0, 1]),
            ("2c_4_4_odd_even", [4, 4], [1001, 2000]),
            ("2c_6_2_mixed", [6, 2], [511, 0]),
            ("2c_1_7_mixed", [1, 7], [510, 1025]),
            ("3c_3_3_2_mixed", [3, 3, 2], [0, 1, 8190]),
            ("4c_2_2_2_2_mixed", [2, 2, 2, 2], [0, 1, 510, 8189]),
            ("4c_1_1_1_1_tails", [1, 1, 1, 1], [0, 1, 2, 3]),
            ("4c_1_5_1_1_edge", [1, 5, 1, 1], [512, 1023, 2048, 8191]),
        ]
        for name, counts, firsts in shapes:
            hids = [(rng.standard_normal((rc, 5120)) * 0.4).astype(np.float16) for rc in counts]
            tails = [(rng.standard_normal((256, 2, 512)) * 0.3).astype(np.float32) for _ in counts]
            caches = [rng.integers(0, 256, size=(groups, 356), dtype=np.uint8) for _ in counts]
            got_t, got_c, _, _ = run_pair_case(card, lib, mat_r, norm_r, knorm_r, wk_r, hids, firsts, tails, caches, groups, f"pair/{name}")
            # Verify tail-only chats (rc==1, even first) leave cache completely untouched.
            for c, (rc, f0) in enumerate(zip(counts, firsts)):
                if rc == 1 and f0 % 2 == 0:
                    assert_same_bytes(f"pair/{name} tailonly cache untouched", got_c[c], caches[c])

        # 2. End-of-room check at pos = 1048576 - rc (groups = 524288, ratio = 2).
        big_groups = 524288
        big_caches = [
            rng.integers(0, 256, size=(big_groups, 356), dtype=np.uint8),
            rng.integers(0, 256, size=(big_groups, 356), dtype=np.uint8),
        ]
        big_hids = [(rng.standard_normal((rc, 5120)) * 0.4).astype(np.float16) for rc in (1, 3)]
        big_tails = [(rng.standard_normal((256, 2, 512)) * 0.3).astype(np.float32) for _ in range(2)]
        run_pair_case(card, lib, mat_r, norm_r, knorm_r, wk_r, big_hids, [1048575, 1048573], big_tails, big_caches, big_groups, "pair/end_of_room")
        del big_caches

        # 3. Order invariance & cross-chat isolation (3 chats in all permutations + corrupted chat 1).
        h3 = [(rng.standard_normal((rc, 5120)) * 0.4).astype(np.float16) for rc in (3, 2, 3)]
        f3 = [1, 0, 2001]
        t3 = [(rng.standard_normal((256, 2, 512)) * 0.3).astype(np.float32) for _ in range(3)]
        c3 = [rng.integers(0, 256, size=(groups, 356), dtype=np.uint8) for _ in range(3)]
        base_t, base_c, _, _ = run_pair_case(card, lib, mat_r, norm_r, knorm_r, wk_r, h3, f3, t3, c3, groups, "pair/perm012")
        for perm in ((2, 0, 1), (1, 2, 0)):
            pt, pc, _, _ = run_pair_case(
                card, lib, mat_r, norm_r, knorm_r, wk_r,
                [h3[i] for i in perm], [f3[i] for i in perm], [t3[i] for i in perm], [c3[i] for i in perm],
                groups, f"pair/perm{perm}",
            )
            for idx, orig in enumerate(perm):
                assert_same_bytes(f"pair/perm{perm} tails[{orig}]", pt[idx], base_t[orig])
                assert_same_bytes(f"pair/perm{perm} cache[{orig}]", pc[idx], base_c[orig])
        # Corrupt chat 1 input -> chats 0 and 2 must remain 0 bytes changed.
        h3_bad = [h3[0], (rng.standard_normal((2, 5120)) * 5.0).astype(np.float16), h3[2]]
        bt, bc, _, _ = run_pair_case(card, lib, mat_r, norm_r, knorm_r, wk_r, h3_bad, f3, t3, c3, groups, "pair/isolate")
        assert_same_bytes("pair/isolate chat0 cache", bc[0], base_c[0])
        assert_same_bytes("pair/isolate chat2 cache", bc[2], base_c[2])
        assert_same_bytes("pair/isolate chat0 tails", bt[0], base_t[0])
        assert_same_bytes("pair/isolate chat2 tails", bt[2], base_t[2])

        # 4. Planted faults: host refusal + device status 14 and 15 without tainting healthy chat 0.
        st = mk(np.zeros(1, np.uint32))
        hid8 = mk(np.concatenate(h3, axis=0))
        m0 = mk(np.array([1, f3[0], 0, 0, 0, 0, 0, 3], np.int32))
        m1_14 = mk(np.array([1, 1048575, 0, 0, 0, 0, 0, 2], np.int32))
        m1_neg = mk(np.array([1, -1, 0, 0, 0, 0, 0, 2], np.int32))
        m1_15 = mk(np.array([1, groups * 2, 0, 0, 0, 0, 0, 2], np.int32))
        t0_r, t1_r = mk(t3[0].copy()), mk(t3[1].copy())
        ca0_r, ca1_r = mk(c3[0].copy()), mk(c3[1].copy())
        state_r = mk(np.zeros((2, 26144), np.uint8))
        pos_r = mk(np.zeros(8, np.uint64))
        val_r = mk(np.zeros(8, np.uint8))
        ang_r = mk(np.zeros((4, 9, 64), np.float32))
        part_r = mk(np.zeros((4, 2, 512), np.float32))
        cmp_r = mk(np.zeros((8, 512), np.float16))
        trn_r = mk(np.zeros((8, 128), np.float16))

        # 4a. Host refusals: sum != rows, hole in counts, missing meta1/tails1/cache1.
        for bad_kwargs, why in [
            (dict(rows=5, counts=(3, 3, 0, 0), meta1=m1_14, meta2=None, meta3=None, tails1=t1_r, tails2=None, tails3=None, cache1=ca1_r, cache2=None, cache3=None), "sum!=rows"),
            (dict(rows=5, counts=(3, 0, 2, 0), meta1=None, meta2=m1_14, meta3=None, tails1=None, tails2=t1_r, tails3=None, cache1=None, cache2=ca1_r, cache3=None), "hole"),
            (dict(rows=5, counts=(3, 2, 0, 0), meta1=None, meta2=None, meta3=None, tails1=t1_r, tails2=None, tails3=None, cache1=ca1_r, cache2=None, cache3=None), "missing meta1"),
            (dict(rows=5, counts=(3, 2, 0, 0), meta1=m1_14, meta2=None, meta3=None, tails1=None, tails2=None, tails3=None, cache1=ca1_r, cache2=None, cache3=None), "missing tails1"),
            (dict(rows=5, counts=(3, 2, 0, 0), meta1=m1_14, meta2=None, meta3=None, tails1=t1_r, tails2=None, tails3=None, cache1=None, cache2=None, cache3=None), "missing cache1"),
        ]:
            ok = False
            try:
                lib.door(
                    "eight_compress_pair", status=st, groups=groups, meta0=m0,
                    hidden=mk(np.concatenate(h3[:2], axis=0)), matrix=mat_r, norm=norm_r, key_norm=knorm_r, wk=wk_r,
                    tails0=t0_r, cache0=ca0_r, state=mk(np.zeros((1, 26144), np.uint8)),
                    positions=mk(np.zeros(5, np.uint64)), valid=mk(np.zeros(5, np.uint8)),
                    angles=ang_r, partial=part_r, compact=mk(np.zeros((5, 512), np.float16)),
                    turned=mk(np.zeros((5, 128), np.float16)), **bad_kwargs,
                )()
            except Exception:
                ok = True
            assert ok, f"pair fault {why} was not refused"

        # 4b. Device faults 14 (pos>1048576-rc, pos=-1) and 15 (pos/2 >= groups): chat 1 untouched, chat 0 exact!
        hid5 = mk(np.concatenate(h3[:2], axis=0))
        st5 = mk(np.zeros((1, 26144), np.uint8))
        p5 = mk(np.zeros(5, np.uint64))
        v5 = mk(np.zeros(5, np.uint8))
        c5 = mk(np.zeros((5, 512), np.float16))
        tr5 = mk(np.zeros((5, 128), np.float16))
        for bad_m1, want_code, why in ((m1_14, 14, "oob_1m"), (m1_neg, 14, "neg_pos"), (m1_15, 15, "oob_groups")):
            st.put(np.zeros(1, np.uint32))
            t0_r.put(t3[0].copy())
            t1_r.put(t3[1].copy())
            ca0_r.put(c3[0].copy())
            ca1_r.put(c3[1].copy())
            lib.door(
                "eight_compress_pair", status=st, rows=5, counts=(3, 2, 0, 0), groups=groups,
                meta0=m0, meta1=bad_m1, meta2=None, meta3=None, hidden=hid5, matrix=mat_r, norm=norm_r, key_norm=knorm_r, wk=wk_r,
                tails0=t0_r, tails1=t1_r, tails2=None, tails3=None, cache0=ca0_r, cache1=ca1_r, cache2=None, cache3=None,
                state=st5, positions=p5, valid=v5, angles=ang_r, partial=part_r, compact=c5, turned=tr5,
            )()
            card.wait()
            assert int(st.get()[0]) == want_code, f"pair fault {why}: expected {want_code}, got {st.get()[0]}"
            assert_same_bytes(f"pair fault {why} chat1 tails untouched", t1_r.get(), t3[1])
            assert_same_bytes(f"pair fault {why} chat1 cache untouched", ca1_r.get(), c3[1])
            assert_same_bytes(f"pair fault {why} chat0 tails exact", t0_r.get(), base_t[0])
            assert_same_bytes(f"pair fault {why} chat0 cache exact", ca0_r.get(), base_c[0])

        print("PASS  eight_compress_pair: bit-for-bit == K x latent_compress_pair (1..4 chats, 1..8 rows, end-of-room, perms, isolation, 8 faults)", flush=True)

        if do_times:
            # 6 cold 10.5 MB matrices = 63 MB >> 6 MB L2.
            n_layers = 6
            mats = [mat_r] + [mk(mat_np.copy()) for _ in range(n_layers - 1)]
            tails_pool = [mk((rng.standard_normal((256, 2, 512)) * 0.3).astype(np.float32)) for _ in range(4)]
            caches_pool = [mk(rng.integers(0, 256, size=(groups, 356), dtype=np.uint8)) for _ in range(4)]
            for counts in ([3, 3], [4, 4], [3, 3, 2], [2, 2, 2, 2]):
                k = len(counts)
                rows = sum(counts)
                tiles = (rows + 5) // 6
                hids = [mk((rng.standard_normal((rc, 5120)) * 0.4).astype(np.float16)) for rc in counts]
                hid_cat = mk(np.concatenate([h.get() for h in hids], axis=0))
                metas = [mk(np.array([1, 1001 + 37 * c, 0, 0, 0, 0, 0, counts[c]], np.int32)) for c in range(k)]
                st_old = mk(np.zeros(1, np.uint32))
                st_new = mk(np.zeros(1, np.uint32))
                state_old = [mk(np.zeros(((rc + 5) // 6, 26144), np.uint8)) for rc in counts]
                pos_old = [mk(np.zeros(rc, np.uint64)) for rc in counts]
                val_old = [mk(np.zeros(rc, np.uint8)) for rc in counts]
                ang_old = [mk(np.zeros((rc + 1, 64), np.float32)) for rc in counts]
                part_old = [mk(np.zeros((2, 512), np.float32)) for _ in counts]
                cmp_old = [mk(np.zeros((rc, 512), np.float16)) for rc in counts]
                trn_old = [mk(np.zeros((rc, 128), np.float16)) for rc in counts]

                state_new = mk(np.zeros((tiles, 26144), np.uint8))
                pos_new = mk(np.zeros(rows, np.uint64))
                val_new = mk(np.zeros(rows, np.uint8))
                cmp_new = mk(np.zeros((rows, 512), np.float16))
                trn_new = mk(np.zeros((rows, 128), np.float16))

                old_c: list[Callable[[], None]] = []
                new_c: list[Callable[[], None]] = []
                counts4 = tuple(counts + [0] * (4 - k))
                for i in range(n_layers):
                    m_i = mats[i]
                    for c in range(k):
                        old_c.append(lib.door(
                            "latent_compress_pair", status=st_old, rows=counts[c], groups=groups,
                            meta=metas[c], hidden=hids[c], matrix=m_i, norm=norm_r, key_norm=knorm_r, wk=wk_r,
                            tails=tails_pool[c], cache=caches_pool[c], state=state_old[c],
                            positions=pos_old[c], valid=val_old[c], angles=ang_old[c],
                            partial=part_old[c], compact=cmp_old[c], turned=trn_old[c],
                        ))
                    kw: dict[str, object] = dict(
                        status=st_new, rows=rows, counts=counts4, groups=groups,
                        meta0=metas[0], meta1=None, meta2=None, meta3=None,
                        hidden=hid_cat, matrix=m_i, norm=norm_r, key_norm=knorm_r, wk=wk_r,
                        tails0=tails_pool[0], tails1=None, tails2=None, tails3=None,
                        cache0=caches_pool[0], cache1=None, cache2=None, cache3=None, state=state_new,
                        positions=pos_new, valid=val_new, angles=ang_r, partial=part_r,
                        compact=cmp_new, turned=trn_new,
                    )
                    for c in range(1, k):
                        kw[f"meta{c}"] = metas[c]
                        kw[f"tails{c}"] = tails_pool[c]
                        kw[f"cache{c}"] = caches_pool[c]
                    new_c.append(lib.door("eight_compress_pair", **kw))
                time_pair(card, f"eight_compress_pair {k}c {counts} ({rows}r, 6 cold layers)", old_c, new_c, n_layers, reps=25, laps=12)
    finally:
        for r in rooms:
            r.free()


def check_single(card: Card, lib: Kind, rng: np.random.Generator, do_times: bool) -> None:
    rooms: list[Room] = []
    mk = lambda arr: (rooms.append(Room(card, arr)), rooms[-1])[1]  # noqa: E731
    try:
        groups = 4096
        mat_np = (rng.standard_normal((512, 5120)) * 0.05).astype(np.float16)
        norm_np = rng.uniform(0.5, 1.5, size=(512,)).astype(np.float32)
        knorm_np = rng.uniform(0.5, 1.5, size=(128,)).astype(np.float32)
        wk_np = (rng.standard_normal((8, 4, 16, 32, 4)) * 0.05).astype(np.float32)
        mat_r, norm_r, knorm_r, wk_r = mk(mat_np), mk(norm_np), mk(knorm_np), mk(wk_np)

        shapes = [
            ("1c_1r_pos0", [1], [0]),
            ("2c_3_3", [3, 3], [0, 1]),
            ("2c_4_4", [4, 4], [1001, 2000]),
            ("2c_6_2", [6, 2], [511, 0]),
            ("3c_3_3_2", [3, 3, 2], [0, 1, 4094]),
            ("4c_2_2_2_2", [2, 2, 2, 2], [0, 1, 510, 4094]),
            ("4c_1_5_1_1", [1, 5, 1, 1], [0, 2000, 4094, 4095]),
        ]
        for name, counts, firsts in shapes:
            hids = [(rng.standard_normal((rc, 5120)) * 0.4).astype(np.float16) for rc in counts]
            caches = [rng.integers(0, 256, size=(groups, 356), dtype=np.uint8) for _ in counts]
            run_single_case(card, lib, mat_r, norm_r, knorm_r, wk_r, hids, firsts, caches, groups, f"single/{name}")

        # End-of-room check at pos = 1048576 - rc (groups = 1048576, ratio = 1).
        big_groups = 1048576
        big_caches = [
            rng.integers(0, 256, size=(big_groups, 356), dtype=np.uint8),
            rng.integers(0, 256, size=(big_groups, 356), dtype=np.uint8),
        ]
        big_hids = [(rng.standard_normal((rc, 5120)) * 0.4).astype(np.float16) for rc in (1, 3)]
        run_single_case(card, lib, mat_r, norm_r, knorm_r, wk_r, big_hids, [1048575, 1048573], big_caches, big_groups, "single/end_of_room")
        del big_caches

        # Order invariance + faults 14 and 15.
        h3 = [(rng.standard_normal((rc, 5120)) * 0.4).astype(np.float16) for rc in (3, 2, 3)]
        f3 = [0, 1001, 4093]
        c3 = [rng.integers(0, 256, size=(groups, 356), dtype=np.uint8) for _ in range(3)]
        base_c, _, _ = run_single_case(card, lib, mat_r, norm_r, knorm_r, wk_r, h3, f3, c3, groups, "single/perm012")
        for perm in ((2, 0, 1), (1, 2, 0)):
            pc, _, _ = run_single_case(
                card, lib, mat_r, norm_r, knorm_r, wk_r,
                [h3[i] for i in perm], [f3[i] for i in perm], [c3[i] for i in perm],
                groups, f"single/perm{perm}",
            )
            for idx, orig in enumerate(perm):
                assert_same_bytes(f"single/perm{perm} cache[{orig}]", pc[idx], base_c[orig])

        st = mk(np.zeros(1, np.uint32))
        m0 = mk(np.array([1, f3[0], 0, 0, 0, 0, 0, 3], np.int32))
        m1_14 = mk(np.array([1, 1048575, 0, 0, 0, 0, 0, 2], np.int32))
        m1_15 = mk(np.array([1, groups, 0, 0, 0, 0, 0, 2], np.int32))
        ca0_r, ca1_r = mk(c3[0].copy()), mk(c3[1].copy())
        hid5 = mk(np.concatenate(h3[:2], axis=0))
        st5 = mk(np.zeros((1, 26144), np.uint8))
        p5 = mk(np.zeros(5, np.uint64))
        v5 = mk(np.zeros(5, np.uint8))
        ang_r = mk(np.zeros((4, 9, 64), np.float32))
        c5 = mk(np.zeros((5, 512), np.float16))
        tr5 = mk(np.zeros((5, 128), np.float16))
        for bad_m1, want_code, why in ((m1_14, 14, "oob_1m"), (m1_15, 15, "oob_groups")):
            st.put(np.zeros(1, np.uint32))
            ca0_r.put(c3[0].copy())
            ca1_r.put(c3[1].copy())
            lib.door(
                "eight_compress_single", status=st, rows=5, counts=(3, 2, 0, 0), groups=groups,
                meta0=m0, meta1=bad_m1, meta2=None, meta3=None, hidden=hid5, matrix=mat_r, norm=norm_r, key_norm=knorm_r, wk=wk_r,
                cache0=ca0_r, cache1=ca1_r, cache2=None, cache3=None, state=st5, positions=p5, valid=v5, angles=ang_r, compact=c5, turned=tr5,
            )()
            card.wait()
            assert int(st.get()[0]) == want_code, f"single fault {why}: expected {want_code}, got {st.get()[0]}"
            assert_same_bytes(f"single fault {why} chat1 untouched", ca1_r.get(), c3[1])
            assert_same_bytes(f"single fault {why} chat0 exact", ca0_r.get(), base_c[0])

        print("PASS  eight_compress_single: bit-for-bit == K x latent_compress_single (1..4 chats, 1..8 rows, end-of-room, perms, faults 14/15)", flush=True)

        if do_times:
            # 6 cold 5.24 MB matrices = 31.5 MB >> 6 MB L2.
            n_layers = 6
            mats = [mat_r] + [mk(mat_np.copy()) for _ in range(n_layers - 1)]
            caches_pool = [mk(rng.integers(0, 256, size=(groups, 356), dtype=np.uint8)) for _ in range(4)]
            for counts in ([3, 3], [4, 4], [3, 3, 2], [2, 2, 2, 2]):
                k = len(counts)
                rows = sum(counts)
                tiles = (rows + 5) // 6
                hids = [mk((rng.standard_normal((rc, 5120)) * 0.4).astype(np.float16)) for rc in counts]
                hid_cat = mk(np.concatenate([h.get() for h in hids], axis=0))
                metas = [mk(np.array([1, 1001 + 37 * c, 0, 0, 0, 0, 0, counts[c]], np.int32)) for c in range(k)]
                st_old = mk(np.zeros(1, np.uint32))
                st_new = mk(np.zeros(1, np.uint32))
                state_old = [mk(np.zeros(((rc + 5) // 6, 26144), np.uint8)) for rc in counts]
                pos_old = [mk(np.zeros(rc, np.uint64)) for rc in counts]
                val_old = [mk(np.zeros(rc, np.uint8)) for rc in counts]
                ang_old = [mk(np.zeros((rc + 1, 64), np.float32)) for rc in counts]
                cmp_old = [mk(np.zeros((rc, 512), np.float16)) for rc in counts]
                trn_old = [mk(np.zeros((rc, 128), np.float16)) for rc in counts]

                state_new = mk(np.zeros((tiles, 26144), np.uint8))
                pos_new = mk(np.zeros(rows, np.uint64))
                val_new = mk(np.zeros(rows, np.uint8))
                cmp_new = mk(np.zeros((rows, 512), np.float16))
                trn_new = mk(np.zeros((rows, 128), np.float16))

                old_c: list[Callable[[], None]] = []
                new_c: list[Callable[[], None]] = []
                counts4 = tuple(counts + [0] * (4 - k))
                for i in range(n_layers):
                    m_i = mats[i]
                    for c in range(k):
                        old_c.append(lib.door(
                            "latent_compress_single", status=st_old, rows=counts[c], groups=groups,
                            meta=metas[c], hidden=hids[c], matrix=m_i, norm=norm_r, key_norm=knorm_r, wk=wk_r,
                            cache=caches_pool[c], state=state_old[c], positions=pos_old[c],
                            valid=val_old[c], angles=ang_old[c], compact=cmp_old[c], turned=trn_old[c],
                        ))
                    kw: dict[str, object] = dict(
                        status=st_new, rows=rows, counts=counts4, groups=groups,
                        meta0=metas[0], meta1=None, meta2=None, meta3=None,
                        hidden=hid_cat, matrix=m_i, norm=norm_r, key_norm=knorm_r, wk=wk_r,
                        cache0=caches_pool[0], cache1=None, cache2=None, cache3=None, state=state_new, positions=pos_new,
                        valid=val_new, angles=ang_r, compact=cmp_new, turned=trn_new,
                    )
                    for c in range(1, k):
                        kw[f"meta{c}"] = metas[c]
                        kw[f"cache{c}"] = caches_pool[c]
                    new_c.append(lib.door("eight_compress_single", **kw))
                time_pair(card, f"eight_compress_single {k}c {counts} ({rows}r, 6 cold layers)", old_c, new_c, n_layers, reps=25, laps=12)
    finally:
        for r in rooms:
            r.free()


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(f"usage: {sys.argv[0]} LIB_DIR [--times]")
    lib_dir = Path(sys.argv[1]).resolve()
    do_times = "--times" in sys.argv[2:]
    rng = np.random.default_rng(20270101)
    card = Card(0)
    print(f"GPU: {card.name} | lib={lib_dir}", flush=True)
    lib = Kind(card, lib_dir, "attention")
    check_pair(card, lib, rng, do_times)
    check_single(card, lib, rng, do_times)
    print("ALL HELD", flush=True)


if __name__ == "__main__":
    main()
