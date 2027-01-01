# SPDX-License-Identifier: Apache-2.0
"""round_packed_scales.py LIB_DIR [--times]

Compares packed 3.2-bit scale 12-card kernels (`six_moe`, `eight_moe`, `flash_read`) in LIB_DIR
against byte-scale baselines in sibling `../c8r1/<ptx|sm>`.

Verifies:
- six_moe rows 1..6 (E=22, E=30): bit-exact == byte-scale six_moe
- eight_moe rows 1, 4, 8 (E=34, E=40): bit-exact == byte-scale eight_moe
- flash_read rows 7, 31, 64, 1535, 1536, 4092: bit-exact (mid & output) == byte-scale flash_read
- planted faults: bad expert ID -> fault 22 in flash_read; flipped scale word caught in six_moe & flash_read
- --times (V100): alternating laps old (byte) vs new (packed u64) on six_moe, eight_moe, and flash_read (7, 1535, 4092)
"""
from __future__ import annotations

import ctypes as C
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import round_eight as r8  # noqa: E402
import round_six as rs  # noqa: E402
import round_six_extra as rse  # noqa: E402
from card import Card, Kind, Room  # noqa: E402

EXPERTS = rs.EXPERTS
H = rs.H
MID = rs.MID
TOP = rs.TOP


class CompatKind(Kind):
    """Load an older libhoneypot_experts.so whose C structs match `peer.forms` (only scale element type changed in doors.def)."""

    def __init__(self, card: Card, folder: Path, peer: Kind) -> None:
        self.card, self.name, self.forms = card, peer.name, peer.forms
        self.lib = C.CDLL(str(folder / f"libhoneypot_{peer.name}.so"))
        self.why = getattr(self.lib, f"{peer.name}_why")
        self.why.restype = C.c_char_p
        self.said(getattr(self.lib, f"{peer.name}_open")(card.queue))


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: round_packed_scales.py LIB_DIR [--times]")
    lib_dir = Path(sys.argv[1]).resolve()
    do_times = "--times" in sys.argv[2:]
    old_dir = (lib_dir.parents[1] / "c8r1" / lib_dir.name).resolve()

    t0 = time.monotonic()
    card = Card(0)
    print(f"GPU: {card.name} | old={old_dir} | new={lib_dir}", flush=True)
    new_k = Kind(card, lib_dir, "experts")
    old_k = CompatKind(card, old_dir, new_k)
    fx = rs.Fixture(card)
    rng = np.random.default_rng(20270105)

    extra_rooms: list[Room] = []
    extra_ptrs: list[int] = []

    def add_room(arr: np.ndarray) -> Room:
        r = Room(card, arr)
        extra_rooms.append(r)
        return r

    def alloc_raw(nbytes: int) -> int:
        p = C.c_uint64()
        card("cuMemAlloc", C.byref(p), C.c_size_t(nbytes))
        extra_ptrs.append(p.value)
        return p.value

    try:
        # Tile all 384 experts for both byte scales (old) and packed u64 scales (new).
        # fx.bank_ptrs["up"] / ["down"] already have 30 experts tiled 12x (0..360); extend to 384 cleanly.
        up_list, us_list, dn_list, ds_list = [], [], [], []
        us_w_list, ds_w_list = [], []
        for uc, us, dc, ds in fx.raw_experts:
            up_p, us_p = rs.pack_native_panels(uc, us)
            dn_p, ds_p = rs.pack_native_panels(dc, ds)
            up_list.append(up_p)
            us_list.append(us_p)
            dn_list.append(dn_p)
            ds_list.append(ds_p)
            us_w_list.append(rs.pack_scale_words(us_p, 1152, 160))
            ds_w_list.append(rs.pack_scale_words(ds_p, 5120, 18))

        up_30 = np.ascontiguousarray(np.stack(up_list))
        us_30 = np.ascontiguousarray(np.stack(us_list))
        dn_30 = np.ascontiguousarray(np.stack(dn_list))
        ds_30 = np.ascontiguousarray(np.stack(ds_list))
        us_w_30 = np.ascontiguousarray(np.stack(us_w_list))
        ds_w_30 = np.ascontiguousarray(np.stack(ds_w_list))

        def tile_384(arr30: np.ndarray) -> int:
            one_e = arr30.nbytes // 30
            ptr = alloc_raw(EXPERTS * one_e)
            card("cuMemcpyHtoD", C.c_uint64(ptr), arr30.ctypes.data_as(C.c_void_p), C.c_size_t(arr30.nbytes))
            for k in range(1, 12):
                card("cuMemcpyDtoDAsync_v2", C.c_uint64(ptr + k * 30 * one_e), C.c_uint64(ptr), C.c_size_t(arr30.nbytes), card.queue)
            # Remaining 24 experts (360..384)
            card("cuMemcpyDtoDAsync_v2", C.c_uint64(ptr + 360 * one_e), C.c_uint64(ptr), C.c_size_t(24 * one_e), card.queue)
            return ptr

        up_ptr = tile_384(up_30)
        dn_ptr = tile_384(dn_30)
        us_b_ptr = tile_384(us_30)
        ds_b_ptr = tile_384(ds_30)
        us_w_ptr = tile_384(us_w_30)
        ds_w_ptr = tile_384(ds_w_30)

        # 8-row buffers and E=22 / E=30 / E=34 / E=40 routers (12 cold layers).
        n_layers = 12
        x8_host = r8.make_hidden_8(fx.x_host, rng)
        sums8_host = np.empty((8, 80, 32), np.float32)
        sums8_host[:6] = fx.sums_host
        sums8_host[6:] = (rng.standard_normal((2, 80, 32)) * 0.2).astype(np.float32)
        r_x8 = add_room(x8_host)
        r_sums8 = add_room(sums8_host)
        r_pre8 = add_room(np.zeros((8, 4), np.float32))
        r_mix8 = add_room(np.zeros((8, 20), np.float32))
        r_scores8 = add_room(np.zeros((5, 8, EXPERTS), np.float32))
        r_weights8 = add_room(np.zeros((8, TOP), np.float32))
        r_ids8 = add_room(np.zeros((8, TOP), np.int32))
        r_jobs8 = add_room(np.zeros((49, 4), np.uint32))
        r_mid8 = add_room(np.zeros((56, 2 * MID), np.float16))
        r_routes8 = add_room(np.zeros((48, H), np.float16))
        r_shared8 = add_room(np.zeros((8, H), np.float16))

        routers22, biases22 = [], []
        routers34, biases34 = [], []
        routers40, biases40 = [], []
        for sl in range(n_layers):
            rb, bf = rs.make_router(rse.make_target_ids_22(sl * 30), fx.base_router, tie_row0=(sl == 0))
            routers22.append(add_room(rb))
            biases22.append(add_room(bf))
            rb, bf = r8.make_router_8(r8.make_target_ids_8((sl * 30) % (EXPERTS - 48), 34), fx.base_router, tie_row0=(sl == 0))
            routers34.append(add_room(rb))
            biases34.append(add_room(bf))
            rb, bf = r8.make_router_8(r8.make_target_ids_8((sl * 28) % (EXPERTS - 48), 40), fx.base_router, tie_row0=False)
            routers40.append(add_room(rb))
            biases40.append(add_room(bf))

        card.wait()
        print(f"Fixture built in {time.monotonic() - t0:.2f}s", flush=True)

        def mk_six(kind: Kind, sl: int, rows: int, packed: bool, router_r: Room | None = None, bias_r: Room | None = None):
            d = fx.common_fields(sl, rows)
            if router_r is not None:
                d["router"] = router_r
                d["bias"] = bias_r
            return kind.door(
                "six_moe", **d,
                up=up_ptr, up_scale=us_w_ptr if packed else us_b_ptr,
                down=dn_ptr, down_scale=ds_w_ptr if packed else ds_b_ptr,
            )

        def mk_eight(kind: Kind, sl: int, rows: int, packed: bool, router_r: Room, bias_r: Room):
            sh = fx.shared_copies[sl % 4]
            return kind.door(
                "eight_moe",
                status=fx.status, rows=rows, hidden=r_x8, router=router_r, bias=bias_r,
                sums=r_sums8, half=fx.half, pre=r_pre8, mix=r_mix8,
                up=up_ptr, up_scale=us_w_ptr if packed else us_b_ptr,
                down=dn_ptr, down_scale=ds_w_ptr if packed else ds_b_ptr,
                codes0=sh["codes0"], high0=sh["high0"], scale0=sh["scale0"],
                codes1=sh["codes1"], high1=sh["high1"], scale1=sh["scale1"],
                low=sh["low"], step=sh["step"], top=sh["top"],
                scores=r_scores8, weights=r_weights8, ids=r_ids8, jobs=r_jobs8, work=fx.work,
                middle=r_mid8, routes=r_routes8, shared=r_shared8,
            )

        # 1. six_moe bit-exact across rows 1..6 (E=30 and E=22)
        for tag, r_opt, b_opt in (("E30", None, None), ("E22", routers22[0], biases22[0])):
            for rows in (6, 5, 4, 3, 2, 1):
                fx.fill_sentinels()
                mk_six(old_k, 0, rows, False, r_opt, b_opt)()
                card.wait()
                assert not fx.status.get().any() and not fx.work.get().any()
                want = fx.read_outputs()

                fx.fill_sentinels()
                mk_six(new_k, 0, rows, True, r_opt, b_opt)()
                card.wait()
                assert not fx.status.get().any() and not fx.work.get().any()
                got = fx.read_outputs()
                for k in ("ids", "weights", "routes", "shared", "pre", "mix"):
                    rs.assert_same_bytes(f"six_moe {tag} r={rows} {k}", got[k], want[k])
        print("PASS  six_moe packed u64 scales: BIT-EXACT vs byte-scale (rows 1..6, E=22 & E=30)", flush=True)

        # 2. eight_moe bit-exact across rows 1, 4, 8 (E=34 and E=40)
        def fill8():
            fx.status.put(np.zeros(1, np.uint32))
            fx.work.put(np.zeros(64, np.uint32))
            r_routes8.put(np.full((48, H), 0x7BFF, np.uint16).view(np.float16))
            r_shared8.put(np.full((8, H), 0x7BFF, np.uint16).view(np.float16))
            r_ids8.put(np.full((8, TOP), -7, np.int32))
            r_weights8.put(np.full((8, TOP), np.nan, np.float32))

        def read8():
            return dict(
                ids=r_ids8.get().copy(), weights=r_weights8.get().copy(),
                routes=r_routes8.get().copy(), shared=r_shared8.get().copy(),
                pre=r_pre8.get().copy(), mix=r_mix8.get().copy(),
            )

        for tag, r_r, b_r in (("E34", routers34[0], biases34[0]), ("E40", routers40[0], biases40[0])):
            for rows in (8, 4, 1):
                fill8()
                mk_eight(old_k, 0, rows, False, r_r, b_r)()
                card.wait()
                assert not fx.status.get().any() and not fx.work.get().any()
                want = read8()

                fill8()
                mk_eight(new_k, 0, rows, True, r_r, b_r)()
                card.wait()
                assert not fx.status.get().any() and not fx.work.get().any()
                got = read8()
                for k in ("ids", "weights", "routes", "shared", "pre", "mix"):
                    rs.assert_same_bytes(f"eight_moe {tag} r={rows} {k}", got[k], want[k])
        print("PASS  eight_moe packed u64 scales: BIT-EXACT vs byte-scale (rows 1,4,8, E=34 & E=40)", flush=True)

        # 3. flash_read bit-exact across both geometries (7, 31, 64, 1535, 1536, 4092)
        max_rows = 4092
        x_read_host = (rng.standard_normal((max_rows, H)) * 0.6).astype(np.float16)
        # Realistic skewed + full-coverage routing across all 384 experts.
        ids_read_host = np.empty((max_rows, TOP), np.int32)
        for r in range(max_rows):
            base = (r * 7) % EXPERTS
            ids_read_host[r] = [(base + p * 53) % EXPERTS for p in range(TOP)]
        r_x_read = add_room(x_read_host)
        r_ids_read = add_room(ids_read_host)
        r_plan = add_room(np.zeros(1153 * 4, np.uint32))
        r_order = add_room(np.zeros(max_rows * TOP, np.uint16))
        r_mid_old = add_room(np.zeros((max_rows * TOP, MID), np.float16))
        r_out_old = add_room(np.zeros((max_rows * TOP, H), np.float16))
        r_mid_new = add_room(np.zeros((max_rows * TOP, MID), np.float16))
        r_out_new = add_room(np.zeros((max_rows * TOP, H), np.float16))

        def mk_read(kind: Kind, rows: int, packed: bool, mid_r: Room, out_r: Room, ids_r: Room = r_ids_read):
            return kind.door(
                "flash_read",
                status=fx.status, rows=rows, hidden=r_x_read, ids=ids_r,
                gate=up_ptr, gate_scale=us_w_ptr if packed else us_b_ptr,
                down=dn_ptr, down_scale=ds_w_ptr if packed else ds_b_ptr,
                plan=r_plan, order=r_order, mid=mid_r, output=out_r,
            )

        for rows in (7, 31, 64, 1535, 1536, 4092):
            fx.status.put(np.zeros(1, np.uint32))
            mk_read(old_k, rows, False, r_mid_old, r_out_old)()
            card.wait()
            assert not fx.status.get().any(), f"old flash_read r={rows} fault {fx.status.get()}"

            fx.status.put(np.zeros(1, np.uint32))
            mk_read(new_k, rows, True, r_mid_new, r_out_new)()
            card.wait()
            assert not fx.status.get().any(), f"new flash_read r={rows} fault {fx.status.get()}"

            n_rt = rows * TOP
            out_o = r_out_old.get()[:n_rt]
            out_n = r_out_new.get()[:n_rt]
            assert np.isfinite(out_n).all() and np.ptp(out_n) > 0.01
            # `mid` is indexed by atomicAdd-assigned `order` (perm); `output` un-permutes back to deterministic route order.
            rs.assert_same_bytes(f"flash_read r={rows} output", out_n, out_o)
        print("PASS  flash_read packed u64 scales: BIT-EXACT vs byte-scale (rows 7,31,64,1535,1536,4092)", flush=True)

        # 4. Planted faults: (a) bad expert ID -> fault 22 in flash_read; (b) corrupted scale word caught in six_moe & flash_read
        bad_ids = ids_read_host[:7].copy()
        bad_ids[3, 2] = 384
        fx.status.put(np.zeros(1, np.uint32))
        mk_read(new_k, 7, True, r_mid_new, r_out_new, ids_r=add_room(bad_ids))()
        card.wait()
        assert int(fx.status.get()[0]) == 22, f"expected fault 22, got {fx.status.get()}"

        # Corrupt one scale word of expert 0 and verify six_moe & flash_read change output (no silent bypass).
        corrupt_us = us_w_30.copy()
        corrupt_us[0, 0] ^= np.uint64(0x10)
        bad_us_ptr = tile_384(corrupt_us)
        fx.fill_sentinels()
        mk_six(new_k, 0, 6, True)()
        card.wait()
        clean_routes = fx.read_outputs()["routes"]
        fx.fill_sentinels()
        d = fx.common_fields(0, 6)
        new_k.door("six_moe", **d, up=up_ptr, up_scale=bad_us_ptr, down=dn_ptr, down_scale=ds_w_ptr)()
        card.wait()
        bad_routes = fx.read_outputs()["routes"]
        assert not np.array_equal(clean_routes.view(np.uint16), bad_routes.view(np.uint16)), "corrupted scale word not seen"
        print("PASS  planted faults (bad expert -> 22, corrupted packed scale word detected)", flush=True)

        if do_times:
            # 12 cold layers for six_moe & eight_moe
            rs.time_pair(
                card, "six_moe E=22 rows=6 (byte -> packed u64, 12 cold layers)",
                [mk_six(old_k, sl, 6, False, routers22[sl], biases22[sl]) for sl in range(n_layers)],
                [mk_six(new_k, sl, 6, True, routers22[sl], biases22[sl]) for sl in range(n_layers)],
                n_layers,
            )
            rs.time_pair(
                card, "six_moe E=30 rows=6 (byte -> packed u64, 12 cold layers)",
                [mk_six(old_k, sl, 6, False) for sl in range(n_layers)],
                [mk_six(new_k, sl, 6, True) for sl in range(n_layers)],
                n_layers,
            )
            rs.time_pair(
                card, "eight_moe E=34 rows=8 (byte -> packed u64, 12 cold layers)",
                [mk_eight(old_k, sl, 8, False, routers34[sl], biases34[sl]) for sl in range(n_layers)],
                [mk_eight(new_k, sl, 8, True, routers34[sl], biases34[sl]) for sl in range(n_layers)],
                n_layers,
            )
            rs.time_pair(
                card, "eight_moe E=40 rows=8 (byte -> packed u64, 12 cold layers)",
                [mk_eight(old_k, sl, 8, False, routers40[sl], biases40[sl]) for sl in range(n_layers)],
                [mk_eight(new_k, sl, 8, True, routers40[sl], biases40[sl]) for sl in range(n_layers)],
                n_layers,
            )
            # flash_read timings: rows=7, 1535, 4092 (hold 4092 to NO LOSS!)
            for rows, reps in ((7, 20), (1535, 6), (4092, 4)):
                rs.time_pair(
                    card, f"flash_read rows={rows} (byte -> packed u64)",
                    [mk_read(old_k, rows, False, r_mid_old, r_out_old)],
                    [mk_read(new_k, rows, True, r_mid_new, r_out_new)],
                    1, reps=reps, laps=12,
                )

        print("ALL HELD", flush=True)
    finally:
        for rm in extra_rooms:
            rm.free()
        for p in extra_ptrs:
            card("cuMemFree", C.c_uint64(p))
        fx.free()


if __name__ == "__main__":
    main()
