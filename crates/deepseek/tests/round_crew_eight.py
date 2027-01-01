# SPDX-License-Identifier: Apache-2.0
"""round_crew_eight.py LIB_DIR [--times]

Self-contained correctness, row-invariance, FP64 reference, planted-fault (10 faults),
and 12-cold-layer V100 benchmark for `experts.crew_eight` (rows 1..8, mixed resident native
+ four-part EXL3 experts in one 160-block crew).
"""
from __future__ import annotations

import ctypes as C
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import round_crew as rc  # noqa: E402
import round_eight as r8  # noqa: E402
import round_six as rs  # noqa: E402
import round_six_extra as rse  # noqa: E402
import trellis as trl  # noqa: E402
from card import Card, Kind, Room  # noqa: E402

ROWS8 = 8
ROUTES8 = ROWS8 * rs.TOP
H = rc.H
BLOCK = rc.BLOCK
WIDE = rc.WIDE
SCALES = rc.SCALES
UNIT_WORDS = rc.UNIT_WORDS


def build_exl3_slice_n(n: int, seed: int, force_3bit: bool = False) -> dict[str, np.ndarray]:
    """Build `n` unique EXL3 experts covering all 5 legal width pairs and 4/5-block shapes."""
    rng = np.random.default_rng(seed)
    cycle = [(2, 2), (2, 3), (3, 3), (2, 2), (3, 4), (2, 3), (3, 3), (4, 4), (2, 2), (3, 3)]
    pairs = [(3, 3)] * n if force_3bit else [cycle[i % len(cycle)] for i in range(n)]
    blocks = np.array([5 if i % 2 == 0 else 4 for i in range(n)], np.int32)
    bits = np.empty((2, n), np.int32)
    for i, (g, d) in enumerate(pairs):
        bits[0, i], bits[1, i] = g, d
    lengths = bits[[0, 0, 1]].astype(np.int64) * blocks[None, :] * UNIT_WORDS
    off = (lengths.cumsum() - lengths.ravel()).reshape(3, n).astype(np.uint64)
    total_words = int(lengths.sum())
    tr = rng.integers(0, 1 << 32, size=total_words, dtype=np.uint32)
    scales = np.zeros((3, n, SCALES), np.float16)
    for s in range(n):
        hid = int(blocks[s]) * BLOCK
        for j in range(3):
            inp, outp = (hid, H) if j == 2 else (H, hid)
            suh = (rng.standard_normal(inp) * 0.023).astype(np.float16)
            svh = (rng.choice([-1.0, 1.0], size=outp) * (1.0 + 0.05 * rng.standard_normal(outp))).astype(np.float16)
            scales[j, s, :inp] = suh
            out_off = WIDE if j == 2 else H
            scales[j, s, out_off : out_off + outp] = svh
    return dict(blocks=blocks, bits=bits, off=off, scales=scales, tr=tr, total_words=total_words)


def make_mix_tables_global(exl_fraction_num: int, exl_fraction_den: int) -> tuple[np.ndarray, np.ndarray]:
    """Assign each of the 384 experts to resident native (`places[e]=e%360`) or EXL3 (`local[e]=e`)."""
    places = np.full(rs.EXPERTS, -1, np.int32)
    local = np.full(rs.EXPERTS, -1, np.int32)
    for e in range(rs.EXPERTS):
        is_exl = ((e + 1) * exl_fraction_num) // exl_fraction_den > (e * exl_fraction_num) // exl_fraction_den
        if is_exl:
            local[e] = e
        else:
            places[e] = e % 360
    return places, local


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: round_crew_eight.py LIB_DIR [--times]")
    lib_dir = Path(sys.argv[1]).resolve()
    do_times = "--times" in sys.argv[2:]

    t0 = time.monotonic()
    card = Card(0)
    print(f"GPU: {card.name} | lib={lib_dir}", flush=True)
    ours = Kind(card, lib_dir, "experts")
    fx = rs.Fixture(card)
    rng = np.random.default_rng(20270101)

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
        n_layers = 12
        # Build 8-row inputs and output buffers.
        x8_host = r8.make_hidden_8(fx.x_host, rng)
        sums8_host = np.empty((ROWS8, 80, 32), np.float32)
        sums8_host[:6] = fx.sums.get().reshape(6, 80, 32)
        sums8_host[6:] = (rng.standard_normal((2, 80, 32)) * 0.2).astype(np.float32)

        r_x8 = add_room(x8_host)
        r_sums8 = add_room(sums8_host)
        r_x6_hi = add_room(x8_host[2:8].copy())
        r_sums6_hi = add_room(sums8_host[2:8].copy())
        r_x8_rev = add_room(x8_host[::-1].copy())
        r_sums8_rev = add_room(sums8_host[::-1].copy())
        r_x1 = add_room(np.zeros((1, rs.H), np.float16))
        r_sums1 = add_room(np.zeros((ROWS8, 80, 32), np.float32))
        r_x8_same = add_room(np.repeat(x8_host[0:1], ROWS8, axis=0))
        r_sums8_same = add_room(np.repeat(sums8_host[0:1], ROWS8, axis=0))

        r_pre8 = add_room(np.zeros((ROWS8, 4), np.float32))
        r_mix8 = add_room(np.zeros((ROWS8, 20), np.float32))
        r_scores8 = add_room(np.zeros((5, ROWS8, rs.EXPERTS), np.float32))
        r_weights8 = add_room(np.zeros((ROWS8, rs.TOP), np.float32))
        r_ids8 = add_room(np.zeros((ROWS8, rs.TOP), np.int32))
        r_jobs8 = add_room(np.zeros((1 + ROUTES8, 4), np.uint32))
        r_mid8 = add_room(np.zeros((ROUTES8 + ROWS8, 2 * rs.MID), np.float16))
        r_routes8 = add_room(np.zeros((ROUTES8, rs.H), np.float16))
        r_shared8 = add_room(np.zeros((ROWS8, rs.H), np.float16))
        r_scratch8 = add_room(np.zeros(2048 + ROUTES8 * 42240, np.uint8))
        r_scratch6 = add_room(np.zeros(2048 + 36 * 42240, np.uint8))

        # Layer-0 routers for 34-distinct, 40-distinct, 48-distinct (max SLOTS=48), and E=22 (6r).
        ids34_list = [r8.make_target_ids_8((sl * 30) % (rs.EXPERTS - 48), 34) for sl in range(n_layers)]
        ids40_list = [r8.make_target_ids_8((sl * 28) % (rs.EXPERTS - 48), 40) for sl in range(n_layers)]
        ids48_0 = r8.make_target_ids_8(0, 48)
        ids22_list = [rse.make_target_ids_22(sl * 30) for sl in range(n_layers)]

        routers34, biases34 = [], []
        routers40, biases40 = [], []
        routers22, biases22 = [], []
        for sl in range(n_layers):
            rb, bf = r8.make_router_8(ids34_list[sl], fx.base_router, tie_row0=(sl == 0))
            routers34.append(add_room(rb))
            biases34.append(add_room(bf))
            rb, bf = r8.make_router_8(ids40_list[sl], fx.base_router, tie_row0=False)
            routers40.append(add_room(rb))
            biases40.append(add_room(bf))
            # Pad E=22 (6 rows) to 8 rows for 6r crew_eight vs crew_six comparison.
            ids22_8 = np.vstack([ids22_list[sl], ids22_list[sl][4:6]])
            rb, bf = r8.make_router_8(ids22_8, fx.base_router, tie_row0=False)
            routers22.append(add_room(rb))
            biases22.append(add_room(bf))

        rb48, bf48 = r8.make_router_8(ids48_0, fx.base_router, tie_row0=False)
        r_router48 = add_room(rb48)
        r_bias48 = add_room(bf48)

        # Build 32 unique EXL3 experts x 12 cold HBM layers (384 held slots, 1:1 with global expert IDs).
        per_layer_exl = 32
        sl_mix = build_exl3_slice_n(per_layer_exl, seed=20270102, force_3bit=False)
        sl_3b = build_exl3_slice_n(per_layer_exl, seed=20270103, force_3bit=True)

        def upload_bank(sl: dict[str, np.ndarray]) -> dict[str, object]:
            n = len(sl["blocks"])
            held = n * n_layers
            per_w = int(sl["total_words"])
            total_w = per_w * n_layers
            blocks = np.tile(sl["blocks"], n_layers).astype(np.int32)
            bits = np.tile(sl["bits"], (1, n_layers)).astype(np.int32)
            off = np.empty((3, held), np.uint64)
            for k in range(n_layers):
                off[:, k * n : (k + 1) * n] = sl["off"] + np.uint64(k * per_w)
            scales = np.tile(sl["scales"], (1, n_layers, 1))
            tr_ptr = alloc_raw(total_w * 4)
            card("cuMemcpyHtoD", C.c_uint64(tr_ptr), sl["tr"].ctypes.data_as(C.c_void_p), C.c_size_t(sl["tr"].nbytes))
            for k in range(1, n_layers):
                card("cuMemcpyDtoDAsync_v2", C.c_uint64(tr_ptr + k * per_w * 4), C.c_uint64(tr_ptr), C.c_size_t(sl["tr"].nbytes), card.queue)
            return dict(
                held=held, words=total_w, blocks_np=blocks, bits_np=bits, off_np=off, scales_np=scales,
                blocks=add_room(blocks), bits=add_room(bits), off=add_room(off),
                scales=add_room(scales), tr=tr_ptr,
            )

        bank_mix = upload_bank(sl_mix)
        bank_3b = upload_bank(sl_3b)

        # Mix tables: all_native (0/1), served (~30% EXL3: 3/10), half (1/2), all_exl3 (1/1).
        mixes: dict[str, tuple[Room, Room, np.ndarray, np.ndarray]] = {}
        for name, num, den in (("all_native", 0, 1), ("served", 3, 10), ("half", 1, 2), ("all_exl3", 1, 1)):
            pl, lo = make_mix_tables_global(num, den)
            mixes[name] = (add_room(pl), add_room(lo), pl, lo)

        # Decode layer-0 EXL3 experts in FP64 for independent verification (served mix on ids34_list[0]).
        served_lo = mixes["served"][3]
        decoded_exl: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for eid in sorted(set(int(v) for v in ids34_list[0].ravel())):
            slot = int(served_lo[eid])
            if slot < 0:
                continue
            local_slot = slot % per_layer_exl
            hid = int(sl_mix["blocks"][local_slot]) * BLOCK
            mats = []
            for j in range(3):
                inp, outp = (hid, H) if j == 2 else (H, hid)
                b = int(sl_mix["bits"][1 if j == 2 else 0, local_slot])
                st = int(sl_mix["off"][j, local_slot])
                ln = b * int(sl_mix["blocks"][local_slot]) * UNIT_WORDS
                out_off = WIDE if j == 2 else H
                mats.append(trl.decode_matrix_f64(
                    sl_mix["tr"][st : st + ln],
                    sl_mix["scales"][j, local_slot, :inp],
                    sl_mix["scales"][j, local_slot, out_off : out_off + outp],
                    b,
                ))
            decoded_exl[eid] = (mats[0], mats[1], mats[2])

        card.wait()
        print(f"Fixture built in {time.monotonic() - t0:.2f}s (EXL3 decoded={len(decoded_exl)})", flush=True)

        def fill8_sentinels() -> None:
            fx.status.put(np.zeros(1, np.uint32))
            fx.work.put(np.zeros(64, np.uint32))
            r_routes8.put(np.full((ROUTES8, rs.H), 0x7BFF, np.uint16).view(np.float16))
            r_shared8.put(np.full((ROWS8, rs.H), 0x7BFF, np.uint16).view(np.float16))
            r_ids8.put(np.full((ROWS8, rs.TOP), -7, np.int32))
            r_weights8.put(np.full((ROWS8, rs.TOP), np.nan, np.float32))

        def read8() -> dict[str, np.ndarray]:
            return {
                "ids": r_ids8.get().reshape(ROWS8, rs.TOP).copy(),
                "weights": r_weights8.get().reshape(ROWS8, rs.TOP).copy(),
                "routes": r_routes8.get().reshape(ROUTES8, rs.H).copy(),
                "shared": r_shared8.get().reshape(ROWS8, rs.H).copy(),
                "pre": r_pre8.get().reshape(ROWS8, 4).copy(),
                "mix": r_mix8.get().reshape(ROWS8, 20).copy(),
            }

        def mk_crew8(
            sl: int,
            rows: int,
            mix_name: str,
            router_r: Room,
            bias_r: Room,
            bank: dict[str, object] = bank_mix,
            x_r: Room = r_x8,
            sums_r: Room = r_sums8,
            places_override: Room | None = None,
            local_override: Room | None = None,
            blocks_override: Room | None = None,
            bits_override: Room | None = None,
            off_override: Room | None = None,
        ) -> Callable[[], None]:
            pl, lo = mixes[mix_name][0], mixes[mix_name][1]
            return ours.door(
                "crew_eight",
                status=fx.status, rows=rows, hidden=x_r, router=router_r, bias=bias_r,
                sums=sums_r, half=fx.half, pre=r_pre8, mix=r_mix8,
                codes0=fx.shared_copies[sl % 4]["codes0"], high0=fx.shared_copies[sl % 4]["high0"], scale0=fx.shared_copies[sl % 4]["scale0"],
                codes1=fx.shared_copies[sl % 4]["codes1"], high1=fx.shared_copies[sl % 4]["high1"], scale1=fx.shared_copies[sl % 4]["scale1"],
                low=fx.shared_copies[sl % 4]["low"], step=fx.shared_copies[sl % 4]["step"], top=fx.shared_copies[sl % 4]["top"],
                scores=r_scores8, weights=r_weights8, ids=r_ids8, jobs=r_jobs8, work=fx.work,
                middle=r_mid8, routes=r_routes8, shared=r_shared8,
                slots=fx.cache_slots, places=places_override or pl, cache=fx.cache_ptr,
                held=bank["held"], words=bank["words"], local=local_override or lo,
                blocks=blocks_override or bank["blocks"], bits=bits_override or bank["bits"],
                off=off_override or bank["off"], scales=bank["scales"], tr=bank["tr"], scratch=r_scratch8,
            )

        def mk_crew6(
            sl: int, rows: int, mix_name: str, router_r: Room, bias_r: Room,
            bank: dict[str, object] = bank_mix, x_r: Room | None = None, sums_r: Room | None = None,
        ) -> Callable[[], None]:
            d = fx.common_fields(sl, rows)
            d["router"] = router_r
            d["bias"] = bias_r
            if x_r is not None:
                d["hidden"] = x_r
            if sums_r is not None:
                d["sums"] = sums_r
            pl, lo = mixes[mix_name][0], mixes[mix_name][1]
            return ours.door(
                "crew_six", **d,
                slots=fx.cache_slots, places=pl, cache=fx.cache_ptr,
                held=bank["held"], words=bank["words"], local=lo,
                blocks=bank["blocks"], bits=bank["bits"], off=bank["off"],
                scales=bank["scales"], tr=bank["tr"], scratch=r_scratch6,
            )

        # Update fx.x to match x8_host[:6] (with orthogonal spikes) so crew_six sees identical rows 0..5.
        fx.x.put(x8_host[:6].copy())
        card.wait()

        # 1. Bit-for-bit equality vs crew_six across all 5 mixes (rows 0..5 and rows 2..7) + rows 1..8 clean.
        for mix_name, bank in (
            ("all_native", bank_mix),
            ("served", bank_mix),
            ("half", bank_mix),
            ("all_exl3", bank_mix),
            ("served", bank_3b),
        ):
            for rows in (8, 7, 6, 4, 3, 2, 1):
                fill8_sentinels()
                mk_crew8(0, rows, mix_name, routers34[0], biases34[0], bank=bank)()
                card.wait()
                assert not fx.status.get().any(), f"{mix_name} r={rows}: fault {fx.status.get()}"
                assert not fx.work.get().any(), f"{mix_name} r={rows}: work not zeroed"
                got = read8()
                assert np.array_equal(got["ids"][:rows], ids34_list[0][:rows]), f"{mix_name} r={rows}: ids mismatch"
                if rows == 8:
                    # Compare rows 0..5 against crew_six
                    fx.fill_sentinels()
                    mk_crew6(0, 6, mix_name, routers34[0], biases34[0], bank=bank)()
                    card.wait()
                    want_lo = fx.read_outputs()
                    for k in ("ids", "weights", "shared", "pre", "mix"):
                        rs.assert_same_bytes(f"{mix_name} [0..6] {k}", got[k][:6], want_lo[k][:6])
                    rs.assert_same_bytes(f"{mix_name} [0..6] routes", got["routes"][:36], want_lo["routes"][:36])
                    # Compare rows 2..7 against crew_six
                    fx.fill_sentinels()
                    mk_crew6(0, 6, mix_name, routers34[0], biases34[0], bank=bank, x_r=r_x6_hi, sums_r=r_sums6_hi)()
                    card.wait()
                    want_hi = fx.read_outputs()
                    for k in ("ids", "weights", "shared", "pre", "mix"):
                        rs.assert_same_bytes(f"{mix_name} [2..8] {k}", got[k][2:8], want_hi[k][:6])
                    rs.assert_same_bytes(f"{mix_name} [2..8] routes", got["routes"][12:48], want_hi["routes"][:36])

        # 2. Row invariance: same bits alone (rows=1), beside 7 others (rows=8), and in reversed slots [7..0].
        fill8_sentinels()
        mk_crew8(0, 8, "served", routers34[0], biases34[0])()
        card.wait()
        got_fwd = read8()

        fill8_sentinels()
        mk_crew8(0, 8, "served", routers34[0], biases34[0], x_r=r_x8_rev, sums_r=r_sums8_rev)()
        card.wait()
        got_rev = read8()
        for r in range(ROWS8):
            rev_slot = ROWS8 - 1 - r
            for k in ("ids", "weights", "shared", "pre", "mix"):
                rs.assert_same_bytes(f"row-inv rev r={r} {k}", got_rev[k][rev_slot], got_fwd[k][r])
            rs.assert_same_bytes(
                f"row-inv rev r={r} routes",
                got_rev["routes"][rev_slot * rs.TOP : (rev_slot + 1) * rs.TOP],
                got_fwd["routes"][r * rs.TOP : (r + 1) * rs.TOP],
            )
            # Alone (rows=1)
            r_x1.put(x8_host[r : r + 1].copy())
            s1 = np.zeros((ROWS8, 80, 32), np.float32)
            s1[0] = sums8_host[r]
            r_sums1.put(s1)
            fill8_sentinels()
            mk_crew8(0, 1, "served", routers34[0], biases34[0], x_r=r_x1, sums_r=r_sums1)()
            card.wait()
            assert not fx.status.get().any() and not fx.work.get().any()
            got_solo = read8()
            for k in ("ids", "weights", "shared", "pre", "mix"):
                rs.assert_same_bytes(f"row-inv solo r={r} {k}", got_solo[k][0], got_fwd[k][r])
            rs.assert_same_bytes(f"row-inv solo r={r} routes", got_solo["routes"][: rs.TOP], got_fwd["routes"][r * rs.TOP : (r + 1) * rs.TOP])

        # 3. Edge cases: all-same 8 rows (job.rows == 8 for native & EXL3) + 48 distinct experts (max SLOTS=48).
        fill8_sentinels()
        mk_crew8(0, 8, "served", routers34[0], biases34[0], x_r=r_x8_same, sums_r=r_sums8_same)()
        card.wait()
        assert not fx.status.get().any() and not fx.work.get().any()
        got_same = read8()
        for r in range(ROWS8):
            for k in ("ids", "weights", "shared", "pre", "mix"):
                rs.assert_same_bytes(f"all-same r={r} {k}", got_same[k][r], got_fwd[k][0])
            rs.assert_same_bytes(f"all-same r={r} routes", got_same["routes"][r * rs.TOP : (r + 1) * rs.TOP], got_fwd["routes"][: rs.TOP])

        fill8_sentinels()
        mk_crew8(0, 8, "served", r_router48, r_bias48)()
        card.wait()
        assert not fx.status.get().any() and not fx.work.get().any()
        got48 = read8()
        assert np.array_equal(got48["ids"], ids48_0), "48-distinct ids mismatch"
        fx.fill_sentinels()
        mk_crew6(0, 6, "served", r_router48, r_bias48, x_r=r_x6_hi, sums_r=r_sums6_hi)()
        card.wait()
        want48_hi = fx.read_outputs()
        rs.assert_same_bytes("48-distinct [2..8] routes", got48["routes"][12:48], want48_hi["routes"][:36])

        # 4. Independent FP64 check on served 8-row output (EXL3 routes + router weights).
        x64 = x8_host.astype(np.float64)
        worst_exl = 0.0
        for r in range(ROWS8):
            for p in range(rs.TOP):
                e = int(ids34_list[0][r, p])
                if e in decoded_exl:
                    wg, wu, wd = decoded_exl[e]
                    g = np.minimum(x64[r] @ wg, 10.0)
                    u = np.clip(x64[r] @ wu, -10.0, 10.0)
                    mid = (g / (1.0 + np.exp(-g))) * u
                    ref = mid @ wd
                    worst_exl = max(worst_exl, rs.rel_err(got_fwd["routes"][r * rs.TOP + p], ref))
        assert worst_exl < 0.003, f"EXL3 FP64 rel_err too high: {worst_exl}"

        # 5. Ten planted faults ("Breaks on purpose: at least eight, all seen").
        pl_srv, lo_srv = mixes["served"][2], mixes["served"][3]
        nat_e = next(int(e) for e in ids34_list[0].ravel() if pl_srv[int(e)] >= 0)
        exl_e = next(int(e) for e in ids34_list[0].ravel() if lo_srv[int(e)] >= 0)
        exl_slot = int(lo_srv[exl_e])

        def expect_fault(label: str, want_code: int, **kw) -> None:
            fill8_sentinels()
            mk_crew8(0, 8, "served", routers34[0], biases34[0], **kw)()
            card.wait()
            code = int(fx.status.get()[0])
            assert code == want_code, f"fault {label}: expected {want_code}, got {code}"

        # Fault 1: places[nat_e] = -2 -> 26
        p1 = pl_srv.copy(); p1[nat_e] = -2
        expect_fault("places_neg", 26, places_override=add_room(p1))
        # Fault 2: places[nat_e] = slots -> 26
        p2 = pl_srv.copy(); p2[nat_e] = fx.cache_slots
        expect_fault("places_oob", 26, places_override=add_room(p2))
        # Fault 3: local[exl_e] = -2 -> 26
        l1 = lo_srv.copy(); l1[exl_e] = -2
        expect_fault("local_neg", 26, local_override=add_room(l1))
        # Fault 4: local[exl_e] = held -> 26
        l2 = lo_srv.copy(); l2[exl_e] = bank_mix["held"]
        expect_fault("local_oob", 26, local_override=add_room(l2))
        # Fault 5: blocks[exl_slot] = 3 -> 31
        b1 = bank_mix["blocks_np"].copy(); b1[exl_slot] = 3
        expect_fault("bad_blocks", 31, blocks_override=add_room(b1))
        # Fault 6: bits[0, exl_slot] = 5 -> 32
        bt1 = bank_mix["bits_np"].copy(); bt1[0, exl_slot] = 5
        expect_fault("bad_up_bits", 32, bits_override=add_room(bt1))
        # Fault 7: bits[1, exl_slot] = 1 -> 32
        bt2 = bank_mix["bits_np"].copy(); bt2[1, exl_slot] = 1
        expect_fault("bad_dn_bits", 32, bits_override=add_room(bt2))
        # Fault 8: off[0, exl_slot] = words (OOB trellis offset) -> 26, zero OOB
        o1 = bank_mix["off_np"].copy(); o1[0, exl_slot] = np.uint64(bank_mix["words"])
        expect_fault("bad_off_oob", 26, off_override=add_room(o1))
        # Fault 9: dropped expert sentinel (places=-1 and local=-1 -> route keeps 0x7bff untouched)
        p9, l9 = pl_srv.copy(), lo_srv.copy()
        p9[nat_e] = -1; l9[nat_e] = -1; p9[exl_e] = -1; l9[exl_e] = -1
        fill8_sentinels()
        mk_crew8(0, 8, "served", routers34[0], biases34[0], places_override=add_room(p9), local_override=add_room(l9))()
        card.wait()
        assert not fx.status.get().any() and not fx.work.get().any()
        got_drop = read8()
        for r in range(ROWS8):
            for p in range(rs.TOP):
                e = int(ids34_list[0][r, p])
                if e in (nat_e, exl_e):
                    assert np.all(got_drop["routes"][r * rs.TOP + p].view(np.uint16) == 0x7BFF), f"dropped e={e} overwritten"
        # Fault 10: corrupted EXL3 trellis word caught by FP64 + NaN isolation on row 0
        bad_tr = sl_mix["tr"].copy()
        bad_tr[int(sl_mix["off"][0, exl_slot % per_layer_exl]) : int(sl_mix["off"][0, exl_slot % per_layer_exl]) + 64] ^= np.uint32(0xFFFFFFFF)
        bad_sl = dict(sl_mix, tr=bad_tr)
        bad_bank = upload_bank(bad_sl)
        fill8_sentinels()
        mk_crew8(0, 8, "served", routers34[0], biases34[0], bank=bad_bank)()
        card.wait()
        got_bad = read8()
        r_exl, p_exl = next((r, p) for r in range(ROWS8) for p in range(rs.TOP) if int(ids34_list[0][r, p]) == exl_e)
        wg, wu, wd = decoded_exl[exl_e]
        g = np.minimum(x64[r_exl] @ wg, 10.0)
        u = np.clip(x64[r_exl] @ wu, -10.0, 10.0)
        ref = ((g / (1.0 + np.exp(-g))) * u) @ wd
        bad_err = rs.rel_err(got_bad["routes"][r_exl * rs.TOP + p_exl], ref)
        assert bad_err > 0.01, f"corrupted trellis not detected: err={bad_err}"
        # NaN isolation on row 0: rows 1..7 stay finite and bit-identical
        x_nan = x8_host.copy(); x_nan[0, 512] = np.float16(np.nan)
        fill8_sentinels()
        mk_crew8(0, 8, "served", routers34[0], biases34[0], x_r=add_room(x_nan))()
        card.wait()
        assert not fx.status.get().any() and not fx.work.get().any()
        got_nan = read8()
        assert np.isnan(got_nan["shared"][0]).any(), "NaN not preserved on row 0"
        assert np.isfinite(got_nan["shared"][1:]).all(), "NaN leaked into rows 1..7"

        print(
            f"PASS  crew_eight (rows 1..8, 5 mixes, bit-exact == crew_six [0..6]/[2..8], "
            f"row-invariant solo/fwd/rev, all-same-8r, 48-distinct, EXL3 FP64 err={worst_exl:.6f}, "
            f"10/10 planted faults caught [bad_tr err={bad_err:.4f}], NaN isolated)",
            flush=True,
        )

        if do_times:
            # 12 cold layers V100 timings across realistic 8-card EXL3 multi-chat mixes, plus 6r parity vs crew_six.
            c6_calls = [mk_crew6(sl, 6, "served", routers22[sl], biases22[sl]) for sl in range(n_layers)]
            c8_6r_calls = [mk_crew8(sl, 6, "served", routers22[sl], biases22[sl]) for sl in range(n_layers)]
            rs.time_pair(card, "crew_eight vs crew_six served E=22 rows=6 (12 cold layers)", c6_calls, c8_6r_calls, n_layers)

            solo_cases = [
                ("crew_eight all_native E=34 rows=8 (12 cold layers)", "all_native", 8, routers34, biases34, bank_mix),
                ("crew_eight served ~24nat+10exl E=34 rows=8 (12 cold layers)", "served", 8, routers34, biases34, bank_mix),
                ("crew_eight served ~28nat+12exl E=40 rows=8 (12 cold layers)", "served", 8, routers40, biases40, bank_mix),
                ("crew_eight half ~17nat+17exl E=34 rows=8 (12 cold layers)", "half", 8, routers34, biases34, bank_mix),
                ("crew_eight 3bit ~24nat+10exl E=34 rows=8 (12 cold layers)", "served", 8, routers34, biases34, bank_3b),
                ("crew_eight served E=16 rows=4 (12 cold layers)", "served", 4, routers34, biases34, bank_mix),
                ("crew_eight served E=6  rows=1 (12 cold layers)", "served", 1, routers34, biases34, bank_mix),
            ]
            for label, mix_name, rows, r_list, b_list, bank in solo_cases:
                calls = [mk_crew8(sl, rows, mix_name, r_list[sl], b_list[sl], bank=bank) for sl in range(n_layers)]
                rs.time_pair(card, label, calls, None, n_layers)

        print("ALL HELD", flush=True)
    finally:
        for rm in extra_rooms:
            rm.free()
        for p in extra_ptrs:
            card("cuMemFree", C.c_uint64(p))
        fx.free()


if __name__ == "__main__":
    main()
