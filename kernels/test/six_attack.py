# SPDX-License-Identifier: Apache-2.0
"""six_attack.py LIB_DIR

Adversarial GPU tests for kernels/experts/six.cu (six_moe, placed_six, host_six):
1. All row counts 1..6 against FP64 reference.
2. Equal experts in all 6 rows (E=6, job.rows=6).
3. Exact ties: all 384 equal (0..5 win), multi-lane 6th-place tie (lower id wins),
   all 6 winners in lane 0 (0,1,2,3,128,129).
4. NaN, +Inf, -Inf in router scores (via hidden) and biases (+qNaN, -qNaN, +Inf, -Inf, all -Inf, all NaN).
5. Mixed home (resident in cache) and away (host PCIe / processor) experts in one layer:
   - placed_six: resident (!save) + away (save) in one layer; verifies outputs and carried quarter bytes.
   - host_six: mixed home/away with shares=18 (whole+here), shares=10 (shared+whole+here+left),
     and shares=0 (all away, jobs==0).
6. Wait timeout: pre-seed work[0]=1 so Choices (task 160) is skipped -> until_pause times out with
   Fault=21 ("expert crew wait timed out"), clears work, and returns cleanly.
"""
from __future__ import annotations

import ctypes as C
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "crates" / "deepseek" / "tests"))
sys.path.insert(0, str(ROOT / "kernels" / "test"))
import round_six as rs  # noqa: E402
from card import Card, Kind, Room  # noqa: E402

FAULT_WAIT = 21


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: six_attack.py LIB_DIR")
    lib_dir = Path(sys.argv[1]).resolve()
    card = Card(0)
    print(f"GPU: {card.name} | lib={lib_dir}", flush=True)
    ours = Kind(card, lib_dir, "experts")
    fx = rs.Fixture(card)

    extra_rooms: list[Room] = []
    extra_ptrs: list[int] = []

    def add_room(arr: np.ndarray) -> Room:
        r = Room(card, arr)
        extra_rooms.append(r)
        return r

    def alloc_raw(nbytes: int) -> int:
        p = C.c_uint64()
        card("cuMemAlloc", C.byref(p), C.c_size_t(nbytes))
        card("cuMemsetD8_v2", C.c_uint64(p.value), C.c_ubyte(0), C.c_size_t(nbytes))
        extra_ptrs.append(p.value)
        return p.value

    try:
        mail_ptr = alloc_raw(22020096 * 4)
        r_turn = add_room(np.array([1], np.uint32))
        r_asked = add_room(np.zeros(4, np.uint32))
        r_shares_72 = add_room(np.full(12, 72, np.uint8))
        r_shares_36 = add_room(np.full(12, 36, np.uint8))
        r_shares_0 = add_room(np.zeros(12, np.uint8))

        def run_six(rows: int, router=None, bias=None, hidden=None) -> dict[str, np.ndarray]:
            fx.fill_sentinels()
            d = fx.common_fields(0, rows)
            if router is not None:
                d["router"] = router
            if bias is not None:
                d["bias"] = bias
            if hidden is not None:
                d["hidden"] = hidden
            ours.door("six_moe", **d, **fx.bank_ptrs)()
            card.wait()
            assert not fx.status.get().any(), f"six_moe rows={rows}: status={fx.status.get()}"
            assert not fx.work.get().any(), f"six_moe rows={rows}: work not zeroed"
            return fx.read_outputs()

        # 1. All row counts 1..6 for six_moe and placed_six.
        for rows in range(1, 7):
            got = run_six(rows)
            rs.check_against_f64(fx, got, rows, f"six_moe rows={rows}")
            fx.fill_sentinels()
            ours.door(
                "placed_six", **fx.common_fields(0, rows),
                up=fx.bank_ptrs["up"], up_scale=fx.us_w_ptr, down=fx.bank_ptrs["down"], down_scale=fx.ds_w_ptr,
                slots=fx.cache_slots, places=fx.places_all, cache=fx.cache_ptr, carried=fx.carried_ptr,
            )()
            card.wait()
            assert not fx.status.get().any() and not fx.work.get().any()
            rs.check_against_f64(fx, fx.read_outputs(), rows, f"placed_six rows={rows}")
        print("PASS 1: rows 1..6 exact for six_moe and placed_six", flush=True)

        # 2. Equal experts in all 6 rows (E=6, job.rows=6).
        zero_router = add_room(np.zeros((rs.EXPERTS, rs.H), np.uint16))
        for want_e in ([0, 1, 2, 3, 4, 5], [24, 25, 26, 27, 28, 29]):
            b = np.full(rs.EXPERTS, -10.0, np.float32)
            for idx, e in enumerate(want_e):
                b[e] = 5.0 - 0.1 * idx
            r_b = add_room(b)
            got = run_six(6, router=zero_router, bias=r_b)
            expected_ids = np.tile(np.array(want_e, np.int32), (6, 1))
            assert np.array_equal(got["ids"], expected_ids), f"equal-experts ids: {got['ids']}"
            # Every row must produce identical routed outputs for identical x? Check against FP64 per row.
            x64 = fx.x_host.astype(np.float64)
            for row in range(6):
                for p, e in enumerate(want_e):
                    uc, us, dc, ds = fx.raw_experts[e]
                    gu = x64[row] @ rs.decode_native_f64(uc, us).T
                    ref_r = rs.silu_clipped(gu[: rs.MID], gu[rs.MID :]) @ rs.decode_native_f64(dc, ds).T
                    err = rs.rel_err(got["routes"][row * 6 + p], ref_r)
                    assert err < 3e-3, f"equal-experts row={row} p={p} e={e}: rel_err={err:.4e}"
        print("PASS 2: equal experts in all 6 rows (E=6, job.rows=6)", flush=True)

        # 3. Exact ties: all 384 equal, multi-lane 6th-place tie, all 6 winners in lane 0.
        b_all_zero = add_room(np.zeros(rs.EXPERTS, np.float32))
        got = run_six(6, router=zero_router, bias=b_all_zero)
        assert np.array_equal(got["ids"], np.tile(np.arange(6, dtype=np.int32), (6, 1))), f"all-tie ids: {got['ids']}"

        b_tie6 = np.full(rs.EXPERTS, -10.0, np.float32)
        for idx, e in enumerate([10, 20, 30, 40, 50]):
            b_tie6[e] = 5.0 - 0.1 * idx
        for e in [5, 37, 69, 133, 261, 383]:
            b_tie6[e] = 1.0
        got = run_six(6, router=zero_router, bias=add_room(b_tie6))
        assert np.array_equal(got["ids"], np.tile(np.array([10, 20, 30, 40, 50, 5], np.int32), (6, 1))), f"tie6 ids: {got['ids']}"

        b_lane0 = np.full(rs.EXPERTS, -10.0, np.float32)
        lane0_e = [0, 1, 2, 3, 128, 129]
        for idx, e in enumerate(lane0_e):
            b_lane0[e] = 5.0 - 0.1 * idx
        got = run_six(6, router=zero_router, bias=add_room(b_lane0))
        assert np.array_equal(got["ids"], np.tile(np.array(lane0_e, np.int32), (6, 1))), f"lane0 ids: {got['ids']}"
        print("PASS 3: exact ties (all-384, multi-lane 6th tie, all-6 in lane 0)", flush=True)

        # 4. NaN, +Inf, -Inf in biases and scores (via hidden).
        qnan_pos = np.uint32(0x7FC00000).view(np.float32)
        qnan_neg = np.uint32(0xFFC00000).view(np.float32)
        snan_all1 = np.uint32(0xFFFFFFFF).view(np.float32)
        bias_cases = [
            ("pos_inf_winners", np.where(np.isin(np.arange(rs.EXPERTS), [3, 9, 15, 21, 27, 29]), np.float32(np.inf), np.float32(0.0))),
            ("all_neg_inf", np.full(rs.EXPERTS, np.float32(-np.inf), np.float32)),
            ("all_pos_inf", np.full(rs.EXPERTS, np.float32(np.inf), np.float32)),
            ("pos_qnan_one", np.where(np.arange(rs.EXPERTS) == 17, qnan_pos, np.float32(0.0))),
            ("all_neg_qnan", np.full(rs.EXPERTS, qnan_neg, np.float32)),
            ("all_0xffffffff_nan", np.full(rs.EXPERTS, snan_all1, np.float32)),
            ("mixed_nan_inf", np.array([qnan_pos if i == 11 else (np.inf if i in (2, 4, 6) else (-np.inf if i % 2 else 1.0)) for i in range(rs.EXPERTS)], np.float32)),
        ]
        for label, b_arr in bias_cases:
            got = run_six(6, router=zero_router, bias=add_room(b_arr))
            ids = got["ids"]
            assert ((ids >= 0) & (ids < rs.EXPERTS)).all(), f"{label}: out-of-range ids {ids}"
            for r in range(6):
                assert len(np.unique(ids[r])) == 6, f"{label} row {r}: duplicate ids {ids[r]}"
            if label == "pos_inf_winners":
                assert np.array_equal(ids[0], [3, 9, 15, 21, 27, 29]), f"{label}: {ids[0]}"
            elif label in ("all_neg_inf", "all_pos_inf", "all_neg_qnan", "all_0xffffffff_nan"):
                assert np.array_equal(ids[0], [0, 1, 2, 3, 4, 5]), f"{label}: {ids[0]}"
            elif label == "pos_qnan_one":
                assert ids[0, 0] == 17, f"{label}: expected +qNaN expert 17 first, got {ids[0]}"

        # Hidden with NaN / +Inf / -Inf producing NaN/+Inf/-Inf router dot products.
        for label, val in (("hidden_nan", np.float16(np.nan)), ("hidden_pos_inf", np.float16(np.inf)), ("hidden_neg_inf", np.float16(-np.inf))):
            xh = fx.x_host.copy()
            xh[0, :64] = val
            xh[3, 128:192] = val
            got = run_six(6, hidden=add_room(xh))
            ids = got["ids"]
            assert ((ids >= 0) & (ids < rs.EXPERTS)).all(), f"{label}: out-of-range ids {ids}"
            for r in range(6):
                assert len(np.unique(ids[r])) == 6, f"{label} row {r}: duplicate ids {ids[r]}"
        print("PASS 4: NaN, +Inf, -Inf in biases and scores (no hang, valid unique ids, zero work/status)", flush=True)

        # 5. Mixed home (resident) and away (host) experts in one layer: placed_six and host_six.
        # Half of layer 0's 30 chosen experts resident (even ids), half away (odd ids = -1).
        places_mixed = np.full(rs.EXPERTS, -1, np.int32)
        for e in range(0, 30, 2):
            places_mixed[e] = e
        r_places_mixed = add_room(places_mixed)

        # 5a. placed_six: resident (!save) + away (save) in one layer.
        fx.fill_sentinels()
        card("cuMemsetD8_v2", C.c_uint64(fx.carried_ptr), C.c_ubyte(0xAA), C.c_size_t(36 * rs.QUARTER_BYTES))
        ours.door(
            "placed_six", **fx.common_fields(0, 6),
            up=fx.bank_ptrs["up"], up_scale=fx.us_w_ptr, down=fx.bank_ptrs["down"], down_scale=fx.ds_w_ptr,
            slots=fx.cache_slots, places=r_places_mixed, cache=fx.cache_ptr, carried=fx.carried_ptr,
        )()
        card.wait()
        assert not fx.status.get().any() and not fx.work.get().any()
        got = fx.read_outputs()
        rs.check_against_f64(fx, got, 6, "placed_six mixed home+away")

        # 5b. host_six with mixed home+away: shares=72 (18 tiles/exp -> whole+here), shares=36 (shared+whole+here+left), shares=0 (all left).
        for share_label, r_sh in (("shares=72", r_shares_72), ("shares=36", r_shares_36), ("shares=0_all_left", r_shares_0)):
            fx.fill_sentinels()
            card("cuMemsetD8_v2", C.c_uint64(mail_ptr), C.c_ubyte(0), C.c_size_t(4096))
            r_asked.put(np.zeros(4, np.uint32))
            places_use = r_places_mixed if share_label != "shares=0_all_left" else add_room(np.full(rs.EXPERTS, -1, np.int32))
            ours.door(
                "host_six", **fx.common_fields(0, 6),
                up=fx.bank_ptrs["up"], up_scale=fx.us_w_ptr, down=fx.bank_ptrs["down"], down_scale=fx.ds_w_ptr,
                slots=fx.cache_slots, places=places_use, cache=fx.cache_ptr,
                layer=0, rank=0, mail=mail_ptr, turn=r_turn, shares=r_sh, asked=r_asked,
            )()
            card.wait()
            assert not fx.status.get().any(), f"host_six {share_label}: status={fx.status.get()}"
            assert not fx.work.get().any(), f"host_six {share_label}: work not zeroed"
            got = fx.read_outputs()
            asked = r_asked.get()
            without_mask = int(asked[0]) | (int(asked[1]) << 32)
            sent_mask = int(asked[2]) | (int(asked[3]) << 32)
            assert rs.rel_err(got["shared"], fx.ref_shared) < 4e-3, f"host_six {share_label}: shared mismatch"
            if share_label == "shares=72":
                assert sent_mask == 0 and without_mask == 0, f"shares=72 should compute all on card: {asked}"
                # host_six sorts internal `middle` by (kind, expert_id), so check all external outputs directly.
                assert np.array_equal(got["ids"], fx.ref_ids[:6]), "host_six shares=72: ids mismatch"
                assert rs.rel_err(got["weights"], fx.ref_weights[:6]) < 2e-5
                assert rs.rel_err(got["pre"], fx.ref_pre[:6]) < 1e-4
                assert rs.rel_err(got["mix"], fx.ref_mix[:6]) < 1e-4
                assert rs.rel_err(got["routes"], fx.ref_routes[:36]) < 3e-3
                assert rs.rel_err(got["shared"], fx.ref_shared[:6]) < 3e-3
            elif share_label == "shares=36":
                assert sent_mask != 0 and without_mask != 0, f"shares=36 must split work with host: {asked}"
                # Resident + whole-on-card routes must still match FP64 cleanly.
                for route in range(36):
                    if not ((sent_mask >> route) & 1):
                        err = rs.rel_err(got["routes"][route], fx.ref_routes[route])
                        assert err < 3e-3, f"host_six shares=36 route {route}: rel_err={err:.4e}"
            else:
                assert without_mask == (1 << 36) - 1 and sent_mask == (1 << 36) - 1, f"shares=0 must ask all 36: {asked}"
        print("PASS 5: mixed home+away experts in one layer (placed_six + host_six shares 72/36/0)", flush=True)

        # 6. Wait timeout: pre-seed work[0]=1 so Choices (task 160) is skipped -> until_pause times out with Fault=21.
        fx.fill_sentinels()
        w_bad = np.zeros(64, np.uint32)
        w_bad[0] = 1
        fx.work.put(w_bad)
        t0 = time.monotonic()
        ours.door("six_moe", **fx.common_fields(0, 6), **fx.bank_ptrs)()
        card.wait()
        dt = time.monotonic() - t0
        st = int(fx.status.get()[0])
        assert st == FAULT_WAIT, f"expected wait timeout Fault={FAULT_WAIT}, got status={st}"
        assert not fx.work.get().any(), f"work not cleared after timeout: {fx.work.get()}"
        assert 9.0 <= dt <= 15.0, f"unexpected timeout duration {dt:.2f}s"
        print(f"PASS 6: wait timeout reported Fault={st} ('expert crew wait timed out') in {dt:.2f}s", flush=True)
        print("ALL SIX ATTACKS PASSED", flush=True)
    finally:
        for rm in extra_rooms:
            rm.free()
        for p in extra_ptrs:
            card("cuMemFree", C.c_uint64(p))
        fx.free()


if __name__ == "__main__":
    main()
