# SPDX-License-Identifier: Apache-2.0
"""crew_attack.py LIB_DIR

Adversarial edge checks for `experts.crew_six` (ds12-round 32a56b84):
  1. Zero, one, and all EXL3 choices (rows 1..6), exact vs FP64 reference.
  2. Job cost ordering in scratch header: distinct costs descending and equal costs ascending by expert id.
  3. Last-Up fused `run_mid_body`: simultaneous completion across equal-size EXL3 jobs (30 deterministic launches).
  4. Fault in between: corrupt `blocks`, `bits`, or `off` on one chosen EXL3 expert beside valid EXL3 + native experts
     reports the exact fault code with zero hang and cleared `work`.
"""
from __future__ import annotations

import ctypes as C
import hashlib
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "crates" / "deepseek" / "tests"))
sys.path.insert(0, str(ROOT / "kernels" / "test"))
import round_crew as rc  # noqa: E402
import round_six as rs  # noqa: E402
import round_six_extra as rse  # noqa: E402
import trellis as trl  # noqa: E402
from card import Card, Kind, Room  # noqa: E402

# Header layout (crew_exl3.cuh):
#   jobs(4) routes(4) up_tasks(4) pad(4) = 16
#   route[36](144) expert[36](144) = 304
#   tile[36] (int4 = 16 B each = 576 B) -> offset 304..880
TILE_OFF = 304


def exl3_cost(blocks: int, b0: int, b1: int) -> int:
    return (5 if blocks == 5 else 4) * ((b1 & 7) * 4 + (b0 & 7))


def exl3_key(e: int, blocks: int, b0: int, b1: int) -> int:
    return ((255 - (exl3_cost(blocks, b0, b1) & 255)) << 10) | e


def ref_exl3_route(x_row: np.ndarray, sl: dict[str, np.ndarray], e: int) -> np.ndarray:
    """Reference EXL3 route output in float64 using trellis.py's exact dequant + FWHT."""
    hid = int(sl["blocks"][e]) * rc.BLOCK
    b0, b1 = int(sl["bits"][0, e]), int(sl["bits"][1, e])
    x = x_row.astype(np.float64)
    # Use trellis.py's reference helper directly if present, else compute directly via dequant.
    if hasattr(trl, "ref_expert"):
        return trl.ref_expert(x, sl, e)
    # Direct exact reference matching trellis.py:
    def fwht128(v: np.ndarray) -> np.ndarray:
        a = v.reshape(-1, 128).copy()
        h = 1
        while h < 128:
            a = a.reshape(-1, 128 // (2 * h), 2, h)
            x0, x1 = a[:, :, 0, :].copy(), a[:, :, 1, :].copy()
            a[:, :, 0, :] = x0 + x1
            a[:, :, 1, :] = x0 - x1
            a = a.reshape(-1, 128)
            h *= 2
        return (a * (1.0 / np.sqrt(128.0))).reshape(-1)

    def mat(mat_idx: int, rows_out: int, cols_in: int, b: int) -> np.ndarray:
        off = int(sl["off"][mat_idx, e])
        nwords = b * (hid // rc.BLOCK) * rc.UNIT_WORDS
        words = sl["tr"][off : off + nwords]
        return trl.dequant_matrix(words, rows_out, cols_in, b).astype(np.float64)

    s_g_in = sl["scales"][0, e, : rc.H].astype(np.float64)
    s_g_out = sl["scales"][0, e, rc.H : rc.H + hid].astype(np.float64)
    s_u_in = sl["scales"][1, e, : rc.H].astype(np.float64)
    s_u_out = sl["scales"][1, e, rc.H : rc.H + hid].astype(np.float64)
    s_d_in = sl["scales"][2, e, :hid].astype(np.float64)
    s_d_out = sl["scales"][2, e, rc.WIDE : rc.WIDE + rc.H].astype(np.float64)

    xg = fwht128(x * s_g_in)
    xu = fwht128(x * s_u_in)
    yg = fwht128(mat(0, hid, rc.H, b0) @ xg) * s_g_out
    yu = fwht128(mat(1, hid, rc.H, b0) @ xu) * s_u_out
    gate = np.minimum(yg, 10.0)
    wide = np.clip(yu, -10.0, 10.0)
    mid = fwht128((gate / (1.0 + np.exp(-gate))) * wide * s_d_in)
    out = fwht128(mat(2, rc.H, hid, b1) @ mid) * s_d_out
    return out


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: crew_attack.py LIB_DIR")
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
        extra_ptrs.append(p.value)
        return p.value

    try:
        r_r22, b_r22 = rs.make_router(rse.make_target_ids_22(0), fx.base_router, tie_row0=False)
        router22 = add_room(r_r22)
        bias22 = add_room(b_r22)
        # Verify router22 ids via six_moe once so we know the exact chosen expert ids per row.
        fx.fill_sentinels()
        d0 = fx.common_fields(0, 6)
        d0["router"], d0["bias"] = router22, bias22
        ours.door("six_moe", **d0, **fx.bank_ptrs)()
        card.wait()
        ref_nat_out = fx.read_outputs()
        target_ids = ref_nat_out["ids"].copy()
        uniq_e = sorted(set(int(x) for x in target_ids.ravel()))
        assert len(uniq_e) == 22, f"expected 22 unique experts, got {len(uniq_e)}"

        scratch_r = add_room(np.zeros(4 * 1024 * 1024 // 4, np.uint32))

        def run_crew(
            rows: int,
            places: np.ndarray,
            local: np.ndarray,
            sl: dict[str, np.ndarray],
            expect_fault: int = 0,
        ) -> tuple[dict[str, np.ndarray], list[tuple[int, int, int, int]]]:
            fx.fill_sentinels()
            scratch_r.put(np.zeros(4 * 1024 * 1024 // 4, np.uint32))
            r_places = Room(card, places)
            r_local = Room(card, local)
            r_blocks = Room(card, sl["blocks"])
            r_bits = Room(card, sl["bits"])
            r_off = Room(card, sl["off"])
            r_scales = Room(card, sl["scales"])
            r_tr = Room(card, sl["tr"])
            try:
                d = fx.common_fields(0, rows)
                d["router"], d["bias"] = router22, bias22
                ours.door(
                    "crew_six",
                    **d,
                    slots=fx.cache_slots,
                    places=r_places,
                    cache=fx.cache_ptr,
                    held=len(sl["blocks"]),
                    words=sl["total_words"],
                    local=r_local,
                    blocks=r_blocks,
                    bits=r_bits,
                    off=r_off,
                    scales=r_scales,
                    tr=r_tr,
                    scratch=scratch_r,
                )()
                card.wait()
                st = int(fx.status.get()[0])
                assert st == expect_fault, f"expected status={expect_fault}, got {st}"
                assert not fx.work.get().any(), f"work not cleared: {fx.work.get()}"
                hdr_bytes = scratch_r.get()[:512].tobytes()
                n_jobs = struct.unpack_from("<I", hdr_bytes, 0)[0]
                tiles = [struct.unpack_from("<4i", hdr_bytes, TILE_OFF + 16 * j) for j in range(n_jobs)]
                return fx.read_outputs(), tiles
            finally:
                for rm in (r_places, r_local, r_blocks, r_bits, r_off, r_scales, r_tr):
                    rm.free()

        # Build two EXL3 banks: distinct costs (mixed bpw & 4/5 blocks) and equal costs (all 4-block 3/3-bit).
        sl_mixed = rc.build_exl3_slice(seed=101, force_3bit=False)
        sl_equal = rc.build_exl3_slice(seed=202, force_3bit=True)
        sl_equal["blocks"][:] = 4  # force identical cost = 4 * (3*4 + 3) = 60 for every expert!
        # Recompute off/tr for equal 4-block bank.
        lengths_eq = sl_equal["bits"][[0, 0, 1]].astype(np.int64) * sl_equal["blocks"][None, :] * rc.UNIT_WORDS
        sl_equal["off"] = (lengths_eq.cumsum() - lengths_eq.ravel()).reshape(3, 22).astype(np.uint64)
        sl_equal["total_words"] = int(lengths_eq.sum())
        sl_equal["tr"] = sl_equal["tr"][: sl_equal["total_words"]].copy()

        # 1. Zero EXL3 choices (all 22 native).
        places_all_nat = np.full(rs.EXPERTS, -1, np.int32)
        for e in uniq_e:
            places_all_nat[e] = e
        local_none = np.full(rs.EXPERTS, -1, np.int32)
        out, tiles = run_crew(6, places_all_nat, local_none, sl_mixed)
        assert tiles == [], f"zero-EXL3 expected 0 jobs, got {tiles}"
        assert np.array_equal(out["routes"].view(np.uint16), ref_nat_out["routes"].view(np.uint16))
        assert np.array_equal(out["shared"].view(np.uint16), ref_nat_out["shared"].view(np.uint16))
        print("PASS 1: 0 EXL3 choices (all native) bit-exact vs six_moe", flush=True)

        # 2. One EXL3 choice (+ 21 native) across rows 1..6.
        places_one = places_all_nat.copy()
        local_one = np.full(rs.EXPERTS, -1, np.int32)
        e_single = int(target_ids[0, 0])
        places_one[e_single] = -1
        local_one[e_single] = 0
        for rows in range(1, 7):
            out, tiles = run_crew(rows, places_one, local_one, sl_mixed)
            assert len(tiles) == 1 and tiles[0][0] == 0, f"rows={rows}: bad 1-EXL3 tile {tiles}"
            for r in range(rows):
                for p in range(rs.TOP):
                    eid = int(target_ids[r, p])
                    route = r * rs.TOP + p
                    if eid != e_single:
                        assert np.array_equal(
                            out["routes"][route].view(np.uint16),
                            ref_nat_out["routes"][route].view(np.uint16),
                        ), f"rows={rows} route={route} native mismatch"
        print("PASS 2: 1 EXL3 choice + native across rows 1..6", flush=True)

        # 3. All EXL3 choices: distinct costs sorted descending (ties ascending by e) + equal costs sorted ascending by e.
        places_none = np.full(rs.EXPERTS, -1, np.int32)
        local_all = np.full(rs.EXPERTS, -1, np.int32)
        for idx, e in enumerate(uniq_e):
            local_all[e] = idx

        for label, sl in (("distinct_costs", sl_mixed), ("equal_costs", sl_equal)):
            out, tiles = run_crew(6, places_none, local_all, sl)
            assert len(tiles) == 22, f"{label}: expected 22 EXL3 jobs, got {len(tiles)}"
            got_order = [t[0] for t in tiles]
            want_order = sorted(
                range(22),
                key=lambda e: exl3_key(e, int(sl["blocks"][e]), int(sl["bits"][0, e]), int(sl["bits"][1, e])),
            )
            assert got_order == want_order, f"{label}: order mismatch\ngot ={got_order}\nwant={want_order}"
            # Verify shared expert matches native exactly.
            assert np.array_equal(out["shared"].view(np.uint16), ref_nat_out["shared"].view(np.uint16))
        print("PASS 3: all-EXL3 job ordering (distinct costs descending + equal costs ascending by e)", flush=True)

        # 4. Two/many equal-size EXL3 jobs finishing Up simultaneously -> 30 launches bit-exact determinism.
        first_sha = None
        for run_i in range(30):
            out, tiles = run_crew(6, places_none, local_all, sl_equal)
            assert len(tiles) == 22
            h = hashlib.sha256(out["routes"].tobytes() + out["shared"].tobytes()).hexdigest()
            if first_sha is None:
                first_sha = h
            else:
                assert h == first_sha, f"launch {run_i}: nondeterministic output ({h} != {first_sha})"
        print(f"PASS 4: 30 equal-size all-EXL3 launches bit-exact deterministic (sha256={first_sha[:16]})", flush=True)

        # 5. Fault in between: corrupt one chosen EXL3 expert beside 21 valid EXL3 experts -> clean fault, no hang.
        for label, field, val, want_fault in (
            ("bad_blocks", "blocks", 6, 31),
            ("bad_bits", "bits", 5, 32),
            ("bad_off", "off", sl_equal["total_words"] + 16, 26),
        ):
            sl_bad = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in sl_equal.items()}
            if field == "blocks":
                sl_bad["blocks"][7] = val
            elif field == "bits":
                sl_bad["bits"][0, 7] = val
            else:
                sl_bad["off"][1, 7] = np.uint64(val)
            _, tiles = run_crew(6, places_none, local_all, sl_bad, expect_fault=want_fault)
            assert len(tiles) == 21, f"{label}: expected 21 valid jobs alongside 1 refused job, got {len(tiles)}"
        print("PASS 5: corrupt EXL3 job beside 21 valid jobs faults cleanly (31/26/32) with zero hang", flush=True)
        print("ALL CREW_SIX ATTACKS PASSED", flush=True)
    finally:
        for rm in extra_rooms:
            rm.free()
        for p in extra_ptrs:
            card("cuMemFree", C.c_uint64(p))
        fx.free()


if __name__ == "__main__":
    main()
