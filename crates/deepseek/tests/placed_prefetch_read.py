# SPDX-License-Identifier: Apache-2.0
"""placed_prefetch_read.py LIB_DIR

Compares `experts.placed_read` and `experts.prefetch_read` in LIB_DIR against
sibling `../base/<ptx|sm>`:
- bit-exact `output` (and `places`, `history` on `prefetch_read`) at rows = 7, 1536, 4092
  covering both `Chunk=false` (< 1536) and `Chunk=true` (>= 1536) geometries, with a mix of
  resident cache slots and `-1` original-plane experts, plus `selected != NULL` on `prefetch_read`.
- planted scale-word fault: flipping one packed scale word in both the original `gate_scale`
  plane (`places[e] == -1`) and a resident `cache` slot (`places[e] >= 0`) changes `output`
  in both `placed_read` and `prefetch_read`.
"""
from __future__ import annotations

import ctypes as C
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import round_six as rs  # noqa: E402
from card import Card, Kind, Room  # noqa: E402

EXPERTS = rs.EXPERTS
H = rs.H
MID = rs.MID
TOP = rs.TOP
SLOTS = 64
QUARTER_BYTES = rs.QUARTER_BYTES  # 4,538,368 = Gate + GateScales + Down + DownScales
GATE_BYTES = 1152 * 2560
GATE_SCALES = 1152 * 8 * 8
DOWN_BYTES = 5120 * 288
DOWN_SCALES = 5120 * 8
assert GATE_BYTES + GATE_SCALES + DOWN_BYTES + DOWN_SCALES == QUARTER_BYTES


class PeerKind(Kind):
    """Load sibling baseline libhoneypot_experts.so using the same door structs."""

    def __init__(self, card: Card, folder: Path, peer: Kind) -> None:
        self.card, self.name, self.forms = card, peer.name, peer.forms
        self.lib = C.CDLL(str(folder / f"libhoneypot_{peer.name}.so"))
        self.why = getattr(self.lib, f"{peer.name}_why")
        self.why.restype = C.c_char_p
        self.said(getattr(self.lib, f"{peer.name}_open")(card.queue))


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: placed_prefetch_read.py LIB_DIR")
    lib_dir = Path(sys.argv[1]).resolve()
    old_dir = (lib_dir.parents[1] / "base" / lib_dir.name).resolve()

    t0 = time.monotonic()
    card = Card(0)
    print(f"GPU: {card.name} | old={old_dir} | new={lib_dir}", flush=True)
    new_k = Kind(card, lib_dir, "experts")
    old_k = PeerKind(card, old_dir, new_k)
    fx = rs.Fixture(card)
    rng = np.random.default_rng(20270107)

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
        up_list, us_w_list, dn_list, ds_w_list = [], [], [], []
        for uc, us, dc, ds in fx.raw_experts:
            up_p, us_p = rs.pack_native_panels(uc, us)
            dn_p, ds_p = rs.pack_native_panels(dc, ds)
            up_list.append(up_p)
            dn_list.append(dn_p)
            us_w_list.append(rs.pack_scale_words(us_p, 1152, 160))
            ds_w_list.append(rs.pack_scale_words(ds_p, 5120, 18))

        up_30 = np.ascontiguousarray(np.stack(up_list))
        dn_30 = np.ascontiguousarray(np.stack(dn_list))
        us_w_30 = np.ascontiguousarray(np.stack(us_w_list))
        ds_w_30 = np.ascontiguousarray(np.stack(ds_w_list))
        assert up_30[0].nbytes == GATE_BYTES and us_w_30[0].nbytes == GATE_SCALES
        assert dn_30[0].nbytes == DOWN_BYTES and ds_w_30[0].nbytes == DOWN_SCALES

        def tile_384(arr30: np.ndarray) -> int:
            one_e = arr30.nbytes // 30
            ptr = alloc_raw(EXPERTS * one_e)
            card("cuMemcpyHtoD", C.c_uint64(ptr), arr30.ctypes.data_as(C.c_void_p), C.c_size_t(arr30.nbytes))
            for k in range(1, 12):
                card("cuMemcpyDtoDAsync_v2", C.c_uint64(ptr + k * 30 * one_e), C.c_uint64(ptr), C.c_size_t(arr30.nbytes), card.queue)
            card("cuMemcpyDtoDAsync_v2", C.c_uint64(ptr + 360 * one_e), C.c_uint64(ptr), C.c_size_t(24 * one_e), card.queue)
            return ptr

        up_ptr = tile_384(up_30)
        dn_ptr = tile_384(dn_30)
        us_ptr = tile_384(us_w_30)
        ds_ptr = tile_384(ds_w_30)

        # Build an initial cache pool snapshot of SLOTS quarters in exact placed.cuh layout:
        # even experts 0, 2, ..., 2*(SLOTS-1) live in slots 0..SLOTS-1; all others are -1 (original planes).
        places_init = np.full(EXPERTS, -1, np.int32)
        history_init = np.zeros(EXPERTS, np.uint32)
        cache_init_ptr = alloc_raw(SLOTS * QUARTER_BYTES)
        cache_work_ptr = alloc_raw(SLOTS * QUARTER_BYTES)
        for s in range(SLOTS):
            e = 2 * s
            places_init[e] = s
            # Leave slots 0..15 cold so prefetch_read admits hot non-cached experts into them.
            history_init[e] = np.uint32(100 if s < 16 else 5_000_000)
            src_e = e % 30
            dst = cache_init_ptr + s * QUARTER_BYTES
            for arr, off in (
                (up_30[src_e], 0),
                (us_w_30[src_e], GATE_BYTES),
                (dn_30[src_e], GATE_BYTES + GATE_SCALES),
                (ds_w_30[src_e], GATE_BYTES + GATE_SCALES + DOWN_BYTES),
            ):
                card("cuMemcpyHtoD", C.c_uint64(dst + off), arr.ctypes.data_as(C.c_void_p), C.c_size_t(arr.nbytes))

        def reset_cache() -> None:
            card(
                "cuMemcpyDtoDAsync_v2",
                C.c_uint64(cache_work_ptr),
                C.c_uint64(cache_init_ptr),
                C.c_size_t(SLOTS * QUARTER_BYTES),
                card.queue,
            )

        max_rows = 4092
        x_host = (rng.standard_normal((max_rows, H)) * 0.6).astype(np.float16)
        # Mix resident even experts (0..126) and non-cached odd/high experts; ensure expert 0 (cached, slot 0)
        # and expert 1 (non-cached, -1) appear on row 0 for both correctness and planted-fault checks.
        ids_host = np.empty((max_rows, TOP), np.int32)
        for r in range(max_rows):
            if r == 0:
                ids_host[r] = [0, 1, 2, 3, 130, 257]
            else:
                base = (r * 7) % EXPERTS
                ids_host[r] = [(base + p * 53) % EXPERTS for p in range(TOP)]
        r_x = add_room(x_host)
        r_ids = add_room(ids_host)
        r_plan = add_room(np.zeros(1153 * 4, np.uint32))
        r_order = add_room(np.zeros(max_rows * TOP, np.uint16))
        r_mid = add_room(np.zeros((max_rows * TOP, MID), np.float16))
        r_out = add_room(np.zeros((max_rows * TOP, H), np.float16))
        r_places = add_room(places_init.copy())
        r_history = add_room(history_init.copy())

        selected_host = np.zeros(386, np.uint32)
        selected_host[3] = 1
        selected_host[257] = 1
        r_selected = add_room(selected_host)

        card.wait()
        print(f"Fixture built in {time.monotonic() - t0:.2f}s", flush=True)

        def run_placed(kind: Kind, rows: int, gate_scale_ptr: int = us_ptr, cache_ptr: int = cache_work_ptr) -> np.ndarray:
            fx.status.put(np.zeros(1, np.uint32))
            r_places.put(places_init)
            kind.door(
                "placed_read",
                status=fx.status, rows=rows, hidden=r_x, ids=r_ids,
                gate=up_ptr, gate_scale=gate_scale_ptr, down=dn_ptr, down_scale=ds_ptr,
                plan=r_plan, order=r_order, mid=r_mid, output=r_out,
                slots=SLOTS, places=r_places, cache=cache_ptr,
            )()
            card.wait()
            assert not fx.status.get().any(), f"placed_read r={rows} fault {fx.status.get()}"
            return r_out.get()[: rows * TOP].copy()

        def run_prefetch(
            kind: Kind,
            rows: int,
            use_selected: bool,
            gate_scale_ptr: int = us_ptr,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            fx.status.put(np.zeros(1, np.uint32))
            r_places.put(places_init)
            r_history.put(history_init)
            reset_cache()
            kind.door(
                "prefetch_read",
                status=fx.status, rows=rows, hidden=r_x, ids=r_ids,
                gate=up_ptr, gate_scale=gate_scale_ptr, down=dn_ptr, down_scale=ds_ptr,
                plan=r_plan, order=r_order, mid=r_mid, output=r_out,
                slots=SLOTS, places=r_places, cache=cache_work_ptr,
                history=r_history, selected=r_selected if use_selected else 0,
            )()
            card.wait()
            assert not fx.status.get().any(), f"prefetch_read r={rows} sel={use_selected} fault {fx.status.get()}"
            return r_out.get()[: rows * TOP].copy(), r_places.get().copy(), r_history.get().copy()

        # 1. placed_read: bit-exact old vs new at 7, 1536, 4092 rows.
        reset_cache()
        card.wait()
        for rows in (7, 1536, 4092):
            want = run_placed(old_k, rows)
            got = run_placed(new_k, rows)
            assert np.isfinite(got).all() and np.ptp(got) > 0.01
            rs.assert_same_bytes(f"placed_read r={rows} output", got, want)
        print("PASS  placed_read: BIT-EXACT old vs new at rows = 7, 1536, 4092", flush=True)

        # 2. prefetch_read: bit-exact old vs new at 7, 1536, 4092 rows (without and with selected).
        for use_sel in (False, True):
            for rows in (7, 1536, 4092):
                want_out, want_pl, want_hi = run_prefetch(old_k, rows, use_sel)
                got_out, got_pl, got_hi = run_prefetch(new_k, rows, use_sel)
                assert np.isfinite(got_out).all() and np.ptp(got_out) > 0.01
                rs.assert_same_bytes(f"prefetch_read r={rows} sel={use_sel} output", got_out, want_out)
                rs.assert_same_bytes(f"prefetch_read r={rows} sel={use_sel} places", got_pl, want_pl)
                rs.assert_same_bytes(f"prefetch_read r={rows} sel={use_sel} history", got_hi, want_hi)
                if use_sel:
                    # Route 3 of row 0 is expert 3 (selected=1) -> omitted must zero it.
                    assert not got_out[3].view(np.uint16).any(), f"prefetch_read r={rows} omitted route not zeroed"
        print("PASS  prefetch_read: BIT-EXACT old vs new at rows = 7, 1536, 4092 (selected=off & on)", flush=True)

        # 3. Planted fault: spoiled scale word in original plane (expert 1, places[1] == -1)
        #    AND inside a resident cache slot (expert 0, places[0] == 0) must both change output.
        reset_cache()
        card.wait()
        clean_placed = run_placed(new_k, 7)
        clean_prefetch, _, _ = run_prefetch(new_k, 7, False)

        corrupt_us = us_w_30.copy()
        corrupt_us[1].view(np.uint64)[0] ^= np.uint64(0x10)
        bad_us_ptr = tile_384(corrupt_us)
        card.wait()
        bad_placed_orig = run_placed(new_k, 7, gate_scale_ptr=bad_us_ptr)
        assert not np.array_equal(clean_placed[1].view(np.uint16), bad_placed_orig[1].view(np.uint16)), (
            "placed_read did not see spoiled scale word in original gate_scale (expert 1)"
        )
        bad_prefetch_orig, _, _ = run_prefetch(new_k, 7, False, gate_scale_ptr=bad_us_ptr)
        assert not np.array_equal(clean_prefetch[1].view(np.uint16), bad_prefetch_orig[1].view(np.uint16)), (
            "prefetch_read did not see spoiled scale word in original gate_scale (expert 1)"
        )

        # Spoil one scale word inside cache slot 0 (expert 0, route 0 of row 0).
        bad_slot_scale = us_w_30[0].copy()
        bad_slot_scale.view(np.uint64)[0] ^= np.uint64(0x10)
        reset_cache()
        card(
            "cuMemcpyHtoD",
            C.c_uint64(cache_work_ptr + GATE_BYTES),
            bad_slot_scale.ctypes.data_as(C.c_void_p),
            C.c_size_t(bad_slot_scale.nbytes),
        )
        card.wait()
        bad_placed_slot = run_placed(new_k, 7, cache_ptr=cache_work_ptr)
        assert not np.array_equal(clean_placed[0].view(np.uint16), bad_placed_slot[0].view(np.uint16)), (
            "placed_read did not see spoiled scale word in resident cache slot 0 (expert 0)"
        )

        # Also spoil cache_init_ptr slot 0 temporarily for prefetch_read.
        card(
            "cuMemcpyHtoD",
            C.c_uint64(cache_init_ptr + GATE_BYTES),
            bad_slot_scale.ctypes.data_as(C.c_void_p),
            C.c_size_t(bad_slot_scale.nbytes),
        )
        card.wait()
        bad_prefetch_slot, _, _ = run_prefetch(new_k, 7, False)
        assert not np.array_equal(clean_prefetch[0].view(np.uint16), bad_prefetch_slot[0].view(np.uint16)), (
            "prefetch_read did not see spoiled scale word in resident cache slot 0 (expert 0)"
        )
        print("PASS  planted faults: spoiled scale word seen in original plane & cache slot (placed_read + prefetch_read)", flush=True)
        print("ALL HELD", flush=True)
    finally:
        for rm in extra_rooms:
            rm.free()
        for p in extra_ptrs:
            card("cuMemFree", C.c_uint64(p))
        fx.free()


if __name__ == "__main__":
    main()
