# SPDX-License-Identifier: Apache-2.0
"""round_six_extra.py LIB_DIR [--times]

Additional self-contained checks and V100 alternating-lap benchmarks for DeepSeek six-row experts:
1. Realistic 6-row served overlap (`E=22` distinct experts/layer, matching `budget-w12.txt` ~171 us
   on 877 MHz V100) for `six_moe` and `placed_six`, vs worst-case `E=30`.
2. `experts.host_six` (all-resident, 1..6 rows, bit-for-bit == base + bells/asked check + 12 cold layers).
3. `experts.crew_six` (all-native resident, 1..6 rows, bit-for-bit == base + 12 cold layers).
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
import round_six as rs  # noqa: E402
from card import Card, Kind, Room  # noqa: E402


def make_target_ids_22(offset: int) -> np.ndarray:
    """6 rows x 6 picks = 36 routes spanning 22 distinct experts (realistic speculative-decode overlap)."""
    rows = [
        [0, 1, 2, 3, 4, 5],
        [4, 5, 6, 7, 8, 9],
        [7, 8, 9, 10, 11, 12],
        [10, 11, 12, 13, 14, 15],
        [13, 14, 15, 16, 17, 18],
        [16, 17, 18, 19, 20, 21],
    ]
    ids = np.array(rows, dtype=np.int32) + offset
    assert len(np.unique(ids)) == 22
    return ids


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: round_six_extra.py LIB_DIR [--times]")
    lib_dir = Path(sys.argv[1]).resolve()
    do_times = "--times" in sys.argv[2:]
    base_dir = (lib_dir.parents[1] / "base" / lib_dir.name).resolve()
    has_base = base_dir.is_dir() and base_dir != lib_dir

    t0 = time.monotonic()
    card = Card(0)
    print(f"GPU: {card.name} | lib={lib_dir} | base={'yes' if has_base else 'self'}", flush=True)
    ours = Kind(card, lib_dir, "experts")
    base = Kind(card, base_dir, "experts") if has_base else None
    fx = rs.Fixture(card)

    # Extra rooms for E=22 routers, host_six, and crew_six (all-native resident).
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
        routers22: list[Room] = []
        biases22: list[Room] = []
        for sl in range(12):
            r_bf16, b_f32 = rs.make_router(make_target_ids_22(sl * 30), fx.base_router, tie_row0=False)
            routers22.append(add_room(r_bf16))
            biases22.append(add_room(b_f32))

        # host_six mailbox (u32 [22020096] = 88 MB) and control rooms.
        mail_ptr = alloc_raw(22020096 * 4)
        r_turn = add_room(np.array([1], np.uint32))
        r_shares = add_room(np.full(12, 18, np.uint8))
        r_asked = add_room(np.zeros(4, np.uint32))

        # crew_six all-native EXL3 dummy rooms (local = -1 for all 384 experts -> 0 EXL3 jobs).
        r_local = add_room(np.full(rs.EXPERTS, -1, np.int32))
        r_blocks = add_room(np.array([4], np.int32))
        r_bits = add_room(np.full((2, 1), 2, np.int32))
        r_off = add_room(np.zeros((3, 1), np.uint64))
        r_scales = add_room(np.zeros((3, 1, 5760), np.float16))
        r_tr = add_room(np.zeros(16, np.uint32))
        r_scratch = add_room(np.zeros(2048 + 36 * 42240, np.uint8))
        card.wait()
        print(f"Fixture built in {time.monotonic() - t0:.2f}s", flush=True)

        def common(layer: int, rows: int, e22: bool) -> dict[str, object]:
            d = fx.common_fields(layer, rows)
            if e22:
                d["router"] = routers22[layer]
                d["bias"] = biases22[layer]
            return d

        def six_door(kind: Kind, layer: int, rows: int, e22: bool) -> Callable[[], None]:
            return kind.door("six_moe", **common(layer, rows, e22), **fx.bank_ptrs)

        def placed_door(kind: Kind, layer: int, rows: int, e22: bool) -> Callable[[], None]:
            return kind.door(
                "placed_six", **common(layer, rows, e22),
                up=fx.bank_ptrs["up"], up_scale=fx.us_w_ptr, down=fx.bank_ptrs["down"], down_scale=fx.ds_w_ptr,
                slots=fx.cache_slots, places=fx.places_all, cache=fx.cache_ptr, carried=fx.carried_ptr,
            )

        def host_door(kind: Kind, layer: int, rows: int, e22: bool) -> Callable[[], None]:
            return kind.door(
                "host_six", **common(layer, rows, e22),
                up=fx.bank_ptrs["up"], up_scale=fx.us_w_ptr, down=fx.bank_ptrs["down"], down_scale=fx.ds_w_ptr,
                slots=fx.cache_slots, places=fx.places_all, cache=fx.cache_ptr,
                layer=layer, rank=0, mail=mail_ptr, turn=r_turn, shares=r_shares, asked=r_asked,
            )

        def crew_door(kind: Kind, layer: int, rows: int, e22: bool) -> Callable[[], None]:
            return kind.door(
                "crew_six", **common(layer, rows, e22),
                slots=fx.cache_slots, places=fx.places_all, cache=fx.cache_ptr,
                held=1, words=16, local=r_local, blocks=r_blocks, bits=r_bits,
                off=r_off, scales=r_scales, tr=r_tr, scratch=r_scratch,
            )

        # Correctness: host_six and crew_six rows 1..6 (E=30 layer 0 -> FP64 + bit-for-bit == base),
        # plus E=22 layer 0 bit-for-bit == base across all 4 doors.
        for name, mk in (("host_six", host_door), ("crew_six", crew_door)):
            for rows in (6, 3, 1):
                fx.fill_sentinels()
                mk(ours, 0, rows, False)()
                card.wait()
                assert not fx.status.get().any(), f"{name} rows={rows}: fault {fx.status.get()}"
                assert not fx.work.get().any(), f"{name} rows={rows}: work not zeroed"
                got = fx.read_outputs()
                rs.check_against_f64(fx, got, rows, f"{name} rows={rows}")
                if name == "host_six":
                    assert not r_asked.get().any(), f"host_six resident should ask nothing: {r_asked.get()}"
                if base is not None:
                    fx.fill_sentinels()
                    mk(base, 0, rows, False)()
                    card.wait()
                    want = fx.read_outputs()
                    for k in want:
                        rs.assert_same_bytes(f"{name} rows={rows} {k}", got[k], want[k])

        for name, mk in (("six_moe", six_door), ("placed_six", placed_door), ("host_six", host_door), ("crew_six", crew_door)):
            fx.fill_sentinels()
            mk(ours, 0, 6, True)()
            card.wait()
            assert not fx.status.get().any() and not fx.work.get().any()
            got = fx.read_outputs()
            assert np.array_equal(got["ids"], make_target_ids_22(0)), f"{name} E=22 ids mismatch"
            if base is not None:
                fx.fill_sentinels()
                mk(base, 0, 6, True)()
                card.wait()
                want = fx.read_outputs()
                for k in want:
                    rs.assert_same_bytes(f"{name} E=22 {k}", got[k], want[k])

        print(
            "PASS  E=22 + host_six + crew_six: FP64 exact, zero faults, zero asked on resident"
            + (", bit-for-bit == base" if base is not None else ""),
            flush=True,
        )

        if do_times:
            n_layers = 12
            cases = [
                ("six_moe E=22 rows=6 (12 cold layers)", six_door, True),
                ("placed_six E=22 rows=6 (12 cold layers)", placed_door, True),
                ("host_six E=22 rows=6 (12 cold layers)", host_door, True),
                ("host_six E=30 rows=6 (12 cold layers)", host_door, False),
                ("crew_six E=22 rows=6 (12 cold layers, all-native)", crew_door, True),
                ("crew_six E=30 rows=6 (12 cold layers, all-native)", crew_door, False),
            ]
            for label, mk, e22 in cases:
                new_calls = [mk(ours, sl, 6, e22) for sl in range(n_layers)]
                old_calls = [mk(base, sl, 6, e22) for sl in range(n_layers)] if base is not None else new_calls
                rs.time_pair(card, label, old_calls, new_calls if base is not None else None, n_layers)

        print("ALL HELD", flush=True)
    finally:
        for rm in extra_rooms:
            rm.free()
        for p in extra_ptrs:
            card("cuMemFree", C.c_uint64(p))
        fx.free()


if __name__ == "__main__":
    main()
