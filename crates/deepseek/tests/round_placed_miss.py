# SPDX-License-Identifier: Apache-2.0
"""round_placed_miss.py LIB_DIR [--times]

12-cold-layer correctness check (bit-for-bit == base, including carried buffer on misses)
and V100 alternating-lap benchmark for:
- `six_moe`: E=22, E=22 skewed (3x6-row jobs at highest IDs), E=30 (6 rows)
- `placed_six`: E=22 all-resident, E=22 2-misses-last, E=22 4-misses-last (6 rows)
- `host_six`: E=22, E=30 all-resident (6 rows)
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
import round_six_extra as rse  # noqa: E402
from card import Card, Kind, Room  # noqa: E402


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: round_placed_miss.py LIB_DIR [--times]")
    lib_dir = Path(sys.argv[1]).resolve()
    do_times = "--times" in sys.argv[2:]
    base_dir = (lib_dir.parents[1] / "base8" / lib_dir.name).resolve()
    has_base = base_dir.is_dir() and base_dir != lib_dir

    t0 = time.monotonic()
    card = Card(0)
    print(f"GPU: {card.name} | lib={lib_dir} | base={'yes' if has_base else 'self'}", flush=True)
    ours = Kind(card, lib_dir, "experts")
    base = Kind(card, base_dir, "experts") if has_base else None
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
        card("cuMemsetD32_v2", C.c_uint64(p.value), C.c_uint32(0), C.c_size_t(nbytes // 4))
        extra_ptrs.append(p.value)
        return p.value

    try:
        n_layers = 12
        routers22, biases22 = [], []
        routers_skew, biases_skew = [], []
        for sl in range(n_layers):
            r_bf16, b_f32 = rs.make_router(rse.make_target_ids_22(sl * 30), fx.base_router, tie_row0=(sl == 0))
            routers22.append(add_room(r_bf16))
            biases22.append(add_room(b_f32))
            b = sl * 30
            skew = np.empty((6, 6), np.int32)
            for row in range(6):
                skew[row] = [b + row * 3, b + row * 3 + 1, b + row * 3 + 2, b + 19, b + 20, b + 21]
            rs_bf16, bs_f32 = rs.make_router(skew, fx.base_router, tie_row0=False)
            routers_skew.append(add_room(rs_bf16))
            biases_skew.append(add_room(bs_f32))

        def make_miss_places(n_miss: int) -> Room:
            pl = np.arange(rs.EXPERTS, dtype=np.int32)
            for sl in range(n_layers):
                b = sl * 30
                for k in range(n_miss):
                    pl[b + 21 - k] = -1
            return add_room(pl)

        r_places_m2 = make_miss_places(2)
        r_places_m4 = make_miss_places(4)

        mail_ptr = alloc_raw(22020096 * 4)
        r_turn = add_room(np.array([1], np.uint32))
        r_shares = add_room(np.full(12, 18, np.uint8))
        r_asked = add_room(np.zeros(4, np.uint32))
        card.wait()
        print(f"Fixture built in {time.monotonic() - t0:.2f}s", flush=True)

        def mk_six(kind: Kind, sl: int, rows: int, r_list=None, b_list=None) -> Callable[[], None]:
            d = fx.common_fields(sl, rows)
            if r_list is not None:
                d["router"] = r_list[sl]
                d["bias"] = b_list[sl]
            return kind.door("six_moe", **d, **fx.bank_ptrs)

        def mk_placed(kind: Kind, sl: int, rows: int, places_r: Room) -> Callable[[], None]:
            d = fx.common_fields(sl, rows)
            d["router"] = routers22[sl]
            d["bias"] = biases22[sl]
            return kind.door(
                "placed_six", **d,
                up=fx.bank_ptrs["up"], up_scale=fx.us_w_ptr, down=fx.bank_ptrs["down"], down_scale=fx.ds_w_ptr,
                slots=fx.cache_slots, places=places_r, cache=fx.cache_ptr, carried=fx.carried_ptr,
            )

        def mk_host(kind: Kind, sl: int, rows: int, e22: bool) -> Callable[[], None]:
            d = fx.common_fields(sl, rows)
            if e22:
                d["router"] = routers22[sl]
                d["bias"] = biases22[sl]
            return kind.door(
                "host_six", **d,
                up=fx.bank_ptrs["up"], up_scale=fx.us_w_ptr, down=fx.bank_ptrs["down"], down_scale=fx.ds_w_ptr,
                slots=fx.cache_slots, places=fx.places_all, cache=fx.cache_ptr,
                layer=sl, rank=0, mail=mail_ptr, turn=r_turn, shares=r_shares, asked=r_asked,
            )

        # Correctness across all variants & rows 1, 3, 6
        checks = [
            ("six_moe E=22", lambda k, r: mk_six(k, 0, r, routers22, biases22)),
            ("six_moe skewed", lambda k, r: mk_six(k, 0, r, routers_skew, biases_skew)),
            ("placed_six res", lambda k, r: mk_placed(k, 0, r, fx.places_all)),
            ("placed_six 2-miss", lambda k, r: mk_placed(k, 0, r, r_places_m2)),
            ("placed_six 4-miss", lambda k, r: mk_placed(k, 0, r, r_places_m4)),
            ("host_six E=22", lambda k, r: mk_host(k, 0, r, True)),
            ("host_six E=30", lambda k, r: mk_host(k, 0, r, False)),
        ]
        for label, fn in checks:
            for rows in (6, 3, 1):
                fx.fill_sentinels()
                fn(ours, rows)()
                card.wait()
                assert not fx.status.get().any(), f"{label} rows={rows}: fault {fx.status.get()}"
                assert not fx.work.get().any(), f"{label} rows={rows}: work not zeroed"
                got = fx.read_outputs()
                if base is not None:
                    fx.fill_sentinels()
                    fn(base, rows)()
                    card.wait()
                    want = fx.read_outputs()
                    for key in want:
                        rs.assert_same_bytes(f"{label} rows={rows} {key}", got[key], want[key])

        print(
            "PASS  six_moe(E=22/skewed), placed_six(res/2-miss/4-miss), host_six(E=22/30) rows 1/3/6: zero faults"
            + (", bit-for-bit == base" if base is not None else ""),
            flush=True,
        )

        if do_times:
            cases = [
                ("six_moe E=22 rows=6 (12 cold layers)", lambda k, sl: mk_six(k, sl, 6, routers22, biases22)),
                ("six_moe E=22 skewed(3x6r) rows=6 (12 cold layers)", lambda k, sl: mk_six(k, sl, 6, routers_skew, biases_skew)),
                ("six_moe E=30 rows=6 (12 cold layers)", lambda k, sl: mk_six(k, sl, 6)),
                ("placed_six E=22 all-resident rows=6 (12 cold layers)", lambda k, sl: mk_placed(k, sl, 6, fx.places_all)),
                ("placed_six E=22 2-misses-last rows=6 (12 cold layers)", lambda k, sl: mk_placed(k, sl, 6, r_places_m2)),
                ("placed_six E=22 4-misses-last rows=6 (12 cold layers)", lambda k, sl: mk_placed(k, sl, 6, r_places_m4)),
                ("host_six E=22 rows=6 (12 cold layers)", lambda k, sl: mk_host(k, sl, 6, True)),
                ("host_six E=30 rows=6 (12 cold layers)", lambda k, sl: mk_host(k, sl, 6, False)),
            ]
            for label, fn in cases:
                new_calls = [fn(ours, sl) for sl in range(n_layers)]
                old_calls = [fn(base, sl) for sl in range(n_layers)] if base is not None else new_calls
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
