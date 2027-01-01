# SPDX-License-Identifier: Apache-2.0
"""round_host_miss.py LIB_DIR [--times]

Exhaustive bit-for-bit verification of `experts.host_six` against `base` across all four
host-expert route kinds (`Shared`, `Whole`, `Here`, `Left`), ranks 0 and 2, rows 1/3/6,
mailbox words (`Asks`, `Log`, `Bells`, `Here`, `Input`, `asked`), and `BadPlacement` fault.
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
import round_six_extra as rse  # noqa: E402
from card import Card, Kind, Room  # noqa: E402

HERE_OFF = 4
INPUT_OFF = 32 + 4092 * 12
OUTPUT_OFF = INPUT_OFF + 4092 * 2560
LOG_OFF = OUTPUT_OFF + 4092 * 2560
ASKS_OFF = LOG_OFF + 4 * 40 * 36 + 4 * 2 * 40 * 384
BELLS_OFF = ASKS_OFF + 80
MAIL_WORDS = 22020096


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: round_host_miss.py LIB_DIR [--times]")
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

    def read_u32(ptr: int, word_off: int, count: int) -> np.ndarray:
        out = np.empty(count, np.uint32)
        card("cuMemcpyDtoH_v2", out.ctypes.data_as(C.c_void_p), C.c_uint64(ptr + word_off * 4), C.c_size_t(count * 4))
        return out

    def zero_u32(ptr: int, word_off: int, count: int) -> None:
        card("cuMemsetD32_v2", C.c_uint64(ptr + word_off * 4), C.c_uint32(0), C.c_size_t(count * 4))

    try:
        n_layers = 12
        routers22, biases22 = [], []
        for sl in range(n_layers):
            r_bf16, b_f32 = rs.make_router(rse.make_target_ids_22(sl * 30), fx.base_router, tie_row0=(sl == 0))
            routers22.append(add_room(r_bf16))
            biases22.append(add_room(b_f32))

        def make_places(miss_ids: list[int], bad: tuple[int, int] | None = None) -> Room:
            pl = np.arange(rs.EXPERTS, dtype=np.int32)
            for e in miss_ids:
                pl[e] = -1
            if bad is not None:
                pl[bad[0]] = bad[1]
            return add_room(pl)

        # Layer 0 E=22 picks experts 0..21:
        # 2 misses: 5 (2 rows) and 21 (1 row) -> tests Shared + Left/Whole
        r_pl_m2 = make_places([5, 21])
        # 5 misses: 4, 5, 10, 16, 21 -> with shares=18 exercises Whole + Shared + Left + Here together!
        r_pl_m5 = make_places([4, 5, 10, 16, 21])
        # 6 misses across all 12 layers for timing
        pl_m4_all = np.arange(rs.EXPERTS, dtype=np.int32)
        for sl in range(n_layers):
            for k in (4, 5, 19, 21):
                pl_m4_all[sl * 30 + k] = -1
        r_pl_m4_all = add_room(pl_m4_all)
        r_pl_bad_neg = make_places([], bad=(5, -2))
        r_pl_bad_hi = make_places([], bad=(5, fx.cache_slots))

        mail_ptr = alloc_raw(MAIL_WORDS * 4)
        r_turn = add_room(np.array([3], np.uint32))
        r_shares_mix = add_room(np.full(12, 18, np.uint8))
        r_shares_zero = add_room(np.full(12, 0, np.uint8))
        r_asked = add_room(np.zeros(4, np.uint32))
        card.wait()
        print(f"Fixture built in {time.monotonic() - t0:.2f}s", flush=True)

        def run_host(kind: Kind, sl: int, rows: int, places_r: Room, shares_r: Room, rank: int = 0) -> dict[str, np.ndarray]:
            fx.fill_sentinels()
            zero_u32(mail_ptr, HERE_OFF, 8)
            zero_u32(mail_ptr, BELLS_OFF, 8)
            zero_u32(mail_ptr, ASKS_OFF, 80)
            zero_u32(mail_ptr, LOG_OFF + (3 % 4 * 40 + sl) * 36, 36)
            r_asked.put(np.zeros(4, np.uint32))
            d = fx.common_fields(sl, rows)
            d["router"] = routers22[sl]
            d["bias"] = biases22[sl]
            kind.door(
                "host_six", **d,
                up=fx.bank_ptrs["up"], up_scale=fx.us_w_ptr, down=fx.bank_ptrs["down"], down_scale=fx.ds_w_ptr,
                slots=fx.cache_slots, places=places_r, cache=fx.cache_ptr,
                layer=sl, rank=rank, mail=mail_ptr, turn=r_turn, shares=shares_r, asked=r_asked,
            )()
            card.wait()
            out = fx.read_outputs()
            out["status"] = fx.status.get().copy()
            out["work"] = fx.work.get().copy()
            out["asked"] = r_asked.get().copy()
            out["asks"] = read_u32(mail_ptr, ASKS_OFF, 74)
            out["bells"] = read_u32(mail_ptr, BELLS_OFF, 4)
            out["here"] = read_u32(mail_ptr, HERE_OFF, 4)
            out["log"] = read_u32(mail_ptr, LOG_OFF + (3 % 4 * 40 + sl) * 36, 36)
            return out

        for label, places_r, shares_r, rank in (
            ("2-miss mix rank0", r_pl_m2, r_shares_mix, 0),
            ("5-miss all-kinds rank0", r_pl_m5, r_shares_mix, 0),
            ("5-miss all-left rank0", r_pl_m5, r_shares_zero, 0),
            ("5-miss all-kinds rank2", r_pl_m5, r_shares_mix, 2),
        ):
            for rows in (6, 3, 1):
                got = run_host(ours, 0, rows, places_r, shares_r, rank)
                assert not got["status"].any(), f"{label} r={rows}: fault {got['status']}"
                assert not got["work"].any(), f"{label} r={rows}: work not zeroed"
                if rows == 6 and "all-kinds" in label:
                    assert (got["asked"][0] | got["asked"][1]) != 0, f"{label}: expected some Left routes"
                    assert (got["asked"][2] | got["asked"][3]) != 0, f"{label}: expected some asked routes"
                if base is not None:
                    want = run_host(base, 0, rows, places_r, shares_r, rank)
                    for k in ("ids", "weights", "shared", "pre", "mix", "asked", "asks", "bells", "here", "log"):
                        rs.assert_same_bytes(f"{label} r={rows} {k}", got[k], want[k])
                    # Check routes for every route NOT left solely to the host (`without` bit == 0).
                    without = int(got["asked"][0]) | (int(got["asked"][1]) << 32)
                    for r_idx in range(rows * 6):
                        if not ((without >> r_idx) & 1):
                            rs.assert_same_bytes(
                                f"{label} r={rows} routes[{r_idx}]",
                                got["routes"][r_idx], want["routes"][r_idx],
                            )

        # Planted fault checks: BadPlacement = 26
        for label, bad_r in (("bad_neg", r_pl_bad_neg), ("bad_hi", r_pl_bad_hi)):
            got = run_host(ours, 0, 6, bad_r, r_shares_mix, 0)
            assert int(got["status"][0]) == 26, f"{label}: expected status 26, got {got['status']}"

        print("PASS  host_six misses (Whole/Shared/Here/Left, rank 0 & 2, rows 1/3/6, mailbox, BadPlacement=26)"
              + (", bit-for-bit == base" if base is not None else ""), flush=True)

        if do_times:
            def mk(kind: Kind, sl: int, pl: Room):
                d = fx.common_fields(sl, 6)
                d["router"] = routers22[sl]
                d["bias"] = biases22[sl]
                return kind.door(
                    "host_six", **d,
                    up=fx.bank_ptrs["up"], up_scale=fx.us_w_ptr, down=fx.bank_ptrs["down"], down_scale=fx.ds_w_ptr,
                    slots=fx.cache_slots, places=pl, cache=fx.cache_ptr,
                    layer=sl, rank=0, mail=mail_ptr, turn=r_turn, shares=r_shares_mix, asked=r_asked,
                )

            for label, pl in (
                ("host_six E=22 all-resident rows=6 (12 cold layers)", fx.places_all),
                ("host_six E=22 4-misses(Shared/Whole/Left) rows=6 (12 cold layers)", r_pl_m4_all),
            ):
                new_calls = [mk(ours, sl, pl) for sl in range(n_layers)]
                old_calls = [mk(base, sl, pl) for sl in range(n_layers)] if base is not None else new_calls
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
