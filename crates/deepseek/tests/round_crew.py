# SPDX-License-Identifier: Apache-2.0
"""round_crew.py LIB_DIR [--times]

Self-contained 12-cold-layer correctness check and V100 alternating-lap benchmark for
`experts.crew_six` across all-native, realistic 8-card served mixes (from `notes/budget-x8.txt`
and `exl3_placement.rs`), half-native/half-EXL3, and all-EXL3 (covering all 5 legal width pairs
and both 4- and 5-block experts).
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
import trellis as trl  # noqa: E402
from card import Card, Kind, Room  # noqa: E402

H = 5120
BLOCK = 128
WIDE = 5 * BLOCK
SCALES = H + WIDE
UNIT_WORDS = H * BLOCK // 32


def build_exl3_slice(seed: int, force_3bit: bool = False) -> dict[str, np.ndarray]:
    """Build 22 unique EXL3 experts (~2.5 bpw realistic 8-card V-8 mix, or all 3/3-bit)."""
    rng = np.random.default_rng(seed)
    if force_3bit:
        pairs = [(3, 3)] * 22
    else:
        # Realistic 8-card mix (mean ~2.58 bpw) covering all 5 legal width pairs.
        pairs = (
            [(2, 2)] * 7
            + [(2, 3)] * 6
            + [(3, 3)] * 7
            + [(3, 4)] * 1
            + [(4, 4)] * 1
        )
    n = len(pairs)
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


def make_mix_tables(n_nat_per_slice: int, n_layers: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """Build `[384]` places (native slot or -1) and local (EXL3 slot or -1) spread evenly across 0..21."""
    n_exl = 22 - n_nat_per_slice
    places = np.full(rs.EXPERTS, -1, np.int32)
    local = np.full(rs.EXPERTS, -1, np.int32)
    for sl in range(n_layers):
        base_e = sl * 30
        for i in range(22):
            e = base_e + i
            is_exl = ((i + 1) * n_exl) // 22 > (i * n_exl) // 22
            if is_exl:
                local[e] = sl * 22 + i  # cold EXL3 slot in tiled bank
            else:
                places[e] = e  # resident native slot in fx.cache_ptr
    return places, local


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: round_crew.py LIB_DIR [--times]")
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
        extra_ptrs.append(p.value)
        return p.value

    try:
        n_layers = 12
        routers22: list[Room] = []
        biases22: list[Room] = []
        for sl in range(n_layers):
            r_bf16, b_f32 = rs.make_router(rse.make_target_ids_22(sl * 30), fx.base_router, tie_row0=False)
            routers22.append(add_room(r_bf16))
            biases22.append(add_room(b_f32))

        # Tile 22 unique EXL3 experts x 12 cold HBM layers (264 held slots).
        sl_mix = build_exl3_slice(seed=20261231, force_3bit=False)
        sl_3b = build_exl3_slice(seed=20261232, force_3bit=True)

        def upload_tiled_exl3(sl: dict[str, np.ndarray]) -> dict[str, object]:
            n = len(sl["blocks"])
            held = n * n_layers
            per_words = int(sl["total_words"])
            total_words = per_words * n_layers
            blocks = np.tile(sl["blocks"], n_layers).astype(np.int32)
            bits = np.tile(sl["bits"], (1, n_layers)).astype(np.int32)
            off = np.empty((3, held), np.uint64)
            for k in range(n_layers):
                off[:, k * n : (k + 1) * n] = sl["off"] + np.uint64(k * per_words)
            scales = np.tile(sl["scales"], (1, n_layers, 1))
            tr_ptr = alloc_raw(total_words * 4)
            card("cuMemcpyHtoD", C.c_uint64(tr_ptr), sl["tr"].ctypes.data_as(C.c_void_p), C.c_size_t(sl["tr"].nbytes))
            for k in range(1, n_layers):
                card("cuMemcpyDtoDAsync_v2", C.c_uint64(tr_ptr + k * per_words * 4), C.c_uint64(tr_ptr), C.c_size_t(sl["tr"].nbytes), card.queue)
            return dict(
                held=held, words=total_words,
                blocks=add_room(blocks), bits=add_room(bits), off=add_room(off),
                scales=add_room(scales), tr=tr_ptr,
            )

        bank_mix = upload_tiled_exl3(sl_mix)
        bank_3b = upload_tiled_exl3(sl_3b)
        r_scratch = add_room(np.zeros(2048 + 36 * 42240, np.uint8))

        # Mix tables: all-native, served (15 nat + 7 EXL3), half (11+11), all-EXL3 (0+22).
        r_local_none = add_room(np.full(rs.EXPERTS, -1, np.int32))
        mix_tables: dict[str, tuple[Room, Room]] = {
            "all_native": (fx.places_all, r_local_none),
        }
        for name, n_nat in (("served_15_7", 15), ("half_11_11", 11), ("all_exl3_22", 0)):
            pl, lo = make_mix_tables(n_nat, n_layers)
            mix_tables[name] = (add_room(pl), add_room(lo))

        # FP64 reference for layer 0 EXL3 experts of served_15_7.
        served_lo = make_mix_tables(15, n_layers)[1]
        decoded_l0: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for eid in range(22):
            slot = int(served_lo[eid])
            if slot < 0:
                continue
            hid = int(sl_mix["blocks"][slot]) * BLOCK
            mats = []
            for j in range(3):
                inp, outp = (hid, H) if j == 2 else (H, hid)
                b = int(sl_mix["bits"][1 if j == 2 else 0, slot])
                st = int(sl_mix["off"][j, slot])
                ln = b * int(sl_mix["blocks"][slot]) * UNIT_WORDS
                out_off = WIDE if j == 2 else H
                mats.append(trl.decode_matrix_f64(sl_mix["tr"][st : st + ln], sl_mix["scales"][j, slot, :inp], sl_mix["scales"][j, slot, out_off : out_off + outp], b))
            decoded_l0[eid] = (mats[0], mats[1], mats[2])

        card.wait()
        print(f"Fixture built in {time.monotonic() - t0:.2f}s", flush=True)

        def crew_door(kind: Kind, layer: int, rows: int, mix_name: str, e22: bool = True, bank: dict[str, object] = bank_mix) -> Callable[[], None]:
            d = fx.common_fields(layer, rows)
            if e22:
                d["router"] = routers22[layer]
                d["bias"] = biases22[layer]
            places, local = mix_tables[mix_name]
            return kind.door(
                "crew_six", **d,
                slots=fx.cache_slots, places=places, cache=fx.cache_ptr,
                held=bank["held"], words=bank["words"], local=local,
                blocks=bank["blocks"], bits=bank["bits"], off=bank["off"],
                scales=bank["scales"], tr=bank["tr"], scratch=r_scratch,
            )

        # 1. Correctness: layer 0 across all mixes & rows 6, 3, 1 -> bit-for-bit == base + FP64 check on EXL3.
        x64 = fx.x_host.astype(np.float64)
        ids_22_0 = rse.make_target_ids_22(0)
        for mix_name, bank in (
            ("all_native", bank_mix),
            ("served_15_7", bank_mix),
            ("half_11_11", bank_mix),
            ("all_exl3_22", bank_mix),
            ("served_15_7", bank_3b),
        ):
            for rows in (6, 3, 1):
                fx.fill_sentinels()
                crew_door(ours, 0, rows, mix_name, e22=True, bank=bank)()
                card.wait()
                assert not fx.status.get().any(), f"{mix_name} rows={rows}: fault {fx.status.get()}"
                assert not fx.work.get().any(), f"{mix_name} rows={rows}: work not zeroed"
                got = fx.read_outputs()
                assert np.array_equal(got["ids"][:rows], ids_22_0[:rows]), f"{mix_name} rows={rows}: ids mismatch"
                # Check FP64 error on EXL3 routes (slots 15..21) for served_15_7 mix bank.
                if mix_name == "served_15_7" and bank is bank_mix and rows == 6:
                    worst_exl = 0.0
                    for r in range(rows):
                        for p in range(rs.TOP):
                            e = int(ids_22_0[r, p])
                            if e in decoded_l0:
                                wg, wu, wd = decoded_l0[e]
                                g = np.minimum(x64[r] @ wg, 10.0)
                                u = np.clip(x64[r] @ wu, -10.0, 10.0)
                                mid = (g / (1.0 + np.exp(-g))) * u
                                ref = mid @ wd
                                err = rs.rel_err(got["routes"][r * rs.TOP + p], ref)
                                worst_exl = max(worst_exl, err)
                    assert worst_exl < 0.003, f"EXL3 FP64 rel_err too high: {worst_exl}"
                if base is not None:
                    fx.fill_sentinels()
                    crew_door(base, 0, rows, mix_name, e22=True, bank=bank)()
                    card.wait()
                    want = fx.read_outputs()
                    for k in want:
                        rs.assert_same_bytes(f"{mix_name} rows={rows} {k}", got[k], want[k])

        print(
            "PASS  crew_six (all_native, served_15_7, half_11_11, all_exl3_22, 3bit_15_7) rows 1/3/6: "
            f"EXL3 FP64 err={worst_exl:.6f}, zero faults" + (", bit-for-bit == base" if base is not None else ""),
            flush=True,
        )

        if do_times:
            cases = [
                ("crew_six all_native E=22 rows=6 (12 cold layers)", "all_native", 6, True, bank_mix),
                ("crew_six all_native E=30 rows=6 (12 cold layers)", "all_native", 6, False, bank_mix),
                ("crew_six served 15nat+7exl E=22 rows=6 (12 cold layers)", "served_15_7", 6, True, bank_mix),
                ("crew_six half 11nat+11exl E=22 rows=6 (12 cold layers)", "half_11_11", 6, True, bank_mix),
                ("crew_six all_exl3 0nat+22exl E=22 rows=6 (12 cold layers)", "all_exl3_22", 6, True, bank_mix),
                ("crew_six 3bit 15nat+7exl E=22 rows=6 (12 cold layers)", "served_15_7", 6, True, bank_3b),
                ("crew_six served E=13 rows=3 (12 cold layers)", "served_15_7", 3, True, bank_mix),
            ]
            for label, mix_name, rows, e22, bank in cases:
                new_calls = [crew_door(ours, sl, rows, mix_name, e22=e22, bank=bank) for sl in range(n_layers)]
                old_calls = [crew_door(base, sl, rows, mix_name, e22=e22, bank=bank) for sl in range(n_layers)] if base is not None else new_calls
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
