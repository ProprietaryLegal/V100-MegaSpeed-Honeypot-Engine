# SPDX-License-Identifier: Apache-2.0
"""round_eight.py LIB_DIR [--times]

12-cold-layer correctness check (bit-exact vs `base8` and vs `six_moe` slices [0..6] and [2..8])
and V100 alternating-lap benchmark for `experts.eight_moe` (4 chats x 2 rows = 8 rows,
E = 28, 34, 40 distinct experts, plus 4-row and 1-row rounds).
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

ROWS8 = 8
ROUTES8 = ROWS8 * rs.TOP  # 48


def make_target_ids_8(base_e: int, distinct: int) -> np.ndarray:
    """Build [8, 6] target expert IDs with `distinct` unique experts in [base_e, base_e + distinct).

    Mimics 4 concurrent chats (2 rows each): rows within a chat share ~2 experts, cross-chat
    rows share hot experts (0..3) so a few experts have 3..6 rows and the rest have 1..2 rows.
    """
    assert 6 <= distinct <= 48
    ids = np.empty((ROWS8, rs.TOP), np.int32)
    # First assign unique experts across slots up to `distinct`, then fill repeats with hot IDs.
    # Place hot experts (high row counts) spread across low, mid, and high IDs to avoid artificial bias.
    nxt = 0
    hot = [0, 1, distinct // 2, distinct - 1]
    for r in range(ROWS8):
        picked: list[int] = []
        if r == 0:
            take_new = rs.TOP
        else:
            rem_rows = ROWS8 - r
            need_new = distinct - nxt
            take_new = min(rs.TOP, (need_new + rem_rows - 1) // rem_rows)
        for _ in range(take_new):
            if nxt < distinct:
                picked.append(nxt)
                nxt += 1
        # Fill remaining slots in this row with distinct experts already introduced (spread low/mid/high)
        cands = [e for e in (0, 1, nxt // 2, nxt - 1) if 0 <= e < nxt] + list(range(nxt))
        for cand in cands:
            if len(picked) >= rs.TOP:
                break
            if cand not in picked:
                picked.append(cand)
        ids[r] = [base_e + e for e in picked]
    assert len(set(ids.ravel().tolist())) == distinct, f"got {len(set(ids.ravel().tolist()))}, want {distinct}"
    return ids


def make_router_8(target_ids: np.ndarray, base_router: np.ndarray, tie_row0: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Build [384, 5120] bf16 router and [384] f32 bias selecting exact `target_ids` for rows 0..7."""
    w = base_router.copy()
    w[:, :512] = 0.0
    bias = np.full(rs.EXPERTS, -8.0, np.float32)
    for row in range(ROWS8):
        for rank in range(rs.TOP):
            e = int(target_ids[row, rank])
            w[e, row * 64 : (row + 1) * 64] = 0.25 - 0.03 * rank
            bias[e] = 0.0
    if tie_row0:
        e5 = int(target_ids[0, 5])
        cand = max(int(target_ids.max()) + 1, e5 + 1)
        assert cand < rs.EXPERTS
        w[cand] = w[e5]
        bias[cand] = bias[e5]
    bf16 = (w.view(np.uint32) >> 16).astype(np.uint16)
    return bf16, bias


def make_hidden_8(x6: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    x8 = np.empty((ROWS8, rs.H), np.float16)
    x8[:6] = x6
    x8[6:] = (rng.standard_normal((2, rs.H)) * 0.7).astype(np.float16)
    x8[:, :512] = np.float16(0.0)
    for r in range(ROWS8):
        x8[r, r * 64 : (r + 1) * 64] = np.float16(1.0)
    return x8


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: round_eight.py LIB_DIR [--times]")
    lib_dir = Path(sys.argv[1]).resolve()
    do_times = "--times" in sys.argv[2:]
    base_dir = (lib_dir.parents[1] / "base8" / lib_dir.name).resolve()
    has_base = base_dir.is_dir() and base_dir != lib_dir

    t0 = time.monotonic()
    card = Card(0)
    print(f"GPU: {card.name} | lib={lib_dir} | base8={'yes' if has_base else 'self'}", flush=True)
    ours = Kind(card, lib_dir, "experts")
    base = Kind(card, base_dir, "experts") if has_base else None
    fx = rs.Fixture(card)
    rng = np.random.default_rng(2026123103)

    extra_rooms: list[Room] = []

    def add_room(arr: np.ndarray) -> Room:
        r = Room(card, arr)
        extra_rooms.append(r)
        return r

    try:
        n_layers = 12
        # Build hidden8 and sums8
        x8 = make_hidden_8(fx.x_host, rng)
        r_x8 = add_room(x8)
        r_x6_lo = add_room(np.ascontiguousarray(x8[:6]))
        r_x6_hi = add_room(np.ascontiguousarray(x8[2:8]))

        sums8 = rng.uniform(-0.5, 0.5, size=(ROWS8, 80, 32)).astype(np.float32)
        sums8[:, :, 24] = rng.uniform(5.0, 20.0, size=(ROWS8, 80)).astype(np.float32)
        r_sums8 = add_room(sums8)
        r_sums6_lo = add_room(np.ascontiguousarray(sums8[:6]))
        r_sums6_hi = add_room(np.ascontiguousarray(sums8[2:8]))

        r_pre8 = add_room(np.zeros((ROWS8, 4), np.float32))
        r_mix8 = add_room(np.zeros((ROWS8, 20), np.float32))
        r_scores8 = add_room(np.zeros((5, ROWS8, rs.EXPERTS), np.float32))
        r_weights8 = add_room(np.zeros((ROWS8, rs.TOP), np.float32))
        r_ids8 = add_room(np.zeros((ROWS8, rs.TOP), np.int32))
        r_jobs8 = add_room(np.zeros((1 + ROUTES8, 4), np.uint32))
        r_work8 = add_room(np.zeros(64, np.uint32))
        r_middle8 = add_room(np.zeros((ROWS8 + ROUTES8, 2 * rs.MID), np.float16))
        r_routes8 = add_room(np.zeros((ROUTES8, rs.H), np.float16))
        r_shared8 = add_room(np.zeros((ROWS8, rs.H), np.float16))

        # Build cold-HBM routers for E=28, E=34, E=40 across 12 layers (disjoint expert ranges mod 384)
        # Note: fx.up_ptr has 384 experts (~1.74 GB total) — stride base_e by 32 mod (384 - 48) so every layer hits cold HBM!
        routers: dict[int, list[Room]] = {}
        biases: dict[int, list[Room]] = {}
        targets: dict[int, list[np.ndarray]] = {}
        for dist in (28, 34, 40):
            routers[dist], biases[dist], targets[dist] = [], [], []
            for sl in range(n_layers):
                base_e = (sl * 32) % (rs.EXPERTS - dist)
                tids = make_target_ids_8(base_e, dist)
                r_bf16, b_f32 = make_router_8(tids, fx.base_router, tie_row0=(sl == 0 and dist == 34))
                routers[dist].append(add_room(r_bf16))
                biases[dist].append(add_room(b_f32))
                targets[dist].append(tids)

        # All-same (6 distinct, 8 rows per expert) and all-distinct (48 distinct, 1 row per expert)
        tids_same = make_target_ids_8(10, 6)
        tids_max = make_target_ids_8(0, 48)
        r_same, b_same = make_router_8(tids_same, fx.base_router)
        r_max, b_max = make_router_8(tids_max, fx.base_router)
        rm_r_same, rm_b_same = add_room(r_same), add_room(b_same)
        rm_r_max, rm_b_max = add_room(r_max), add_room(b_max)

        card.wait()
        print(f"Fixture built in {time.monotonic() - t0:.2f}s", flush=True)

        def fill_sentinels_8() -> None:
            fx.status.put(np.zeros(1, np.uint32))
            r_work8.put(np.zeros(64, np.uint32))
            r_routes8.put(np.full((ROUTES8, rs.H), 0x7BFF, np.uint16).view(np.float16))
            r_shared8.put(np.full((ROWS8, rs.H), 0x7BFF, np.uint16).view(np.float16))
            r_ids8.put(np.full((ROWS8, rs.TOP), -7, np.int32))
            r_weights8.put(np.full((ROWS8, rs.TOP), -1.0, np.float32))
            r_pre8.put(np.full((ROWS8, 4), -1.0, np.float32))
            r_mix8.put(np.full((ROWS8, 20), -1.0, np.float32))

        def read_outputs_8() -> dict[str, np.ndarray]:
            return dict(
                ids=r_ids8.get(),
                weights=r_weights8.get(),
                routes=r_routes8.get(),
                shared=r_shared8.get(),
                pre=r_pre8.get(),
                mix=r_mix8.get(),
            )

        def eight_door(kind: Kind, rows: int, router: Room, bias: Room, x_room: Room = r_x8) -> Callable[[], None]:
            d = fx.common_fields(0, 6)
            return kind.door(
                "eight_moe",
                status=fx.status, rows=rows, hidden=x_room, router=router, bias=bias,
                sums=r_sums8, half=d["half"],
                up=fx.bank_ptrs["up"], up_scale=fx.bank_ptrs["up_scale"],
                down=fx.bank_ptrs["down"], down_scale=fx.bank_ptrs["down_scale"],
                codes0=d["codes0"], high0=d["high0"], scale0=d["scale0"],
                codes1=d["codes1"], high1=d["high1"], scale1=d["scale1"],
                low=d["low"], step=d["step"], top=d["top"],
                pre=r_pre8, mix=r_mix8, scores=r_scores8, weights=r_weights8, ids=r_ids8,
                jobs=r_jobs8, work=r_work8, middle=r_middle8, routes=r_routes8, shared=r_shared8,
            )

        def six_slice_door(kind: Kind, router: Room, bias: Room, x_room: Room, sums_room: Room) -> Callable[[], None]:
            d = fx.common_fields(0, 6)
            d["hidden"] = x_room
            d["sums"] = sums_room
            d["router"] = router
            d["bias"] = bias
            return kind.door("six_moe", **d, **fx.bank_ptrs)

        # 1. Bit-exactness vs six_moe on [0..6] and [2..8], plus vs base8 across rows 1, 4, 6, 7, 8 and E=6/28/34/40/48
        for name, router_r, bias_r, want_ids in (
            ("E=28", routers[28][0], biases[28][0], targets[28][0]),
            ("E=34(tie)", routers[34][0], biases[34][0], targets[34][0]),
            ("E=40", routers[40][0], biases[40][0], targets[40][0]),
            ("E=6(same)", rm_r_same, rm_b_same, tids_same),
            ("E=48(max)", rm_r_max, rm_b_max, tids_max),
        ):
            for rows in (8, 7, 6, 4, 1) if name == "E=34(tie)" else (8,):
                fill_sentinels_8()
                eight_door(ours, rows, router_r, bias_r)()
                card.wait()
                assert not fx.status.get().any(), f"{name} rows={rows}: fault {fx.status.get()}"
                assert not r_work8.get().any(), f"{name} rows={rows}: work not zeroed"
                got = read_outputs_8()
                assert np.array_equal(got["ids"][:rows], want_ids[:rows]), (
                    f"{name} rows={rows}: ids mismatch got={got['ids'][:rows]} want={want_ids[:rows]}"
                )
                # Check untouched rows kept sentinel 0x7bff
                if rows < ROWS8:
                    assert np.all(got["shared"][rows:].view(np.uint16) == 0x7BFF), f"{name} rows={rows}: shared sentinel overwritten"
                    assert np.all(got["routes"][rows * rs.TOP :].view(np.uint16) == 0x7BFF), f"{name} rows={rows}: routes sentinel overwritten"
                if base is not None:
                    fill_sentinels_8()
                    eight_door(base, rows, router_r, bias_r)()
                    card.wait()
                    want = read_outputs_8()
                    for k in want:
                        rs.assert_same_bytes(f"{name} rows={rows} {k}", got[k], want[k])
                # Cross-check rows=8 bit-exact against six_moe on [0..6] and [2..8]
                if rows == 8 and name in ("E=34(tie)", "E=48(max)"):
                    fx.fill_sentinels()
                    six_slice_door(ours, router_r, bias_r, r_x6_lo, r_sums6_lo)()
                    card.wait()
                    s_lo = fx.read_outputs()
                    rs.assert_same_bytes(f"{name} vs six_moe[0..6] ids", got["ids"][:6], s_lo["ids"])
                    rs.assert_same_bytes(f"{name} vs six_moe[0..6] weights", got["weights"][:6], s_lo["weights"])
                    rs.assert_same_bytes(f"{name} vs six_moe[0..6] shared", got["shared"][:6], s_lo["shared"])
                    rs.assert_same_bytes(f"{name} vs six_moe[0..6] routes", got["routes"][:36], s_lo["routes"])
                    fx.fill_sentinels()
                    six_slice_door(ours, router_r, bias_r, r_x6_hi, r_sums6_hi)()
                    card.wait()
                    s_hi = fx.read_outputs()
                    rs.assert_same_bytes(f"{name} vs six_moe[2..8] ids", got["ids"][2:8], s_hi["ids"])
                    rs.assert_same_bytes(f"{name} vs six_moe[2..8] weights", got["weights"][2:8], s_hi["weights"])
                    rs.assert_same_bytes(f"{name} vs six_moe[2..8] shared", got["shared"][2:8], s_hi["shared"])
                    rs.assert_same_bytes(f"{name} vs six_moe[2..8] routes", got["routes"][12:48], s_hi["routes"])

        print(
            "PASS  eight_moe (E=6/28/34/40/48, rows=1/4/6/7/8, tie-break, sentinels, bit-exact == six_moe[0..6],[2..8]"
            + (", bit-for-bit == base8)" if base is not None else ")"),
            flush=True,
        )

        if do_times:
            cases = [
                ("eight_moe E=28 rows=8 (12 cold layers)", 8, 28),
                ("eight_moe E=34 rows=8 (12 cold layers)", 8, 34),
                ("eight_moe E=40 rows=8 (12 cold layers)", 8, 40),
                ("eight_moe E=16 rows=4 (12 cold layers)", 4, 28),
                ("eight_moe E=6  rows=1 (12 cold layers)", 1, 28),
            ]
            for label, rows, dist in cases:
                new_calls = [eight_door(ours, rows, routers[dist][sl], biases[dist][sl]) for sl in range(n_layers)]
                old_calls = [eight_door(base, rows, routers[dist][sl], biases[dist][sl]) for sl in range(n_layers)] if base is not None else new_calls
                rs.time_pair(card, label, old_calls, new_calls if base is not None else None, n_layers)

        print("ALL HELD", flush=True)
    finally:
        for rm in extra_rooms:
            rm.free()
        fx.free()


if __name__ == "__main__":
    main()
