# SPDX-License-Identifier: Apache-2.0
"""Verify and time multi-chat 4-rank index search (eight_index_ask, eight_seek_mixed, eight_own/share,
eight_send, eight_best/wide, eight_short) against per-chat search_four launches.

PYTHONPATH=kernels/test python3 crates/deepseek/tests/round_eight_search.py BUILD_DIR [--times]
"""
from __future__ import annotations

from pathlib import Path
from statistics import median
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "kernels/test"))
from card import Card, Kind, Room


def make_cache(rng: np.random.Generator, capacity: int, constant: bool = False, wide_scales: bool = True) -> np.ndarray:
    """356-byte interleaved cache rows; last 68 bytes hold 128 FP4 index codes + 4 E8M0 scales."""
    if constant:
        raw = np.zeros((capacity, 356), dtype=np.uint8)
        raw[:, 288:352] = 0x22
        raw[:, 352:356] = 127
        return raw
    raw = rng.integers(0, 256, (capacity, 356), dtype=np.uint8)
    # wide_scales=True stresses the guarded scalar chained() fallback; False matches served E8M0 scale span (<= 4).
    lo, hi = (122, 133) if wide_scales else (125, 130)
    raw[:, 352:356] = rng.integers(lo, hi, (capacity, 4), dtype=np.uint8)
    return raw


def equal_bytes(label: str, got: np.ndarray, want: np.ndarray) -> None:
    assert got.shape == want.shape and got.dtype == want.dtype, (label, got.shape, want.shape)
    bad = np.flatnonzero(got.ravel().view(np.uint8) != want.ravel().view(np.uint8))
    assert not len(bad), f"{label}: {len(bad)} differing bytes starting at offset {int(bad[0])}"


def run_check(
    card: Card,
    attn: Kind,
    label: str,
    specs: list[tuple[int, int]],
    capacity: int,
    ratio: int,
    level: int,
    seed: int,
    constant_cache: bool = False,
    caches_host: list[np.ndarray] | None = None,
) -> None:
    """Simulate all 4 ranks on 1 GPU and compare multi-chat search vs per-chat search_four bit-for-bit.

    level: 0 = full (L2/8/14), 1 = layer 20 (share + short -> blocks), 2 = narrow (L24..36, fused remap).
    """
    rng = np.random.default_rng(seed)
    total_rows = sum(rc for rc, _ in specs)
    counts = tuple([rc for rc, _ in specs] + [0] * (4 - len(specs)))
    narrow = level == 2
    groups = min(capacity, 16384) if narrow else capacity
    pitch = (groups + 511) // 512 * 512

    low_h = rng.normal(0.0, 0.5, (total_rows, 1280)).astype(np.float16)
    hid_h = rng.normal(0.0, 0.5, (total_rows, 5120)).astype(np.float16)
    # 4 ranks each have distinct index query/weight matrices (4 x 8 heads = 32 heads total).
    mat_h = [rng.normal(0.0, 0.25, (1024, 1280)).astype(np.float16) for _ in range(4)]
    proj_h = [rng.normal(0.0, 0.25, (8, 5120)).astype(np.float16) for _ in range(4)]

    # For level 2 (narrow), synthesize valid layer-20 block shortlists per row.
    blocks_in_h = np.full((total_rows, 2048), -1, dtype=np.int32)
    if narrow:
        off = 0
        for rc, pos0 in specs:
            for r in range(rc):
                n_vis = min(capacity, pos0 + r + 1)
                nb = (n_vis + 7) // 8
                k = min(2048, nb)
                if nb <= 2048:
                    sel = np.arange(nb, dtype=np.int32)
                else:
                    sel = np.sort(rng.choice(nb - 1, size=k - 1, replace=False).astype(np.int32))
                    sel = np.append(sel, np.int32(nb - 1))
                blocks_in_h[off + r, :k] = sel
            off += rc

    rooms: list[Room] = []
    def put(a: np.ndarray) -> Room:
        r = Room(card, a)
        rooms.append(r)
        return r

    try:
        mats = [put(m) for m in mat_h]
        projs = [put(p) for p in proj_h]
        low_all = put(low_h)
        hid_all = put(hid_h)
        status = put(np.zeros(1, dtype=np.uint32))
        caches = [None] * 4
        metas = [None] * 4
        for ci, (rc, pos0) in enumerate(specs):
            c_h = caches_host[ci] if caches_host is not None else make_cache(rng, capacity, constant=constant_cache)
            caches[ci] = put(c_h)
            m_arr = np.zeros(8, dtype=np.int32)
            m_arr[1] = pos0
            metas[ci] = put(m_arr)

        # ---- Reference: per-chat 4-rank search_four ----
        exp_chosen = np.zeros((total_rows, 512), dtype=np.int32)
        exp_blocks = np.zeros((total_rows, 2048), dtype=np.int32)
        box6 = [put(np.full((6, pitch), 0xFFFF, dtype=np.uint16)) for _ in range(4)]
        mail6 = [put(np.zeros(196704, dtype=np.uint8)) for _ in range(4)]
        tbl6 = [put(np.zeros((6, pitch // 4), dtype=np.uint16)) for _ in range(4)] if level == 1 else None
        p6 = [put(np.zeros(6, dtype=np.uint64)) for _ in range(4)]
        v6 = [put(np.zeros(6, dtype=np.uint8)) for _ in range(4)]
        a6 = [put(np.zeros((6, 64), dtype=np.float32)) for _ in range(4)]
        st6 = [put(np.zeros(4, dtype=np.uint64)) for _ in range(4)]
        q6 = [put(np.zeros((6, 8, 128), dtype=np.float16)) for _ in range(4)]
        w6 = [put(np.zeros((6, 8), dtype=np.float16)) for _ in range(4)]
        cnt6 = [put(np.zeros(12294, dtype=np.int32)) for _ in range(4)]
        sum6 = [put(np.zeros((6, pitch // 4), dtype=np.uint16)) for _ in range(4)]

        off = 0
        for ci, (rc, pos0) in enumerate(specs):
            low_c = put(low_h[off : off + rc].copy())
            hid_c = put(hid_h[off : off + rc].copy())
            blk_c = put(np.pad(blocks_in_h[off : off + rc], ((0, 6 - rc), (0, 0)), constant_values=-1)) if narrow else None
            # Rank 0..3: clock + ask + seek_mixed
            for rk in range(4):
                attn.door("latent_index_clock", rows=rc, narrow=narrow, meta=metas[ci],
                          positions=p6[rk], valid=v6[rk], angles=a6[rk], stats=st6[rk], query=q6[rk], weights=w6[rk])()
                attn.door("latent_ask", rows=rc, low=low_c, matrix=mats[rk], angles=a6[rk],
                          hidden=hid_c, project=projs[rk], query=q6[rk], weights=w6[rk])()
                attn.door("latent_seek_mixed", status=status, rank=rk, groups=groups, ratio=ratio,
                          positions=p6[rk], valid=v6[rk], query=q6[rk], weights=w6[rk], capacity=capacity,
                          cache=caches[ci], blocks=blk_c, box0=box6[0], box1=box6[1], box2=box6[2], box3=box6[3],
                          stats=st6[rk], counts=cnt6[rk])()
            card.wait()
            # Rank 0..3: own/share + send
            for rk in range(4):
                if level == 1:
                    attn.door("latent_share", status=status, rank=rk, groups=groups, ratio=ratio,
                              positions=p6[rk], valid=v6[rk], inbox=box6[rk], counts=cnt6[rk], sums=sum6[rk],
                              table0=tbl6[0], table1=tbl6[1], table2=tbl6[2], table3=tbl6[3])()
                else:
                    attn.door("latent_own", status=status, rank=rk, groups=groups, ratio=ratio,
                              positions=p6[rk], valid=v6[rk], inbox=box6[rk], counts=cnt6[rk], sums=sum6[rk])()
                attn.door("latent_send", rank=rk, groups=groups, ratio=ratio, told=(level == 1),
                          positions=p6[rk], valid=v6[rk], sums=sum6[rk], counts=cnt6[rk],
                          mail0=mail6[0], mail1=mail6[1], mail2=mail6[2], mail3=mail6[3])()
            card.wait()
            # Rank 0..3: best/wide (+ short / remap); verify all 4 ranks agree on rank 0's output.
            ch_rk0 = None
            blk_rk0 = None
            for rk in range(4):
                ch_out = put(np.full((6, 512), -9, dtype=np.int32))
                best_door = "latent_best" if groups <= 524800 else "latent_wide"
                attn.door(best_door, status=status, groups=groups, ratio=ratio,
                          positions=p6[rk], valid=v6[rk], mail=mail6[rk], chosen=ch_out)()
                if narrow:
                    attn.door("latent_remap", rows=rc, blocks=put(blocks_in_h[off : off + rc].copy()),
                              chosen=ch_out)()
                if level == 1:
                    b_out = put(np.full((rc, 2048), -9, dtype=np.int32))
                    attn.door("latent_short", rows=rc, groups=groups, positions=p6[rk], valid=v6[rk],
                              fours=tbl6[rk], blocks=b_out)()
                card.wait()
                np.testing.assert_array_equal(status.get(), [0])
                if rk == 0:
                    ch_rk0 = ch_out.get()[:rc].copy()
                    if level == 1:
                        blk_rk0 = b_out.get().copy()
                else:
                    equal_bytes(f"{label} ref rank {rk} chosen", ch_out.get()[:rc], ch_rk0)
            exp_chosen[off : off + rc] = ch_rk0
            if level == 1:
                exp_blocks[off : off + rc] = blk_rk0
            off += rc

        # ---- New: single-launch-per-stage 8-row multi-chat 4-rank search ----
        box8 = [put(np.full((8, pitch), 0xFFFF, dtype=np.uint16)) for _ in range(4)]
        mail8 = [put(np.zeros(262272, dtype=np.uint8)) for _ in range(4)]
        tbl8 = [put(np.zeros((8, pitch // 4), dtype=np.uint16)) for _ in range(4)] if level == 1 else None
        p8 = [put(np.zeros(8, dtype=np.uint64)) for _ in range(4)]
        v8 = [put(np.zeros(8, dtype=np.uint8)) for _ in range(4)]
        st8 = [put(np.zeros(4, dtype=np.uint64)) for _ in range(4)]
        q8 = [put(np.zeros((8, 8, 128), dtype=np.float16)) for _ in range(4)]
        w8 = [put(np.zeros((8, 8), dtype=np.float16)) for _ in range(4)]
        cnt8 = [put(np.zeros(16392, dtype=np.int32)) for _ in range(4)]
        sum8 = [put(np.zeros((8, pitch // 4), dtype=np.uint16)) for _ in range(4)]
        blk_in8 = put(blocks_in_h.copy()) if narrow else None

        for rk in range(4):
            attn.door("eight_index_ask", rows=total_rows, counts=counts, narrow=narrow,
                      meta0=metas[0], meta1=metas[1], meta2=metas[2], meta3=metas[3],
                      low=low_all, matrix=mats[rk], hidden=hid_all, project=projs[rk],
                      positions=p8[rk], valid=v8[rk], stats=st8[rk], query=q8[rk], weights=w8[rk])()
            attn.door("eight_seek_mixed", status=status, rank=rk, rows=total_rows, counts_chat=counts,
                      groups=groups, ratio=ratio, positions=p8[rk], valid=v8[rk], query=q8[rk], weights=w8[rk],
                      capacity=capacity, cache0=caches[0], cache1=caches[1], cache2=caches[2], cache3=caches[3],
                      blocks=blk_in8, box0=box8[0], box1=box8[1], box2=box8[2], box3=box8[3],
                      stats=st8[rk], counts=cnt8[rk])()
        card.wait()
        for rk in range(4):
            attn.door("eight_contend", status=status, rank=rk, rows=total_rows, counts_chat=counts,
                      groups=groups, ratio=ratio, positions=p8[rk], valid=v8[rk],
                      inbox=box8[rk], counts=cnt8[rk], sums=sum8[rk],
                      table0=tbl8[0] if level == 1 else None,
                      table1=tbl8[1] if level == 1 else None,
                      table2=tbl8[2] if level == 1 else None,
                      table3=tbl8[3] if level == 1 else None,
                      mail0=mail8[0], mail1=mail8[1], mail2=mail8[2], mail3=mail8[3])()
        card.wait()
        for rk in range(4):
            ch_out = put(np.full((total_rows, 512), -9, dtype=np.int32))
            best_door = "eight_best" if groups <= 524800 else "eight_wide"
            attn.door(best_door, status=status, rows=total_rows, groups=groups, ratio=ratio,
                      positions=p8[rk], valid=v8[rk], blocks=blk_in8, mail=mail8[rk], chosen=ch_out)()
            if level == 1:
                b_out = put(np.full((total_rows, 2048), -9, dtype=np.int32))
                attn.door("eight_short", rows=total_rows, groups=groups, positions=p8[rk], valid=v8[rk],
                          fours=tbl8[rk], blocks=b_out)()
            card.wait()
            np.testing.assert_array_equal(status.get(), [0])
            equal_bytes(f"{label} rank {rk} chosen", ch_out.get(), exp_chosen)
            if level == 1:
                equal_bytes(f"{label} rank {rk} blocks", b_out.get(), exp_blocks)
            assert (box8[rk].get() == 0xFFFF).all(), f"{label}: box8[{rk}] not restored to Empty"
            assert not mail8[rk].get().any(), f"{label}: mail8[{rk}] not restored to 0"

        print(f"OK {label}: rows={total_rows} counts={counts} level={level} ratio={ratio} groups={groups}")
    finally:
        for r in rooms:
            r.free()


def check_faults(card: Card, attn: Kind) -> None:
    rng = np.random.default_rng(1234)
    capacity, groups, ratio = 4096, 4096, 1
    pitch = (groups + 511) // 512 * 512
    rooms: list[Room] = []
    def put(a: np.ndarray) -> Room:
        r = Room(card, a)
        rooms.append(r)
        return r

    try:
        status = put(np.zeros(1, dtype=np.uint32))
        p8 = put(np.array([2000, 2001, 1500, 1501, 0, 0, 0, 0], dtype=np.uint64))
        v8 = put(np.array([1, 1, 1, 1, 0, 0, 0, 0], dtype=np.uint8))
        q8 = put(rng.normal(0, 0.3, (8, 8, 128)).astype(np.float16))
        w8 = put(rng.uniform(0.1, 1.0, (8, 8)).astype(np.float16))
        c0 = put(make_cache(rng, capacity))
        c1 = put(make_cache(rng, capacity))
        box8 = [put(np.full((8, pitch), 0xFFFF, dtype=np.uint16)) for _ in range(4)]
        st8 = put(np.zeros(4, dtype=np.uint64))
        cnt8 = put(np.zeros(16392, dtype=np.int32))
        sum8 = put(np.zeros((8, pitch // 4), dtype=np.uint16))

        base_seek = dict(
            status=status, rank=0, rows=4, counts_chat=(2, 2, 0, 0), groups=groups, ratio=ratio,
            positions=p8, valid=v8, query=q8, weights=w8, capacity=capacity,
            cache0=c0, cache1=c1, cache2=None, cache3=None, blocks=None,
            box0=box8[0], box1=box8[1], box2=box8[2], box3=box8[3], stats=st8, counts=cnt8,
        )
        for bad in ({"counts_chat": (2, 1, 0, 0)}, {"counts_chat": (2, 0, 2, 0)}, {"cache1": None}):
            try:
                attn.door("eight_seek_mixed", **{**base_seek, **bad})()
                raise AssertionError(f"eight_seek_mixed accepted {bad}")
            except RuntimeError:
                pass

        base_own = dict(
            status=status, rank=0, rows=4, counts_chat=(2, 2, 0, 0), groups=groups, ratio=ratio,
            positions=p8, valid=v8, inbox=box8[0], counts=cnt8, sums=sum8,
        )
        try:
            attn.door("eight_own", **{**base_own, "counts_chat": (3, 2, 0, 0)})()
            raise AssertionError("eight_own accepted bad counts_chat")
        except RuntimeError:
            pass

        # Planted narrow fault: out-of-range block index -> status 13.
        bad_blk = np.zeros((4, 2048), dtype=np.int32)
        bad_blk[2, 5] = capacity // 8 + 10
        attn.door("eight_seek_mixed", **{**base_seek, "blocks": put(bad_blk)})()
        card.wait()
        np.testing.assert_array_equal(status.get(), [13])
        print("OK faults: all 5 search fault classes caught")
    finally:
        for r in rooms:
            r.free()


def bench_v100(card: Card, attn: Kind) -> None:
    """Alternating-lap timing on V100: 1 rank's seek + own/share + send + best(+remap) across 4 cold layers."""
    layers = 4
    rng = np.random.default_rng(2027)
    print(f"V100 cold-layer search timing: {layers} layers", flush=True)

    configs = [
        ("2chats_32k_16k_full", [(4, 32000), (4, 16000)], 32768, 1, 0),
        ("3chats_32k_16k_2k_full", [(3, 32000), (3, 16000), (2, 2000)], 32768, 1, 0),
        ("4chats_32k..2k_full", [(2, 32000), (2, 16000), (2, 4000), (2, 2000)], 32768, 1, 0),
        ("3chats_32k_16k_2k_L20", [(3, 32000), (3, 16000), (2, 2000)], 32768, 1, 1),
        ("3chats_narrow_L24", [(3, 32000), (3, 16000), (2, 2000)], 32768, 1, 2),
        ("2chats_skew_2k_500k", [(4, 2000), (4, 500000)], 500000, 1, 0),
    ]

    for label, specs, capacity, ratio, level in configs:
        narrow = level == 2
        groups = min(capacity, 16384) if narrow else capacity
        pitch = (groups + 511) // 512 * 512
        total_rows = sum(rc for rc, _ in specs)
        counts = tuple([rc for rc, _ in specs] + [0] * (4 - len(specs)))
        n_layers = 2 if capacity >= 500000 else layers

        rooms: list[Room] = []
        def put(a: np.ndarray) -> Room:
            r = Room(card, a)
            rooms.append(r)
            return r

        try:
            status = put(np.zeros(1, dtype=np.uint32))
            old_seek, new_seek = [], []
            old_all, new_all, new_contend = [], [], []

            for _ in range(n_layers):
                mat = put(rng.normal(0.0, 0.25, (1024, 1280)).astype(np.float16))
                proj = put(rng.normal(0.0, 0.25, (8, 5120)).astype(np.float16))
                low_h = rng.normal(0.0, 0.5, (total_rows, 1280)).astype(np.float16)
                hid_h = rng.normal(0.0, 0.5, (total_rows, 5120)).astype(np.float16)
                low_all = put(low_h)
                hid_all = put(hid_h)
                caches = [None] * 4
                metas = [None] * 4
                for ci, (rc, pos0) in enumerate(specs):
                    caches[ci] = put(make_cache(rng, capacity, wide_scales=False))
                    m_arr = np.zeros(8, dtype=np.int32)
                    m_arr[1] = pos0
                    metas[ci] = put(m_arr)

                blocks_h = np.zeros((total_rows, 2048), dtype=np.int32)
                if narrow:
                    off = 0
                    for rc, pos0 in specs:
                        nb = (min(capacity, pos0 + 1) + 7) // 8
                        sel = np.arange(min(2048, nb), dtype=np.int32)
                        for r in range(rc):
                            blocks_h[off + r, : len(sel)] = sel
                        off += rc

                # Single-rank timing of seek_mixed (with 4 local destination boxes) + full 4-rank-simulated round.
                # Note: to time own/send/best without hanging on peers, we pre-populate the 3 peer stripes of box[0]
                # with finite values on rank 0's own launch? No: even cleaner, run rank 0..3's seek -> rank 0's own ->
                # wait: timing 1 rank's seek_mixed + full 4-rank cycle / 4 gives the EXACT per-card search time!
                # Better yet: run 4 ranks in sequence inside the timed call and divide by (4 * n_layers) = exact 1-card time
                # of the entire search (ask + seek + own/share + send + best/remap + short) with real data & real mailbox clears!
                box6 = [put(np.full((6, pitch), 0xFFFF, dtype=np.uint16)) for _ in range(4)]
                mail6 = [put(np.zeros(196704, dtype=np.uint8)) for _ in range(4)]
                tbl6 = [put(np.zeros((6, pitch // 4), dtype=np.uint16)) for _ in range(4)] if level == 1 else None
                p6 = put(np.zeros(6, dtype=np.uint64))
                v6 = put(np.zeros(6, dtype=np.uint8))
                a6 = put(np.zeros((6, 64), dtype=np.float32))
                st6 = put(np.zeros(4, dtype=np.uint64))
                q6 = put(np.zeros((6, 8, 128), dtype=np.float16))
                w6 = put(np.zeros((6, 8), dtype=np.float16))
                cnt6 = [put(np.zeros(12294, dtype=np.int32)) for _ in range(4)]
                sum6 = [put(np.zeros((6, pitch // 4), dtype=np.uint16)) for _ in range(4)]
                ch6 = put(np.zeros((6, 512), dtype=np.int32))
                b6_out = put(np.zeros((6, 2048), dtype=np.int32))

                off = 0
                for ci, (rc, pos0) in enumerate(specs):
                    low_c = put(low_h[off : off + rc].copy())
                    hid_c = put(hid_h[off : off + rc].copy())
                    blk_c = put(np.pad(blocks_h[off : off + rc], ((0, 6 - rc), (0, 0)))) if narrow else None
                    blk_r = put(blocks_h[off : off + rc].copy()) if narrow else None
                    # 1 rank's seek_mixed only (writes to box6[0..3], cleared later or overwritten fine since seek doesn't wait).
                    old_seek.append(
                        attn.door("latent_seek_mixed", status=status, rank=0, groups=groups, ratio=ratio,
                                  positions=p6, valid=v6, query=q6, weights=w6, capacity=capacity,
                                  cache=caches[ci], blocks=blk_c, box0=box6[0], box1=box6[1], box2=box6[2], box3=box6[3],
                                  stats=st6, counts=cnt6[0])
                    )
                    # Full 4-rank search cycle for this chat.
                    old_all.append(attn.door("latent_index_clock", rows=rc, narrow=narrow, meta=metas[ci],
                                             positions=p6, valid=v6, angles=a6, stats=st6, query=q6, weights=w6))
                    old_all.append(attn.door("latent_ask", rows=rc, low=low_c, matrix=mat, angles=a6,
                                             hidden=hid_c, project=proj, query=q6, weights=w6))
                    for rk in range(4):
                        old_all.append(attn.door("latent_seek_mixed", status=status, rank=rk, groups=groups, ratio=ratio,
                                                 positions=p6, valid=v6, query=q6, weights=w6, capacity=capacity,
                                                 cache=caches[ci], blocks=blk_c, box0=box6[0], box1=box6[1], box2=box6[2], box3=box6[3],
                                                 stats=st6, counts=cnt6[rk]))
                    for rk in range(4):
                        if level == 1:
                            old_all.append(attn.door("latent_share", status=status, rank=rk, groups=groups, ratio=ratio,
                                                     positions=p6, valid=v6, inbox=box6[rk], counts=cnt6[rk], sums=sum6[rk],
                                                     table0=tbl6[0], table1=tbl6[1], table2=tbl6[2], table3=tbl6[3]))
                        else:
                            old_all.append(attn.door("latent_own", status=status, rank=rk, groups=groups, ratio=ratio,
                                                     positions=p6, valid=v6, inbox=box6[rk], counts=cnt6[rk], sums=sum6[rk]))
                        old_all.append(attn.door("latent_send", rank=rk, groups=groups, ratio=ratio, told=(level == 1),
                                                 positions=p6, valid=v6, sums=sum6[rk], counts=cnt6[rk],
                                                 mail0=mail6[0], mail1=mail6[1], mail2=mail6[2], mail3=mail6[3]))
                    for rk in range(4):
                        old_all.append(attn.door("latent_best", status=status, groups=groups, ratio=ratio,
                                                 positions=p6, valid=v6, mail=mail6[rk], chosen=ch6))
                        if narrow:
                            old_all.append(attn.door("latent_remap", rows=rc, blocks=blk_r, chosen=ch6))
                        if level == 1:
                            old_all.append(attn.door("latent_short", rows=rc, groups=groups, positions=p6, valid=v6,
                                                     fours=tbl6[rk], blocks=b6_out))
                    off += rc

                box8 = [put(np.full((8, pitch), 0xFFFF, dtype=np.uint16)) for _ in range(4)]
                mail8 = [put(np.zeros(262272, dtype=np.uint8)) for _ in range(4)]
                tbl8 = [put(np.zeros((8, pitch // 4), dtype=np.uint16)) for _ in range(4)] if level == 1 else None
                p8 = put(np.zeros(8, dtype=np.uint64))
                v8 = put(np.zeros(8, dtype=np.uint8))
                st8 = put(np.zeros(4, dtype=np.uint64))
                q8 = put(np.zeros((8, 8, 128), dtype=np.float16))
                w8 = put(np.zeros((8, 8), dtype=np.float16))
                cnt8 = [put(np.zeros(16392, dtype=np.int32)) for _ in range(4)]
                sum8 = [put(np.zeros((8, pitch // 4), dtype=np.uint16)) for _ in range(4)]
                blk8 = put(blocks_h.copy()) if narrow else None
                ch8 = put(np.zeros((total_rows, 512), dtype=np.int32))
                b8_out = put(np.zeros((total_rows, 2048), dtype=np.int32))

                new_seek.append(
                    attn.door("eight_seek_mixed", status=status, rank=0, rows=total_rows, counts_chat=counts,
                              groups=groups, ratio=ratio, positions=p8, valid=v8, query=q8, weights=w8,
                              capacity=capacity, cache0=caches[0], cache1=caches[1], cache2=caches[2], cache3=caches[3],
                              blocks=blk8, box0=box8[0], box1=box8[1], box2=box8[2], box3=box8[3],
                              stats=st8, counts=cnt8[0])
                )
                new_all.append(attn.door("eight_index_ask", rows=total_rows, counts=counts, narrow=narrow,
                                         meta0=metas[0], meta1=metas[1], meta2=metas[2], meta3=metas[3],
                                         low=low_all, matrix=mat, hidden=hid_all, project=proj,
                                         positions=p8, valid=v8, stats=st8, query=q8, weights=w8))
                for rk in range(4):
                    new_all.append(attn.door("eight_seek_mixed", status=status, rank=rk, rows=total_rows, counts_chat=counts,
                                             groups=groups, ratio=ratio, positions=p8, valid=v8, query=q8, weights=w8,
                                             capacity=capacity, cache0=caches[0], cache1=caches[1], cache2=caches[2], cache3=caches[3],
                                             blocks=blk8, box0=box8[0], box1=box8[1], box2=box8[2], box3=box8[3],
                                             stats=st8, counts=cnt8[rk]))
                for rk in range(4):
                    if level == 1:
                        new_all.append(attn.door("eight_share", status=status, rank=rk, rows=total_rows, counts_chat=counts,
                                                 groups=groups, ratio=ratio, positions=p8, valid=v8,
                                                 inbox=box8[rk], counts=cnt8[rk], sums=sum8[rk],
                                                 table0=tbl8[0], table1=tbl8[1], table2=tbl8[2], table3=tbl8[3]))
                    else:
                        new_all.append(attn.door("eight_own", status=status, rank=rk, rows=total_rows, counts_chat=counts,
                                                 groups=groups, ratio=ratio, positions=p8, valid=v8,
                                                 inbox=box8[rk], counts=cnt8[rk], sums=sum8[rk]))
                    new_all.append(attn.door("eight_send", rank=rk, rows=total_rows, groups=groups, ratio=ratio, told=(level == 1),
                                             positions=p8, valid=v8, sums=sum8[rk], counts=cnt8[rk],
                                             mail0=mail8[0], mail1=mail8[1], mail2=mail8[2], mail3=mail8[3]))
                for rk in range(4):
                    new_all.append(attn.door("eight_best", status=status, rows=total_rows, groups=groups, ratio=ratio,
                                             positions=p8, valid=v8, blocks=blk8, mail=mail8[rk], chosen=ch8))
                    if level == 1:
                        new_all.append(attn.door("eight_short", rows=total_rows, groups=groups, positions=p8, valid=v8,
                                                 fours=tbl8[rk], blocks=b8_out))

                new_contend.append(attn.door("eight_index_ask", rows=total_rows, counts=counts, narrow=narrow,
                                             meta0=metas[0], meta1=metas[1], meta2=metas[2], meta3=metas[3],
                                             low=low_all, matrix=mat, hidden=hid_all, project=proj,
                                             positions=p8, valid=v8, stats=st8, query=q8, weights=w8))
                for rk in range(4):
                    new_contend.append(attn.door("eight_seek_mixed", status=status, rank=rk, rows=total_rows, counts_chat=counts,
                                                 groups=groups, ratio=ratio, positions=p8, valid=v8, query=q8, weights=w8,
                                                 capacity=capacity, cache0=caches[0], cache1=caches[1], cache2=caches[2], cache3=caches[3],
                                                 blocks=blk8, box0=box8[0], box1=box8[1], box2=box8[2], box3=box8[3],
                                                 stats=st8, counts=cnt8[rk]))
                for rk in range(4):
                    new_contend.append(attn.door("eight_contend", status=status, rank=rk, rows=total_rows, counts_chat=counts,
                                                 groups=groups, ratio=ratio, positions=p8, valid=v8,
                                                 inbox=box8[rk], counts=cnt8[rk], sums=sum8[rk],
                                                 table0=tbl8[0] if level == 1 else None,
                                                 table1=tbl8[1] if level == 1 else None,
                                                 table2=tbl8[2] if level == 1 else None,
                                                 table3=tbl8[3] if level == 1 else None,
                                                 mail0=mail8[0], mail1=mail8[1], mail2=mail8[2], mail3=mail8[3]))
                for rk in range(4):
                    new_contend.append(attn.door("eight_best", status=status, rows=total_rows, groups=groups, ratio=ratio,
                                                 positions=p8, valid=v8, blocks=blk8, mail=mail8[rk], chosen=ch8))
                    if level == 1:
                        new_contend.append(attn.door("eight_short", rows=total_rows, groups=groups, positions=p8, valid=v8,
                                                     fours=tbl8[rk], blocks=b8_out))

            def run_all(fns: list) -> None:
                for fn in fns:
                    fn()

            # Warm up full cycle (initializes p6/v6/q6/w6 and p8/v8/q8/w8 and verifies zero faults).
            run_all(old_all)
            run_all(new_all)
            run_all(new_contend)
            card.wait()
            np.testing.assert_array_equal(status.get(), [0])

            # Time full 4-rank-simulated search / 4: old vs eight(own+send) vs eight(contend).
            t_old, t_new, t_cnt = [], [], []
            for lap in range(7):
                order = ((old_all, t_old), (new_all, t_new), (new_contend, t_cnt)) if lap % 2 == 0 else ((new_contend, t_cnt), (new_all, t_new), (old_all, t_old))
                for fns, dst in order:
                    dst.append(card.microseconds(lambda f=fns: run_all(f), 3) / (4 * n_layers))
            mo, mn, mc = median(t_old), median(t_new), median(t_cnt)
            print(
                f"TIME search_1card {label:24s} old={mo:7.2f}  own+send={mn:7.2f}  contend={mc:7.2f} us/L  "
                f"vs_old={mo - mc:+6.2f} ({mo / mc:.2f}x)  vs_2step={mn - mc:+5.2f} us/L",
                flush=True,
            )
            np.testing.assert_array_equal(status.get(), [0])
        finally:
            for r in rooms:
                r.free()


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: round_eight_search.py BUILD_DIR [--times]")
    build = Path(sys.argv[1])
    times = "--times" in sys.argv[2:]
    card = Card(0)
    print(f"{card.name} {build}", flush=True)
    attn = Kind(card, build, "attention")

    # Diverse mixes across all 3 levels (full, L20 share+short, L24..36 narrow+remap), wide (>524800), ties, extreme skew.
    run_check(card, attn, "2chats_full_r2", [(4, 150), (4, 6000)], capacity=4096, ratio=2, level=0, seed=101)
    run_check(card, attn, "3chats_short_mid_long_r2", [(3, 80), (3, 2500), (2, 24000)], capacity=16384, ratio=2, level=0, seed=102)
    run_check(card, attn, "4chats_2222_L20", [(2, 30), (2, 600), (2, 5000), (2, 16000)], capacity=16384, ratio=1, level=1, seed=103)
    run_check(card, attn, "4chats_5111_narrow_L24", [(5, 16380), (1, 50), (1, 600), (1, 25000)], capacity=32768, ratio=1, level=2, seed=104)
    run_check(card, attn, "3chats_crowded_ties", [(3, 6000), (3, 6000), (2, 6000)], capacity=8192, ratio=1, level=0, seed=105, constant_cache=True)
    run_check(card, attn, "2chats_short_pad_L20", [(2, 1200), (3, 9000)], capacity=10000, ratio=1, level=1, seed=106)
    run_check(card, attn, "1chat_1row_narrow", [(1, 20000)], capacity=24000, ratio=1, level=2, seed=107)

    # Extreme skew: 2,000-word chat beside a 500,000-word chat!
    rng_big = np.random.default_rng(202)
    c_a = make_cache(rng_big, 500000)
    c_b = make_cache(rng_big, 500000)
    run_check(card, attn, "2chats_skew_2k_vs_500k", [(3, 2000), (5, 499990)], capacity=500000, ratio=1, level=0, seed=203, caches_host=[c_a, c_b])
    del c_a, c_b

    # Wide path (> 524,800 groups -> eight_wide + eight_share + eight_short)!
    c_w0 = make_cache(rng_big, 530000)
    c_w1 = make_cache(rng_big, 530000)
    run_check(card, attn, "2chats_wide_530k_L20", [(2, 1000), (2, 529990)], capacity=530000, ratio=1, level=1, seed=204, caches_host=[c_w0, c_w1])
    del c_w0, c_w1

    check_faults(card, attn)

    if times:
        if "V100" not in card.name:
            raise SystemExit("--times requires a V100")
        bench_v100(card, attn)
    print("ALL PASS", flush=True)


if __name__ == "__main__":
    main()
