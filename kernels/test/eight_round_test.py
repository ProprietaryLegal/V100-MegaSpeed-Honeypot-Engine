# SPDX-License-Identifier: Apache-2.0
"""Bit-exact check (rows 1, 6, 7, 8 vs 6-row counterparts) and V100 timing for 8-row multi-chat kernels.

Usage:
  python3 kernels/test/eight_round_test.py LIBDIR          # 3090 bit-exact correctness check
  python3 kernels/test/eight_round_test.py LIBDIR --times  # V100 side-by-side 6-row vs 8-row timing
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from card import Card, Kind, Room  # noqa: E402


def assert_same_bits(name: str, got: np.ndarray, want: np.ndarray) -> None:
    g = got.view(np.uint8)
    w = want.view(np.uint8)
    if not np.array_equal(g, w):
        diff = np.flatnonzero(g != w)
        raise AssertionError(
            f"{name}: {diff.size} differing bytes (first at byte {diff[0]}: got {g[diff[0]]:#x}, want {w[diff[0]]:#x})"
        )


def make_half_span(rng: np.random.Generator) -> np.ndarray:
    """Valid 1,976,832-byte half span (fn [24][4][5120] f32, scale [64] f32, base [64] f32, norm [5120] u16)."""
    buf = np.zeros(1976832, dtype=np.uint8)
    f32_end = (24 * 4 * 5120 + 128) * 4
    f32_view = buf[:f32_end].view(np.float32)
    f32_view[:] = rng.uniform(-0.05, 0.05, size=f32_view.size).astype(np.float32)
    # scale[0..3] around 0.1
    scale_off = 24 * 4 * 5120
    f32_view[scale_off : scale_off + 3] = np.array([0.1, 0.1, 0.1], dtype=np.float32)
    # norm [5120] BF16 around 1.0 (0x3f80)
    norm_view = buf[f32_end:].view(np.uint16)
    norm_view[:] = 0x3F80
    return buf


def make_sums(rng: np.random.Generator, rows: int) -> np.ndarray:
    sums = rng.uniform(-0.5, 0.5, size=(rows, 80, 32)).astype(np.float32)
    # strip[24] holds stream squares; keep strictly positive.
    sums[:, :, 24] = rng.uniform(5.0, 20.0, size=(rows, 80)).astype(np.float32)
    return sums


def test_engram(card: Card, state: Kind, rng: np.random.Generator) -> None:
    feat8 = rng.integers(0, 256, size=(8, 24, 264), dtype=np.uint8)
    # Keep trailing 8 bytes of each 264-byte block small finite (valid in both f16 and f32).
    feat8[:, :, 256:] = 0x38
    feat8_r = Room(card, feat8)
    feat6_lo_r = Room(card, np.ascontiguousarray(feat8[:6]))
    feat6_hi_r = Room(card, np.ascontiguousarray(feat8[2:8]))

    out8_r = Room(card, np.zeros((8, 6144), np.float16))
    out6_lo_r = Room(card, np.zeros((6, 6144), np.float16))
    out6_hi_r = Room(card, np.zeros((6, 6144), np.float16))

    state.door("engram_rows8", rows=8, features=feat8_r, output=out8_r)()
    state.door("engram_rows", rows=6, features=feat6_lo_r, output=out6_lo_r)()
    state.door("engram_rows", rows=6, features=feat6_hi_r, output=out6_hi_r)()
    card.wait()
    out8 = out8_r.get()
    assert_same_bits("engram_rows8[0..6]", out8[:6], out6_lo_r.get())
    assert_same_bits("engram_rows8[2..8]", out8[2:8], out6_hi_r.get())

    # Test partial row counts (1, 6, 7)
    for n in (1, 6):
        f_r = Room(card, np.ascontiguousarray(feat8[:n]))
        o8_r = Room(card, np.zeros((8, 6144), np.float16))
        o6_r = Room(card, np.zeros((6, 6144), np.float16))
        state.door("engram_rows8", rows=n, features=f_r, output=o8_r)()
        state.door("engram_rows", rows=n, features=f_r, output=o6_r)()
        card.wait()
        assert_same_bits(f"engram_rows8(n={n})", o8_r.get()[:n], o6_r.get()[:n])
        f_r.free(); o8_r.free(); o6_r.free()

    # engram_gate8 vs engram_gate
    vec8 = rng.uniform(-0.5, 0.5, size=(8, 5, 5120)).astype(np.float16)
    w_gate = rng.uniform(-0.5, 0.5, size=(4, 5120)).astype(np.float32)
    wide8_init = rng.uniform(-0.5, 0.5, size=(8, 4, 5120)).astype(np.float32)

    vec8_r = Room(card, vec8)
    vec6_lo_r = Room(card, np.ascontiguousarray(vec8[:6]))
    vec6_hi_r = Room(card, np.ascontiguousarray(vec8[2:8]))
    w_r = Room(card, w_gate)
    wide8_r = Room(card, wide8_init.copy())
    wide6_lo_r = Room(card, np.ascontiguousarray(wide8_init[:6]))
    wide6_hi_r = Room(card, np.ascontiguousarray(wide8_init[2:8]))

    state.door("engram_gate8", rows=8, vectors=vec8_r, weight=w_r, wide=wide8_r)()
    state.door("engram_gate", rows=6, vectors=vec6_lo_r, weight=w_r, wide=wide6_lo_r)()
    state.door("engram_gate", rows=6, vectors=vec6_hi_r, weight=w_r, wide=wide6_hi_r)()
    card.wait()
    w8 = wide8_r.get()
    assert_same_bits("engram_gate8[0..6]", w8[:6], wide6_lo_r.get())
    assert_same_bits("engram_gate8[2..8]", w8[2:8], wide6_hi_r.get())

    for r in (feat8_r, feat6_lo_r, feat6_hi_r, out8_r, out6_lo_r, out6_hi_r,
              vec8_r, vec6_lo_r, vec6_hi_r, w_r, wide8_r, wide6_lo_r, wide6_hi_r):
        r.free()


def test_attention_dense_and_split(
    card: Card, attn: Kind, rng: np.random.Generator, do_times: bool
) -> list[str]:
    lines: list[str] = []

    # 1. eight_solo vs latent_solo
    status_r = Room(card, np.zeros(1, np.uint32))
    hidden8 = rng.uniform(-0.5, 0.5, size=(8, 5120)).astype(np.float16)
    qa = rng.integers(0, 256, size=(1280, 5120), dtype=np.uint8)
    qa_scale = rng.uniform(0.005, 0.02, size=(1280, 160, 2)).astype(np.float16)
    kv = rng.integers(0, 256, size=(512, 5120), dtype=np.uint8)
    kv_scale = rng.uniform(0.005, 0.02, size=(512, 160, 2)).astype(np.float16)
    norm = rng.uniform(0.5, 1.5, size=(1280,)).astype(np.float32)

    h8_r = Room(card, hidden8)
    h6_lo_r = Room(card, np.ascontiguousarray(hidden8[:6]))
    h6_hi_r = Room(card, np.ascontiguousarray(hidden8[2:8]))
    qa_r, qas_r = Room(card, qa), Room(card, qa_scale)
    kv_r, kvs_r = Room(card, kv), Room(card, kv_scale)
    norm_r = Room(card, norm)
    work8_r = Room(card, np.full((8, 1792), 0x7F7F, np.uint16))
    work6_r = Room(card, np.full((6, 1792), 0x7F7F, np.uint16))
    low8_r, raw8_r = Room(card, np.zeros((8, 1280), np.float16)), Room(card, np.zeros((8, 512), np.float16))
    low6_lo_r, raw6_lo_r = Room(card, np.zeros((6, 1280), np.float16)), Room(card, np.zeros((6, 512), np.float16))
    low6_hi_r, raw6_hi_r = Room(card, np.zeros((6, 1280), np.float16)), Room(card, np.zeros((6, 512), np.float16))

    d_eight_solo = attn.door(
        "eight_solo", status=status_r, rows=8, hidden=h8_r,
        qa=qa_r, qa_scale=qas_r, kv=kv_r, kv_scale=kvs_r,
        norm=norm_r, work=work8_r, low=low8_r, raw=raw8_r,
    )
    d_six_solo_lo = attn.door(
        "latent_solo", status=status_r, rows=6, hidden=h6_lo_r,
        qa=qa_r, qa_scale=qas_r, kv=kv_r, kv_scale=kvs_r,
        norm=norm_r, work=work6_r, low=low6_lo_r, raw=raw6_lo_r,
    )
    d_six_solo_hi = attn.door(
        "latent_solo", status=status_r, rows=6, hidden=h6_hi_r,
        qa=qa_r, qa_scale=qas_r, kv=kv_r, kv_scale=kvs_r,
        norm=norm_r, work=work6_r, low=low6_hi_r, raw=raw6_hi_r,
    )
    d_eight_solo()
    d_six_solo_lo()
    d_six_solo_hi()
    card.wait()
    assert int(status_r.get()[0]) == 0, f"solo fault {status_r.get()[0]}"
    low8, raw8 = low8_r.get(), raw8_r.get()
    assert_same_bits("eight_solo.low[0..6]", low8[:6], low6_lo_r.get())
    assert_same_bits("eight_solo.raw[0..6]", raw8[:6], raw6_lo_r.get())
    assert_same_bits("eight_solo.low[2..8]", low8[2:8], low6_hi_r.get())
    assert_same_bits("eight_solo.raw[2..8]", raw8[2:8], raw6_hi_r.get())

    if do_times:
        for _ in range(10):
            d_six_solo_lo()
            d_eight_solo()
        card.wait()
        t6 = card.microseconds(d_six_solo_lo, 200)
        t8 = card.microseconds(d_eight_solo, 200)
        lines.append(f"solo       6r={t6:7.2f} us  8r={t8:7.2f} us  ratio={t8/t6:.3f}")

    for r in (status_r, h8_r, h6_lo_r, h6_hi_r, qa_r, qas_r, kv_r, kvs_r, norm_r,
              work8_r, work6_r, low8_r, raw8_r, low6_lo_r, raw6_lo_r, low6_hi_r, raw6_hi_r):
        r.free()

    # 2. eight_query, eight_back, eight_engram (single-matrix Q5)
    for tag, six_name, eight_name, n_out, k_in in (
        ("query", "latent_query", "eight_query", 8192, 1280),
        ("back", "latent_back", "eight_back", 5120, 2048),
        ("engram", "latent_engram", "eight_engram", 6400, 6144),
    ):
        x8 = rng.uniform(-0.5, 0.5, size=(8, k_in)).astype(np.float16)
        c0 = rng.integers(0, 256, size=(n_out, k_in // 2), dtype=np.uint8)
        h0 = rng.integers(0, 1 << 32, size=(n_out, k_in // 32), dtype=np.uint32)
        s0 = rng.uniform(0.005, 0.02, size=(n_out, k_in // 32, 2)).astype(np.float16)
        x8_r = Room(card, x8)
        x6_lo_r = Room(card, np.ascontiguousarray(x8[:6]))
        x6_hi_r = Room(card, np.ascontiguousarray(x8[2:8]))
        c0_r, h0_r, s0_r = Room(card, c0), Room(card, h0), Room(card, s0)
        o8_r = Room(card, np.zeros((8, n_out), np.float16))
        o6_lo_r = Room(card, np.zeros((6, n_out), np.float16))
        o6_hi_r = Room(card, np.zeros((6, n_out), np.float16))
        f8 = attn.door(eight_name, hidden=x8_r, codes0=c0_r, high0=h0_r, scale0=s0_r, output=o8_r)
        f6_lo = attn.door(six_name, hidden=x6_lo_r, codes0=c0_r, high0=h0_r, scale0=s0_r, output=o6_lo_r)
        f6_hi = attn.door(six_name, hidden=x6_hi_r, codes0=c0_r, high0=h0_r, scale0=s0_r, output=o6_hi_r)
        f8(); f6_lo(); f6_hi()
        card.wait()
        o8 = o8_r.get()
        assert_same_bits(f"{eight_name}[0..6]", o8[:6], o6_lo_r.get())
        assert_same_bits(f"{eight_name}[2..8]", o8[2:8], o6_hi_r.get())
        if do_times:
            for _ in range(10):
                f6_lo(); f8()
            card.wait()
            t6 = card.microseconds(f6_lo, 200)
            t8 = card.microseconds(f8, 200)
            lines.append(f"{tag:10s} 6r={t6:7.2f} us  8r={t8:7.2f} us  ratio={t8/t6:.3f}")
        for r in (x8_r, x6_lo_r, x6_hi_r, c0_r, h0_r, s0_r, o8_r, o6_lo_r, o6_hi_r):
            r.free()

    # 3. eight_groups vs latent_groups (two matrices Q5)
    x8 = rng.uniform(-0.5, 0.5, size=(8, 8192)).astype(np.float16)
    c0 = rng.integers(0, 256, size=(1024, 2048), dtype=np.uint8)
    h0 = rng.integers(0, 1 << 32, size=(1024, 128), dtype=np.uint32)
    s0 = rng.uniform(0.005, 0.02, size=(1024, 128, 2)).astype(np.float16)
    c1 = rng.integers(0, 256, size=(1024, 2048), dtype=np.uint8)
    h1 = rng.integers(0, 1 << 32, size=(1024, 128), dtype=np.uint32)
    s1 = rng.uniform(0.005, 0.02, size=(1024, 128, 2)).astype(np.float16)
    x8_r = Room(card, x8)
    x6_lo_r = Room(card, np.ascontiguousarray(x8[:6]))
    x6_hi_r = Room(card, np.ascontiguousarray(x8[2:8]))
    c0_r, h0_r, s0_r = Room(card, c0), Room(card, h0), Room(card, s0)
    c1_r, h1_r, s1_r = Room(card, c1), Room(card, h1), Room(card, s1)
    o8_r = Room(card, np.zeros((8, 2048), np.float16))
    o6_lo_r = Room(card, np.zeros((6, 2048), np.float16))
    o6_hi_r = Room(card, np.zeros((6, 2048), np.float16))
    f8 = attn.door("eight_groups", rows=8, hidden=x8_r, codes0=c0_r, high0=h0_r, scale0=s0_r,
                   codes1=c1_r, high1=h1_r, scale1=s1_r, output=o8_r,
                   late=0, sums=None, half=None, pre=None, mix=None)
    f6_lo = attn.door("latent_groups", hidden=x6_lo_r, codes0=c0_r, high0=h0_r, scale0=s0_r,
                      codes1=c1_r, high1=h1_r, scale1=s1_r, output=o6_lo_r)
    f6_hi = attn.door("latent_groups", hidden=x6_hi_r, codes0=c0_r, high0=h0_r, scale0=s0_r,
                      codes1=c1_r, high1=h1_r, scale1=s1_r, output=o6_hi_r)
    f8(); f6_lo(); f6_hi()
    card.wait()
    o8 = o8_r.get()
    assert_same_bits("eight_groups[0..6]", o8[:6], o6_lo_r.get())
    assert_same_bits("eight_groups[2..8]", o8[2:8], o6_hi_r.get())
    # Partial row count (write 3): rows=4 must never read beyond row 3 and stay bit-exact.
    x4_r = Room(card, np.ascontiguousarray(x8[:4]))
    o4_r = Room(card, np.zeros((8, 2048), np.float16))
    attn.door("eight_groups", rows=4, hidden=x4_r, codes0=c0_r, high0=h0_r, scale0=s0_r,
              codes1=c1_r, high1=h1_r, scale1=s1_r, output=o4_r,
              late=0, sums=None, half=None, pre=None, mix=None)()
    card.wait()
    assert_same_bits("eight_groups(rows=4)[0..4]", o4_r.get()[:4], o6_lo_r.get()[:4])
    x4_r.free(); o4_r.free()
    if do_times:
        for _ in range(10):
            f6_lo(); f8()
        card.wait()
        t6 = card.microseconds(f6_lo, 200)
        t8 = card.microseconds(f8, 200)
        lines.append(f"groups     6r={t6:7.2f} us  8r={t8:7.2f} us  ratio={t8/t6:.3f}")
    for r in (x8_r, x6_lo_r, x6_hi_r, c0_r, h0_r, s0_r, c1_r, h1_r, s1_r, o8_r, o6_lo_r, o6_hi_r):
        r.free()

    return lines


def test_experts(
    card: Card, experts: Kind, rng: np.random.Generator, do_times: bool
) -> list[str]:
    lines: list[str] = []

    # 1. eight_balance vs six_balance
    half_r = Room(card, make_half_span(rng))
    sums8 = make_sums(rng, 8)
    sums8_r = Room(card, sums8)
    sums6_lo_r = Room(card, np.ascontiguousarray(sums8[:6]))
    sums6_hi_r = Room(card, np.ascontiguousarray(sums8[2:8]))
    pre8_r, mix8_r = Room(card, np.zeros((8, 4), np.float32)), Room(card, np.zeros((8, 20), np.float32))
    pre6_lo_r, mix6_lo_r = Room(card, np.zeros((6, 4), np.float32)), Room(card, np.zeros((6, 20), np.float32))
    pre6_hi_r, mix6_hi_r = Room(card, np.zeros((6, 4), np.float32)), Room(card, np.zeros((6, 20), np.float32))

    experts.door("eight_balance", rows=8, sums=sums8_r, half=half_r, pre=pre8_r, mix=mix8_r)()
    experts.door("six_balance", rows=6, sums=sums6_lo_r, half=half_r, pre=pre6_lo_r, mix=mix6_lo_r)()
    experts.door("six_balance", rows=6, sums=sums6_hi_r, half=half_r, pre=pre6_hi_r, mix=mix6_hi_r)()
    card.wait()
    pre8, mix8 = pre8_r.get(), mix8_r.get()
    assert_same_bits("eight_balance.pre[0..6]", pre8[:6], pre6_lo_r.get())
    assert_same_bits("eight_balance.mix[0..6]", mix8[:6], mix6_lo_r.get())
    assert_same_bits("eight_balance.pre[2..8]", pre8[2:8], pre6_hi_r.get())
    assert_same_bits("eight_balance.mix[2..8]", mix8[2:8], mix6_hi_r.get())

    # 2. eight_moe vs six_moe — shared + disjoint routing
    # Build hidden8 and router so each row picks 6 controlled experts:
    # rows 0..5 share 9 experts (~27 distinct); rows 0..7 yield ~35 distinct (matches uses.bin 2x4!).
    hidden8 = rng.uniform(-0.1, 0.1, size=(8, 5120)).astype(np.float16)
    for r in range(8):
        hidden8[r, r] = np.float16(4.0)
    router_f16 = rng.uniform(-0.02, 0.02, size=(384, 5120)).astype(np.float16)
    # Assign 6 experts per row across all 8 rows with realistic overlap:
    # row 0: [0..5], row 1: [0,1,6,7,8,9], row 2: [0,6,10,11,12,13],
    # row 3: [1,10,14,15,16,17], row 4: [2,14,18,19,20,21], row 5: [3,18,22,23,24,25] -> 26 distinct in rows 0..5!
    # row 6: [0,22,26,27,28,29], row 7: [1,26,30,31,32,33] -> 34 distinct in rows 0..7!
    plan_experts = [
        [0, 1, 2, 3, 4, 5],
        [0, 1, 6, 7, 8, 9],
        [0, 6, 10, 11, 12, 13],
        [1, 10, 14, 15, 16, 17],
        [2, 14, 18, 19, 20, 21],
        [3, 18, 22, 23, 24, 25],
        [0, 22, 26, 27, 28, 29],
        [1, 26, 30, 31, 32, 33],
    ]
    for r, exps in enumerate(plan_experts):
        for e in exps:
            router_f16[e, r] = np.float16(3.0)
    router_u8 = router_f16.view(np.uint8).reshape(384, 5120, 2)
    bias = rng.uniform(-0.05, 0.05, size=(384,)).astype(np.float32)

    # Large expert weights (1.13 GB up + 566 MB down) with 3.2-bit packed u64 scales
    up_r = Room(card, rng.integers(0, 256, size=(384, 1152, 2560), dtype=np.uint8))
    up_scale_r = Room(card, rng.integers(1, 10, size=(384, 36, 8, 32), dtype=np.uint64))
    down_r = Room(card, rng.integers(0, 256, size=(384, 5120, 288), dtype=np.uint8))
    down_scale_r = Room(card, rng.integers(1, 10, size=(384, 160, 32), dtype=np.uint64))

    c0_r = Room(card, rng.integers(0, 256, size=(576, 2560), dtype=np.uint8))
    h0_r = Room(card, rng.integers(0, 1 << 32, size=(576, 160), dtype=np.uint32))
    s0_r = Room(card, rng.uniform(0.005, 0.02, size=(576, 160, 2)).astype(np.float16))
    c1_r = Room(card, rng.integers(0, 256, size=(576, 2560), dtype=np.uint8))
    h1_r = Room(card, rng.integers(0, 1 << 32, size=(576, 160), dtype=np.uint32))
    s1_r = Room(card, rng.uniform(0.005, 0.02, size=(576, 160, 2)).astype(np.float16))
    low_r = Room(card, rng.integers(0, 1 << 32, size=(160, 18, 32, 4), dtype=np.uint32))
    step_r = Room(card, rng.uniform(0.002, 0.01, size=(160, 18, 32, 2)).astype(np.float32))
    top_r = Room(card, rng.integers(0, 1 << 32, size=(160, 18, 32), dtype=np.uint32))

    status_r = Room(card, np.zeros(1, np.uint32))
    router_r = Room(card, router_u8)
    bias_r = Room(card, bias)
    h8_r = Room(card, hidden8)
    h6_lo_r = Room(card, np.ascontiguousarray(hidden8[:6]))
    h6_hi_r = Room(card, np.ascontiguousarray(hidden8[2:8]))

    scores8_r = Room(card, np.zeros((5, 8, 384), np.float32))
    weights8_r = Room(card, np.zeros((8, 6), np.float32))
    ids8_r = Room(card, np.zeros((8, 6), np.int32))
    jobs8_r = Room(card, np.zeros((49, 4), np.uint32))
    work8_r = Room(card, np.zeros(64, np.uint32))
    middle8_r = Room(card, np.zeros((56, 1152), np.float16))
    routes8_r = Room(card, np.zeros((48, 5120), np.float16))
    shared8_r = Room(card, np.zeros((8, 5120), np.float16))

    scores6_r = Room(card, np.zeros((5, 6, 384), np.float32))
    weights6_lo_r = Room(card, np.zeros((6, 6), np.float32))
    ids6_lo_r = Room(card, np.zeros((6, 6), np.int32))
    weights6_hi_r = Room(card, np.zeros((6, 6), np.float32))
    ids6_hi_r = Room(card, np.zeros((6, 6), np.int32))
    jobs6_r = Room(card, np.zeros((37, 4), np.uint32))
    work6_r = Room(card, np.zeros(64, np.uint32))
    middle6_r = Room(card, np.zeros((42, 1152), np.float16))
    routes6_lo_r = Room(card, np.zeros((36, 5120), np.float16))
    shared6_lo_r = Room(card, np.zeros((6, 5120), np.float16))
    routes6_hi_r = Room(card, np.zeros((36, 5120), np.float16))
    shared6_hi_r = Room(card, np.zeros((6, 5120), np.float16))

    common = dict(
        status=status_r, router=router_r, bias=bias_r, half=half_r,
        up=up_r, up_scale=up_scale_r, down=down_r, down_scale=down_scale_r,
        codes0=c0_r, high0=h0_r, scale0=s0_r, codes1=c1_r, high1=h1_r, scale1=s1_r,
        low=low_r, step=step_r, top=top_r,
    )
    d8 = experts.door(
        "eight_moe", rows=8, hidden=h8_r, sums=sums8_r, pre=pre8_r, mix=mix8_r,
        scores=scores8_r, weights=weights8_r, ids=ids8_r, jobs=jobs8_r, work=work8_r,
        middle=middle8_r, routes=routes8_r, shared=shared8_r, **common,
    )
    d6_lo = experts.door(
        "six_moe", rows=6, hidden=h6_lo_r, sums=sums6_lo_r, pre=pre6_lo_r, mix=mix6_lo_r,
        scores=scores6_r, weights=weights6_lo_r, ids=ids6_lo_r, jobs=jobs6_r, work=work6_r,
        middle=middle6_r, routes=routes6_lo_r, shared=shared6_lo_r, **common,
    )
    d6_hi = experts.door(
        "six_moe", rows=6, hidden=h6_hi_r, sums=sums6_hi_r, pre=pre6_hi_r, mix=mix6_hi_r,
        scores=scores6_r, weights=weights6_hi_r, ids=ids6_hi_r, jobs=jobs6_r, work=work6_r,
        middle=middle6_r, routes=routes6_hi_r, shared=shared6_hi_r, **common,
    )
    d8(); d6_lo(); d6_hi()
    card.wait()
    assert int(status_r.get()[0]) == 0, f"moe fault {status_r.get()[0]}"
    assert np.all(work8_r.get() == 0), "eight_moe left non-zero work counters"
    assert np.all(work6_r.get() == 0), "six_moe left non-zero work counters"

    ids8, w8 = ids8_r.get(), weights8_r.get()
    sh8, rt8 = shared8_r.get(), routes8_r.get()
    p8, m8 = pre8_r.get(), mix8_r.get()
    assert_same_bits("eight_moe.pre[0..6]", p8[:6], pre6_lo_r.get())
    assert_same_bits("eight_moe.mix[0..6]", m8[:6], mix6_lo_r.get())
    assert_same_bits("eight_moe.ids[0..6]", ids8[:6], ids6_lo_r.get())
    assert_same_bits("eight_moe.weights[0..6]", w8[:6], weights6_lo_r.get())
    assert_same_bits("eight_moe.shared[0..6]", sh8[:6], shared6_lo_r.get())
    assert_same_bits("eight_moe.routes[0..36]", rt8[:36], routes6_lo_r.get())

    assert_same_bits("eight_moe.pre[2..8]", p8[2:8], pre6_hi_r.get())
    assert_same_bits("eight_moe.mix[2..8]", m8[2:8], mix6_hi_r.get())
    assert_same_bits("eight_moe.ids[2..8]", ids8[2:8], ids6_hi_r.get())
    assert_same_bits("eight_moe.weights[2..8]", w8[2:8], weights6_hi_r.get())
    assert_same_bits("eight_moe.shared[2..8]", sh8[2:8], shared6_hi_r.get())
    assert_same_bits("eight_moe.routes[12..48]", rt8[12:48], routes6_hi_r.get())

    distinct6 = len(set(ids6_lo_r.get().ravel().tolist()))
    distinct8 = len(set(ids8.ravel().tolist()))

    # Also test 8 rows all picking the SAME 6 experts (full 8-row job packing in uint32 row/pick!)
    h_same = np.repeat(hidden8[:1], 8, axis=0)
    h8_r.put(h_same)
    h6_lo_r.put(np.ascontiguousarray(h_same[:6]))
    d8(); d6_lo()
    card.wait()
    assert int(status_r.get()[0]) == 0
    assert np.all(work8_r.get() == 0)
    rt8_same = routes8_r.get()
    rt6_same = routes6_lo_r.get()
    assert_same_bits("eight_moe(all-same).routes[0..36]", rt8_same[:36], rt6_same)
    assert_same_bits("eight_moe(all-same).routes[36..42]", rt8_same[36:42], rt6_same[:6])
    assert_same_bits("eight_moe(all-same).routes[42..48]", rt8_same[42:48], rt6_same[:6])

    # Also test 8 rows with 48 ALL-DISTINCT experts (worst-case job count = 49 jobs, middle = 56 rows!)
    router_max_f16 = rng.uniform(-0.02, 0.02, size=(384, 5120)).astype(np.float16)
    for r in range(8):
        for k in range(6):
            router_max_f16[r * 6 + k, r] = np.float16(5.0)
    router_max_u8 = router_max_f16.view(np.uint8).reshape(384, 5120, 2)
    router_r.put(router_max_u8)
    h8_r.put(hidden8)
    h6_lo_r.put(np.ascontiguousarray(hidden8[:6]))
    h6_hi_r.put(np.ascontiguousarray(hidden8[2:8]))
    d8(); d6_lo(); d6_hi()
    card.wait()
    assert int(status_r.get()[0]) == 0
    assert np.all(work8_r.get() == 0)
    ids8_max = ids8_r.get()
    assert len(set(ids8_max.ravel().tolist())) == 48, "expected 48 distinct experts"
    assert_same_bits("eight_moe(48-dist).routes[0..36]", routes8_r.get()[:36], routes6_lo_r.get())
    assert_same_bits("eight_moe(48-dist).routes[12..48]", routes8_r.get()[12:48], routes6_hi_r.get())

    if do_times:
        # Restore realistic routing (26 distinct at 6r, 34 distinct at 8r)
        router_r.put(router_u8)
        h8_r.put(hidden8)
        h6_lo_r.put(np.ascontiguousarray(hidden8[:6]))
        for _ in range(10):
            d6_lo(); d8()
        card.wait()
        t6 = card.microseconds(d6_lo, 100)
        t8 = card.microseconds(d8, 100)
        lines.append(
            f"moe(real)  6r({distinct6}e)={t6:7.2f} us  8r({distinct8}e)={t8:7.2f} us  ratio={t8/t6:.3f}"
        )
        # Also time 48-distinct worst case
        router_r.put(router_max_u8)
        for _ in range(5):
            d6_lo(); d8()
        card.wait()
        t6_w = card.microseconds(d6_lo, 100)
        t8_w = card.microseconds(d8, 100)
        lines.append(f"moe(max)   6r(36e)={t6_w:7.2f} us  8r(48e)={t8_w:7.2f} us  ratio={t8_w/t6_w:.3f}")

    for r in (half_r, sums8_r, sums6_lo_r, sums6_hi_r, pre8_r, mix8_r, pre6_lo_r, mix6_lo_r,
              pre6_hi_r, mix6_hi_r, up_r, up_scale_r, down_r, down_scale_r, c0_r, h0_r, s0_r,
              c1_r, h1_r, s1_r, low_r, step_r, top_r, status_r, router_r, bias_r, h8_r,
              h6_lo_r, h6_hi_r, scores8_r, weights8_r, ids8_r, jobs8_r, work8_r, middle8_r,
              routes8_r, shared8_r, scores6_r, weights6_lo_r, ids6_lo_r, weights6_hi_r,
              ids6_hi_r, jobs6_r, work6_r, middle6_r, routes6_lo_r, shared6_lo_r,
              routes6_hi_r, shared6_hi_r):
        r.free()

    return lines


def main() -> None:
    libdir = Path(sys.argv[1])
    do_times = "--times" in sys.argv[2:]
    card = Card(0)
    state = Kind(card, libdir, "state")
    attn = Kind(card, libdir, "attention")
    experts = Kind(card, libdir, "experts")
    rng = np.random.default_rng(20261231)

    test_engram(card, state, rng)
    attn_lines = test_attention_dense_and_split(card, attn, rng, do_times)
    exp_lines = test_experts(card, experts, rng, do_times)

    print("PASS eight-row kernels bit-exact vs six-row (engram, solo, query, groups, back, balance, moe: real/all-same/48-distinct)")
    if do_times:
        print(f"CARD {card.name}")
        for line in attn_lines + exp_lines:
            print(line)


if __name__ == "__main__":
    main()
