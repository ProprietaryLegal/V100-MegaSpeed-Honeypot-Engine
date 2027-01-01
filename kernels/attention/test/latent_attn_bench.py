#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verify bit-for-bit identity and cold-layer V100 timing for Line 4: latent_mixed and latent_near."""
from __future__ import annotations

from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "kernels" / "test"))
from card import Card, Kind, Room  # noqa: E402
from compare import open_base, assert_same_bytes, time_pair  # noqa: E402


def make_mixed_cache(rng: np.random.Generator, groups: int) -> np.ndarray:
    """Realistic [groups, 356] cache: 256B FP4 codes, 32B E4M3 scales (0..118, non-NaN), 68B index."""
    buf = np.zeros((groups, 356), dtype=np.uint8)
    buf[:, :256] = rng.integers(0, 256, size=(groups, 256), dtype=np.uint8)
    buf[:, 256:288] = rng.integers(0, 118, size=(groups, 32), dtype=np.uint8)
    buf[:, 288:] = rng.integers(0, 256, size=(groups, 68), dtype=np.uint8)
    return buf


def make_angles(rng: np.random.Generator, rows: int = 6) -> np.ndarray:
    theta = rng.uniform(-np.pi, np.pi, size=(rows, 32)).astype(np.float32)
    return np.concatenate([np.cos(theta), np.sin(theta)], axis=1).astype(np.float32)


def make_chosen(rng: np.random.Generator, groups: int, disjoint: bool) -> np.ndarray:
    out = np.empty((6, 512), dtype=np.int32)
    if disjoint:
        for r in range(6):
            ids = rng.integers(0, groups, size=512, dtype=np.int32)
            ids[0:4] = np.array([0, 1, 2, 3], dtype=np.int32)
            if r == 5:
                ids[-8:] = -1
            out[r] = ids
    else:
        shared = rng.integers(0, groups, size=512, dtype=np.int32)
        shared[0:4] = np.array([0, 1, 2, 3], dtype=np.int32)
        for r in range(6):
            ids = shared.copy()
            ids[480:] = rng.integers(0, groups, size=32, dtype=np.int32)
            out[r] = ids
    return out


def put(card: Card, arr: np.ndarray) -> Room:
    return Room(card, arr)


def check_mixed(card: Card, base_op, ours_op, rng: np.random.Generator) -> None:
    groups = 4096
    for ratio, valid_rows, disjoint in ((1, 6, True), (2, 6, False), (1, 3, True)):
        q = rng.normal(0.0, 0.25, size=(6, 16, 512)).astype(np.float16)
        raw = rng.normal(0.0, 0.5, size=(6, 512)).astype(np.float16)
        norm = rng.uniform(0.5, 1.5, size=(512,)).astype(np.float32)
        ring0 = rng.normal(0.0, 0.25, size=(256, 512)).astype(np.float16)
        pos = np.arange(10000, 10006, dtype=np.uint64)
        valid = np.array([1 if i < valid_rows else 0 for i in range(6)], dtype=np.uint8)
        sink = rng.normal(0.0, 0.5, size=(16,)).astype(np.float32)
        angles = make_angles(rng, 6)
        chosen = make_chosen(rng, groups, disjoint)
        cache = make_mixed_cache(rng, groups)

        d_q = put(card, q)
        d_raw = put(card, raw)
        d_norm = put(card, norm)
        d_pos = put(card, pos)
        d_val = put(card, valid)
        d_sink = put(card, sink)
        d_ang = put(card, angles)
        d_ch = put(card, chosen)
        d_ca = put(card, cache)
        d_st_b, d_st_o = put(card, np.zeros(1, np.uint32)), put(card, np.zeros(1, np.uint32))
        d_ring_b, d_ring_o = put(card, ring0), put(card, ring0)
        d_sc_b = put(card, np.full((6, 16, 640), 0xFFFFFFFF, np.uint32))
        d_sc_o = put(card, np.full((6, 16, 640), 0xFFFFFFFF, np.uint32))
        d_tk_b, d_tk_o = put(card, np.zeros((6, 2, 4), np.uint32)), put(card, np.zeros((6, 2, 4), np.uint32))
        d_md_b, d_md_o = put(card, np.zeros((7, 512), np.float16)), put(card, np.zeros((7, 512), np.float16))
        d_out_b, d_out_o = put(card, np.zeros((6, 16, 512), np.float16)), put(card, np.zeros((6, 16, 512), np.float16))

        kw_common = dict(
            query=d_q, raw=d_raw, norm=d_norm, positions=d_pos, valid=d_val,
            sink=d_sink, angles=d_ang, groups=groups, ratio=ratio, chosen=d_ch, cache=d_ca,
            late=0, sums=None, half=None, pre=None, mix=None,
        )
        base_op("latent_mixed", status=d_st_b, ring=d_ring_b, scores=d_sc_b, taken=d_tk_b, made=d_md_b, output=d_out_b, **kw_common)()
        ours_op("latent_mixed", status=d_st_o, ring=d_ring_o, scores=d_sc_o, taken=d_tk_o, made=d_md_o, output=d_out_o, **kw_common)()
        card.wait()

        assert int(d_st_b.get()[0]) == 0 and int(d_st_o.get()[0]) == 0
        out_b, out_o = d_out_b.get(), d_out_o.get()
        assert np.isfinite(out_o).all() and np.any(out_o)
        assert_same_bytes(f"latent_mixed out(r={ratio},v={valid_rows},d={disjoint})", out_o, out_b)
        assert_same_bytes(f"latent_mixed ring(r={ratio},v={valid_rows},d={disjoint})", d_ring_o.get(), d_ring_b.get())
        assert_same_bytes(f"latent_mixed made(r={ratio},v={valid_rows},d={disjoint})", d_md_o.get(), d_md_b.get())
        assert (d_sc_o.get() == 0xFFFFFFFF).all() and not d_tk_o.get().any()

        if ratio == 1 and valid_rows == 6:
            bad = chosen.copy()
            bad[0, 0] = groups
            d_ch.put(bad)
            d_st_o.put(np.zeros(1, np.uint32))
            ours_op("latent_mixed", status=d_st_o, ring=d_ring_o, scores=d_sc_o, taken=d_tk_o, made=d_md_o, output=d_out_o, **kw_common)()
            card.wait()
            assert int(d_st_o.get()[0]) == 16, f"expected fault 16, got {d_st_o.get()[0]}"

        for b in (d_q, d_raw, d_norm, d_pos, d_val, d_sink, d_ang, d_ch, d_ca,
                  d_st_b, d_st_o, d_ring_b, d_ring_o, d_sc_b, d_sc_o, d_tk_b, d_tk_o, d_md_b, d_md_o, d_out_b, d_out_o):
            b.free()
    print("PASS  latent_mixed: bit-for-bit == base (ratio=1/2, valid=6/3, shared/disjoint, shift=0..3, id=0, -1, fault=16)", flush=True)


def check_near(card: Card, base_op, ours_op, rng: np.random.Generator) -> None:
    for valid_rows, pos0 in ((6, 500), (3, 500), (6, 0), (6, 5)):
        q = rng.normal(0.0, 0.25, size=(6, 16, 512)).astype(np.float16)
        raw = rng.normal(0.0, 0.5, size=(6, 512)).astype(np.float16)
        norm = rng.uniform(0.5, 1.5, size=(512,)).astype(np.float32)
        ring0 = rng.normal(0.0, 0.25, size=(256, 512)).astype(np.float16)
        pos = np.arange(pos0, pos0 + 6, dtype=np.uint64)
        valid = np.array([1 if i < valid_rows else 0 for i in range(6)], dtype=np.uint8)
        sink = rng.normal(0.0, 0.5, size=(16,)).astype(np.float32)
        angles = make_angles(rng, 6)

        d_q = put(card, q)
        d_raw = put(card, raw)
        d_norm = put(card, norm)
        d_pos = put(card, pos)
        d_val = put(card, valid)
        d_sink = put(card, sink)
        d_ang = put(card, angles)
        d_st_b, d_st_o = put(card, np.zeros(1, np.uint32)), put(card, np.zeros(1, np.uint32))
        d_ring_b, d_ring_o = put(card, ring0), put(card, ring0)
        d_out_b, d_out_o = put(card, np.zeros((6, 16, 512), np.float16)), put(card, np.zeros((6, 16, 512), np.float16))

        kw_common = dict(
            query=d_q, raw=d_raw, norm=d_norm, positions=d_pos, valid=d_val,
            sink=d_sink, angles=d_ang, late=0, sums=None, half=None, pre=None, mix=None,
        )
        base_op("latent_near", status=d_st_b, ring=d_ring_b, output=d_out_b, **kw_common)()
        ours_op("latent_near", status=d_st_o, ring=d_ring_o, output=d_out_o, **kw_common)()
        card.wait()

        assert int(d_st_b.get()[0]) == 0 and int(d_st_o.get()[0]) == 0
        out_b, out_o = d_out_b.get(), d_out_o.get()
        assert np.isfinite(out_o).all() and np.any(out_o)
        assert_same_bytes(f"latent_near out(v={valid_rows},pos0={pos0})", out_o, out_b)
        assert_same_bytes(f"latent_near ring(v={valid_rows},pos0={pos0})", d_ring_o.get(), d_ring_b.get())

        if valid_rows == 6 and pos0 == 500:
            # Fault 14: non-contiguous valid row, out-of-range position, and no fault on invalid row.
            for bad_pos, bad_val, want_st in (
                (np.array([500, 501, 505, 503, 504, 505], np.uint64), np.ones(6, np.uint8), 14),
                (np.arange(1048576, 1048582, dtype=np.uint64), np.ones(6, np.uint8), 14),
                (np.array([500, 501, 9999999, 503, 504, 505], np.uint64), np.array([1, 1, 0, 0, 0, 0], np.uint8), 0),
            ):
                d_pos.put(bad_pos)
                d_val.put(bad_val)
                d_st_o.put(np.zeros(1, np.uint32))
                ours_op("latent_near", status=d_st_o, ring=d_ring_o, output=d_out_o, **kw_common)()
                card.wait()
                got_st = int(d_st_o.get()[0])
                assert got_st == want_st, f"latent_near expected fault {want_st}, got {got_st}"

        for b in (d_q, d_raw, d_norm, d_pos, d_val, d_sink, d_ang, d_st_b, d_st_o, d_ring_b, d_ring_o, d_out_b, d_out_o):
            b.free()
    print("PASS  latent_near: bit-for-bit == base (valid=6/3, pos0=0/5/500, fault=14, output + ring)", flush=True)


def time_mixed(card: Card, base_op, ours_op, rng: np.random.Generator, disjoint: bool) -> None:
    layers = 12
    groups = 4096
    bufs = []
    calls_b, calls_o = [], []
    d_st = put(card, np.zeros(1, np.uint32))
    d_pos = put(card, np.arange(10000, 10006, dtype=np.uint64))
    d_val = put(card, np.ones(6, dtype=np.uint8))
    d_ang = put(card, make_angles(rng, 6))
    d_sc = put(card, np.full((6, 16, 640), 0xFFFFFFFF, np.uint32))
    d_tk = put(card, np.zeros((6, 2, 4), np.uint32))
    d_md = put(card, np.zeros((7, 512), np.float16))
    bufs.extend([d_st, d_pos, d_val, d_ang, d_sc, d_tk, d_md])

    for _ in range(layers):
        d_q = put(card, rng.normal(0.0, 0.25, size=(6, 16, 512)).astype(np.float16))
        d_raw = put(card, rng.normal(0.0, 0.5, size=(6, 512)).astype(np.float16))
        d_norm = put(card, rng.uniform(0.5, 1.5, size=(512,)).astype(np.float32))
        d_ring = put(card, rng.normal(0.0, 0.25, size=(256, 512)).astype(np.float16))
        d_sink = put(card, rng.normal(0.0, 0.5, size=(16,)).astype(np.float32))
        d_ch = put(card, make_chosen(rng, groups, disjoint))
        d_ca = put(card, make_mixed_cache(rng, groups))
        d_out = put(card, np.zeros((6, 16, 512), np.float16))
        bufs.extend([d_q, d_raw, d_norm, d_ring, d_sink, d_ch, d_ca, d_out])
        kw = dict(
            status=d_st, query=d_q, raw=d_raw, norm=d_norm, ring=d_ring, positions=d_pos, valid=d_val,
            sink=d_sink, angles=d_ang, groups=groups, ratio=1, chosen=d_ch, cache=d_ca,
            scores=d_sc, taken=d_tk, made=d_md, output=d_out,
            late=0, sums=None, half=None, pre=None, mix=None,
        )
        calls_b.append(base_op("latent_mixed", **kw))
        calls_o.append(ours_op("latent_mixed", **kw))

    tag = "disjoint" if disjoint else "shared"
    time_pair(card, f"latent_mixed ({tag}, {layers}L)", calls_b, calls_o, layers, reps=20, laps=12)
    for b in bufs:
        b.free()


def time_near(card: Card, base_op, ours_op, rng: np.random.Generator) -> None:
    layers = 6
    bufs = []
    calls_b, calls_o = [], []
    d_st = put(card, np.zeros(1, np.uint32))
    d_pos = put(card, np.arange(500, 506, dtype=np.uint64))
    d_val = put(card, np.ones(6, dtype=np.uint8))
    d_ang = put(card, make_angles(rng, 6))
    bufs.extend([d_st, d_pos, d_val, d_ang])

    for _ in range(layers):
        d_q = put(card, rng.normal(0.0, 0.25, size=(6, 16, 512)).astype(np.float16))
        d_raw = put(card, rng.normal(0.0, 0.5, size=(6, 512)).astype(np.float16))
        d_norm = put(card, rng.uniform(0.5, 1.5, size=(512,)).astype(np.float32))
        d_ring = put(card, rng.normal(0.0, 0.25, size=(256, 512)).astype(np.float16))
        d_sink = put(card, rng.normal(0.0, 0.5, size=(16,)).astype(np.float32))
        d_out = put(card, np.zeros((6, 16, 512), np.float16))
        bufs.extend([d_q, d_raw, d_norm, d_ring, d_sink, d_out])
        kw = dict(
            status=d_st, query=d_q, raw=d_raw, norm=d_norm, ring=d_ring, positions=d_pos, valid=d_val,
            sink=d_sink, angles=d_ang, output=d_out,
            late=0, sums=None, half=None, pre=None, mix=None,
        )
        calls_b.append(base_op("latent_near", **kw))
        calls_o.append(ours_op("latent_near", **kw))

    time_pair(card, f"latent_near ({layers}L)", calls_b, calls_o, layers, reps=30, laps=12)
    for b in bufs:
        b.free()


def main() -> None:
    lib_dir = Path(sys.argv[1])
    do_times = "--times" in sys.argv[2:]
    base_dir = lib_dir.parent.parent / "base" / lib_dir.name
    card = Card(0)
    print(f"GPU: {card.name} | lib={lib_dir} | base={base_dir}", flush=True)
    ours = Kind(card, lib_dir, "attention")
    base = open_base(card, base_dir, "attention", ours.forms)
    rng = np.random.default_rng(404)

    check_mixed(card, base.door, ours.door, rng)
    check_near(card, base.door, ours.door, rng)
    if do_times:
        time_mixed(card, base.door, ours.door, rng, disjoint=False)
        time_mixed(card, base.door, ours.door, rng, disjoint=True)
        time_near(card, base.door, ours.door, rng)
    print("ALL HELD", flush=True)


if __name__ == "__main__":
    main()
