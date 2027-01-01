# SPDX-License-Identifier: Apache-2.0
"""Judge and SM 128 KB instruction-cache benchmark across 12 cold six-row DeepSeek layers.

Forms (12 cold disjoint layers in a recorded CUDA graph, >= 20 distinct experts/layer):
  A:    real attention half + real experts_six_moe + settle (the served layer)
  B:    real attention half + small_moe_proxy (< 2 KB text, same __ldcs weight bytes) + settle
  C:    B + flush_text_64k (~64 KB straight-line code, 0 memory traffic)
  P:    real attention half + settle (no MoE)
  S:    small_moe_proxy alone
  E0:   experts_six_moe alone
  E1:   experts_six_moe + flush_text_113k (~113 KB straight-line code)
  F64:  flush_text_64k alone
  F113: flush_text_113k alone
  G:    flush_text_64k + flush_text_113k by turns

When `build/r8-base/<target>` exists alongside LIBDIR (and differs from LIBDIR):
  - Checks bit-for-bit equality of all 12 layers' outputs against `r8-base`.
  - With `--times`, runs Form A old vs new in 12 alternating laps FIRST (the judge),
    followed by the diagnostic graphs A..G on the candidate.

Usage: python3 kernels/test/layer_text.py LIBDIR [--times]
"""
from __future__ import annotations

import ctypes as C
from pathlib import Path
import os
import shutil
import statistics
import struct
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from card import Card, Kind, Room  # noqa: E402
from compare import assert_same_bytes, build_graph, time_pair  # noqa: E402

N_LAYERS = 12
ROWS = 6
H = 5120
NEXT_BYTES = 1976832
MAIL_BYTES = 491520
EMPTY_U16 = 0x7F7F
EMPTY_U32 = 0x7F7F7F7F


def verify_probe_text_sizes(so_path: Path, is_sm: bool) -> None:
    """Refuse to run if flush_text_64k < 60 KB or flush_text_113k < 110 KB in the ELF .text sections."""
    if not is_sm:
        return
    cuobjdump = shutil.which("cuobjdump") or f"{os.environ.get('CUDA', '/usr/local/cuda')}/bin/cuobjdump"
    if not Path(cuobjdump).is_file():
        assert so_path.stat().st_size >= 180_000, f"{so_path} too small ({so_path.stat().st_size} B)"
        return
    out = subprocess.check_output([cuobjdump, "-elf", str(so_path)], text=True)
    sizes: dict[str, int] = {}
    for line in out.splitlines():
        if "PROGBITS" in line and ".text." in line:
            parts = line.split()
            if len(parts) >= 3:
                sizes[parts[-1]] = int(parts[2], 16)
    s64 = next((v for k, v in sizes.items() if "flush_text_64k" in k), 0)
    s113 = next((v for k, v in sizes.items() if "flush_text_113k" in k), 0)
    smoe = next((v for k, v in sizes.items() if "small_moe_proxy" in k), 0)
    assert s64 >= 60_000, f"flush_text_64k text too small: {s64} B (< 60000)"
    assert s113 >= 110_000, f"flush_text_113k text too small: {s113} B (< 110000)"
    assert 0 < smoe <= 2_048, f"small_moe_proxy text out of bounds: {smoe} B"
    print(f"PROBE TEXT: small_moe={smoe} B, flush_64k={s64} B, flush_113k={s113} B", flush=True)


def load_probe(libdir: Path, check_elf: bool) -> C.CDLL:
    so_path = libdir / "libtext_probe.so"
    if not so_path.is_file():
        so_path = libdir.parents[1] / "r8-base" / libdir.name / "libtext_probe.so"
    verify_probe_text_sizes(so_path, check_elf)
    lib = C.CDLL(str(so_path))
    lib.probe_small_moe.argtypes = [C.c_void_p, C.c_uint64, C.c_void_p, C.c_uint64, C.c_void_p]
    lib.probe_small_moe.restype = C.c_int32
    lib.probe_flush_64k.argtypes = [C.c_void_p, C.c_uint32, C.c_uint32, C.c_void_p]
    lib.probe_flush_64k.restype = C.c_int32
    lib.probe_flush_113k.argtypes = [C.c_void_p, C.c_uint32, C.c_uint32, C.c_void_p]
    lib.probe_flush_113k.restype = C.c_int32
    return lib


def q5_rooms(mk, rng: np.random.Generator, n: int, k: int) -> tuple[Room, Room, Room]:
    c = rng.integers(0, 256, size=(n, k // 2), dtype=np.uint8)
    h = rng.integers(0, 2**32, size=(n, k // 32), dtype=np.uint32)
    s = np.empty((n, k // 32, 2), dtype=np.float16)
    step = rng.uniform(0.002, 0.008, size=(n, k // 32)).astype(np.float16)
    s[..., 0] = step
    s[..., 1] = (-15.5 * step).astype(np.float16)
    return mk(c), mk(h), mk(s)


def make_next_half(rng: np.random.Generator) -> np.ndarray:
    """Realistic Half layout (common/balance.cuh): fn[24,4,H] FP32, scale[3] FP32, base[24] FP32, norm[H] BF16."""
    buf = np.zeros(NEXT_BYTES, dtype=np.uint8)
    fn_bytes = 24 * 4 * H * 4
    buf[:fn_bytes] = (rng.standard_normal(24 * 4 * H).astype(np.float32) * 0.05).view(np.uint8)
    scale = rng.uniform(0.05, 0.25, size=3).astype(np.float32)
    base = rng.standard_normal(24).astype(np.float32) * 0.5
    norm_f32 = rng.uniform(0.5, 1.5, size=H).astype(np.float32)
    norm_bf16 = (norm_f32.view(np.uint32) >> 16).astype(np.uint16)
    buf[fn_bytes : fn_bytes + 12] = scale.view(np.uint8)
    buf[fn_bytes + 256 : fn_bytes + 256 + 96] = base.view(np.uint8)
    buf[fn_bytes + 512 : fn_bytes + 512 + 2 * H] = norm_bf16.view(np.uint8)
    return buf


def make_target_ids(offset: int) -> np.ndarray:
    """24 distinct experts in [offset, offset + 23] across 6 rows (realistic 24/36 decode sharing)."""
    base = np.array(
        [
            [0, 1, 2, 3, 4, 5],
            [0, 1, 6, 7, 8, 9],
            [0, 2, 10, 11, 12, 13],
            [1, 3, 14, 15, 16, 17],
            [2, 4, 18, 19, 20, 21],
            [3, 5, 6, 7, 22, 23],
        ],
        dtype=np.int32,
    )
    return base + offset


def make_bf16_router_for(
    rng: np.random.Generator, target_ids: np.ndarray, x_layer: np.ndarray, x_e0: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Build BF16 router [384, H] + FP32 bias selecting exact `target_ids` for both `x_layer` (A) and `x_e0` (E0)."""
    w = (rng.standard_normal((384, H)) * 0.002).astype(np.float32)
    bias = np.full(384, -100.0, dtype=np.float32)
    offset = int(target_ids.min())
    X = np.vstack([x_layer, x_e0]).astype(np.float64)  # (12, H)
    want = np.full((12, 24), -5.0, dtype=np.float64)
    for r in range(ROWS):
        for p in range(6):
            local = int(target_ids[r, p]) - offset
            want[r, local] = 12.0 - 1.5 * p
            want[ROWS + r, local] = 12.0 - 1.5 * p
    G = X @ X.T + 1e-3 * np.eye(12, dtype=np.float64)
    coef = np.linalg.solve(G, want)  # (12, 24)
    w[offset : offset + 24] = (coef.T @ X).astype(np.float32)
    bias[offset : offset + 24] = 0.0
    bf16 = (w.view(np.uint32) >> 16).astype(np.uint16)
    return bf16, bias


def finite_no_empty_fp16(rng: np.random.Generator, shape: tuple[int, ...], scale: float) -> np.ndarray:
    arr = (rng.standard_normal(shape) * scale).astype(np.float16).view(np.uint16)
    arr[arr == EMPTY_U16] = 0x3C00
    return np.ascontiguousarray(arr)


def alloc_tiled_bank(card: Card, slice_arr: np.ndarray, n_slices: int) -> int:
    """Allocate n_slices * slice_arr.nbytes on GPU and D2D-tile slice_arr across all slices."""
    ptr = C.c_uint64()
    per = slice_arr.nbytes
    card("cuMemAlloc", C.byref(ptr), C.c_size_t(n_slices * per))
    card("cuMemcpyHtoD", C.c_uint64(ptr.value), slice_arr.ctypes.data_as(C.c_void_p), C.c_size_t(per))
    for sl in range(1, n_slices):
        card("cuMemcpyDtoDAsync_v2", C.c_uint64(ptr.value + sl * per), C.c_uint64(ptr.value), C.c_size_t(per), card.queue)
    return ptr.value


def time_pair_steady(card: Card, label: str, old_calls: list, new_calls: list, denom: int, reps: int = 3, laps: int = 24, warm_s: float = 2.0) -> None:
    """Warm for ~warm_s seconds, then run `laps` alternating turns of `reps` and report median paired gain and wins."""
    g0, e0 = build_graph(card, old_calls)
    g1, e1 = build_graph(card, new_calls)
    run0 = lambda: card("cuGraphLaunch", e0, card.queue)  # noqa: E731
    run1 = lambda: card("cuGraphLaunch", e1, card.queue)  # noqa: E731
    try:
        t_end = time.monotonic() + warm_s
        while time.monotonic() < t_end:
            for _ in range(10):
                run0()
                run1()
            card.wait()
        t0, t1 = [], []
        for lap in range(laps):
            if lap % 2 == 0:
                a = card.microseconds(run0, reps) / denom
                b = card.microseconds(run1, reps) / denom
            else:
                b = card.microseconds(run1, reps) / denom
                a = card.microseconds(run0, reps) / denom
            t0.append(a)
            t1.append(b)
        gains = [a - b for a, b in zip(t0, t1)]
        med0, med1, spread0 = statistics.median(t0), statistics.median(t1), max(t0) - min(t0)
        wins = sum(g > 0 for g in gains)
        print(
            f"TIME  {label}: {med0:.3f} -> {med1:.3f} us/L, med_gain={statistics.median(gains):+.3f} us "
            f"(wins={wins}/{laps}, base_spread={spread0:.3f}, min_gain={min(gains):+.3f}, max_gain={max(gains):+.3f}, "
            f"all_win={wins == laps}, beats_spread={all(g > spread0 for g in gains)})",
            flush=True,
        )
    finally:
        card("cuGraphExecDestroy", e0)
        card("cuGraphDestroy", g0)
        card("cuGraphExecDestroy", e1)
        card("cuGraphDestroy", g1)


def time_graphs(card: Card, graphs: list[tuple[str, C.c_void_p]], denom: int, reps: int = 6, laps: int = 12) -> dict[str, list[float]]:
    for _, ex in graphs:
        for _ in range(6):
            card("cuGraphLaunch", ex, card.queue)
    card.wait()
    out: dict[str, list[float]] = {name: [] for name, _ in graphs}
    for lap in range(laps):
        order = graphs if lap % 2 == 0 else list(reversed(graphs))
        for name, ex in order:
            t = card.microseconds(lambda e=ex: card("cuGraphLaunch", e, card.queue), reps) / denom
            out[name].append(t)
    return out


def main() -> None:
    libdir = Path(sys.argv[1]).resolve()
    do_times = "--times" in sys.argv[2:]
    base_dir = (libdir.parents[1] / "r8-base" / libdir.name).resolve()
    has_base = base_dir.is_dir() and base_dir != libdir
    prev_dir = (libdir.parents[1] / "r8-prev" / libdir.name).resolve()
    has_prev = prev_dir.is_dir() and prev_dir != libdir and prev_dir != base_dir

    card = Card(0)
    print(f"GPU: {card.name} | lib={libdir} | base={'yes' if has_base else 'self'} | prev={'yes' if has_prev else 'no'}", flush=True)
    attn = Kind(card, libdir, "attention")
    links = Kind(card, libdir, "links")
    experts = Kind(card, libdir, "experts")
    base_attn = Kind(card, base_dir, "attention") if has_base else None
    base_links = Kind(card, base_dir, "links") if has_base else None
    base_experts = Kind(card, base_dir, "experts") if has_base else None
    prev_attn = Kind(card, prev_dir, "attention") if has_prev else None
    prev_links = Kind(card, prev_dir, "links") if has_prev else None
    prev_experts = Kind(card, prev_dir, "experts") if has_prev else None
    probe = load_probe(libdir, do_times)
    rng = np.random.default_rng(20270101)

    rooms: list[Room] = []
    raw_ptrs: list[int] = []
    mk = lambda arr: (rooms.append(Room(card, np.ascontiguousarray(arr))), rooms[-1])[1]  # noqa: E731

    try:
        # Shared working buffers (activations, scratch, mailboxes)
        status_r = mk(np.zeros(256, np.uint8))
        status_u32_r = mk(np.zeros(1, np.uint32))
        sink_r = mk(np.zeros(1, np.uint32))
        hidden0_host = (rng.standard_normal((ROWS, H)) * 0.25).astype(np.float16)
        hidden0_r = mk(hidden0_host)
        hidden_r = mk(np.zeros((ROWS, H), np.float16))
        low_r = mk(np.zeros((ROWS, 1280), np.float16))
        raw_r = mk(np.zeros((ROWS, 512), np.float16))
        q_r = mk(np.zeros((ROWS, 8192), np.float16))
        seen_r = mk(np.zeros((ROWS, 8192), np.float16))
        mid_r = mk(np.zeros((ROWS, 2048), np.float16))
        part_r = mk(np.zeros((ROWS, H), np.float16))
        wide0_r = mk((rng.standard_normal((ROWS, 4, H)) * 0.25).astype(np.float32))
        wide_r = mk(np.zeros((ROWS, 4, H), np.float32))
        pre0_r = mk(np.full((ROWS, 4), 0.25, np.float32))
        pre_r = mk(np.full((ROWS, 4), 0.25, np.float32))
        mix0_r = mk(np.full((ROWS, 20), 0.1, np.float32))
        mix_r = mk(np.full((ROWS, 20), 0.1, np.float32))
        sums0_r = mk(np.zeros((ROWS, 80, 32), np.float32))
        sums_r = mk(np.zeros((ROWS, 80, 32), np.float32))
        told0_r = mk(np.zeros((60, 64), np.uint32))
        told_r = mk(np.zeros((60, 64), np.uint32))

        # Split mailboxes: rank 0 fills cols 0..447, peers 1..3 pre-filled with distinct finite FP16 in cols 448..1791
        split_ready = finite_no_empty_fp16(rng, (ROWS, 1792), 0.15)
        split_ready[:, :448] = EMPTY_U16
        split_ready_r = mk(split_ready)
        split_boxes = [mk(np.full((ROWS, 1792), EMPTY_U16, np.uint16)) for _ in range(4)]

        # Settle mailboxes: distinct zero-mean FP16 per row & peer so settle preserves 6 distinct rows in hidden
        mail_ready = np.full((2, 4, ROWS, H), EMPTY_U16, np.uint16)
        for bank in (0, 1):
            for peer in (1, 2, 3):
                mail_ready[bank, peer] = finite_no_empty_fp16(rng, (ROWS, H), 0.12)
        mail_ready_r = mk(mail_ready.view(np.uint32).reshape(-1))
        settle_mails = [mk(np.full(MAIL_BYTES // 4, EMPTY_U32, np.uint32)) for _ in range(4)]

        # Attention mixed buffers
        ring0_r = mk((rng.standard_normal((256, 512)) * 0.1).astype(np.float16))
        ring_r = mk(np.zeros((256, 512), np.float16))
        pos_r = mk(np.arange(1000, 1000 + ROWS, dtype=np.uint64))
        valid_r = mk(np.ones(ROWS, np.uint8))
        sink_attn_r = mk(np.zeros(16, np.float32))
        angles_r = mk(rng.uniform(-1.0, 1.0, size=(ROWS, 64)).astype(np.float32))
        chosen_r = mk(np.tile(np.arange(512, dtype=np.int32), (ROWS, 1)))
        scores_r = mk(np.full((ROWS, 16, 640), 0xFFFFFFFF, np.uint32))
        taken_r = mk(np.zeros((ROWS, 2, 4), np.uint32))
        made_r = mk(np.zeros((7, 512), np.float16))
        knorm_r = mk(np.ones(512, np.float32))
        qnorm_r = mk(np.ones(1280, np.float32))

        # 384-expert routed pool (1.80 GB total): 32 realistic experts tiled across 12 disjoint slices on GPU
        up_sl = rng.integers(0, 256, size=(32, 1152, 2560), dtype=np.uint8)
        us_sl = rng.integers(115, 121, size=(32, 1152, 160), dtype=np.uint8)
        dn_sl = rng.integers(0, 256, size=(32, H, 288), dtype=np.uint8)
        ds_sl = rng.integers(115, 121, size=(32, H, 18), dtype=np.uint8)
        up_ptr = alloc_tiled_bank(card, up_sl, N_LAYERS)
        us_ptr = alloc_tiled_bank(card, us_sl, N_LAYERS)
        dn_ptr = alloc_tiled_bank(card, dn_sl, N_LAYERS)
        ds_ptr = alloc_tiled_bank(card, ds_sl, N_LAYERS)
        raw_ptrs.extend([up_ptr, us_ptr, dn_ptr, ds_ptr])
        up_total_bytes = N_LAYERS * up_sl.nbytes

        scores_moe_r = mk(np.zeros((5, ROWS, 384), np.float32))
        weights_moe_r = mk(np.full((ROWS, 6), 1.0 / 6.0, np.float32))
        ids_moe_r = mk(np.zeros((ROWS, 6), np.int32))
        jobs_moe_r = mk(np.zeros((37, 4), np.uint32))
        work_moe_r = mk(np.zeros(64, np.uint32))
        middle_moe_r = mk(np.zeros((42, 1152), np.float16))
        routes_moe_r = mk(np.zeros((ROWS * 6, H), np.float16))
        shared_moe_r = mk(np.zeros((ROWS, H), np.float16))
        card.wait()

        def reset_state() -> None:
            card("cuMemcpyDtoDAsync_v2", C.c_uint64(hidden_r.at), C.c_uint64(hidden0_r.at), C.c_size_t(hidden0_r.bytes), card.queue)
            card("cuMemcpyDtoDAsync_v2", C.c_uint64(wide_r.at), C.c_uint64(wide0_r.at), C.c_size_t(wide0_r.bytes), card.queue)
            card("cuMemcpyDtoDAsync_v2", C.c_uint64(pre_r.at), C.c_uint64(pre0_r.at), C.c_size_t(pre0_r.bytes), card.queue)
            card("cuMemcpyDtoDAsync_v2", C.c_uint64(mix_r.at), C.c_uint64(mix0_r.at), C.c_size_t(mix0_r.bytes), card.queue)
            card("cuMemcpyDtoDAsync_v2", C.c_uint64(ring_r.at), C.c_uint64(ring0_r.at), C.c_size_t(ring0_r.bytes), card.queue)
            card("cuMemcpyDtoDAsync_v2", C.c_uint64(sums_r.at), C.c_uint64(sums0_r.at), C.c_size_t(sums0_r.bytes), card.queue)
            card("cuMemcpyDtoDAsync_v2", C.c_uint64(told_r.at), C.c_uint64(told0_r.at), C.c_size_t(told0_r.bytes), card.queue)

        def refill_split() -> None:
            card("cuMemcpyDtoDAsync_v2", C.c_uint64(split_boxes[0].at), C.c_uint64(split_ready_r.at), C.c_size_t(split_ready_r.bytes), card.queue)

        def refill_settle() -> None:
            card("cuMemcpyDtoDAsync_v2", C.c_uint64(settle_mails[0].at), C.c_uint64(mail_ready_r.at), C.c_size_t(mail_ready_r.bytes), card.queue)

        # Build 12 disjoint layers of weights
        layer_weights = []
        for L in range(N_LAYERS):
            qa_r = mk(rng.integers(0, 256, size=(1280, H), dtype=np.uint8))
            qas_r = mk(rng.uniform(0.005, 0.02, size=(1280, 160, 2)).astype(np.float16))
            kv_r = mk(rng.integers(0, 256, size=(512, H), dtype=np.uint8))
            kvs_r = mk(rng.uniform(0.005, 0.02, size=(512, 160, 2)).astype(np.float16))
            qc, qh, qs = q5_rooms(mk, rng, 8192, 1280)
            cache_r = mk(rng.integers(1, 118, size=(1024, 356), dtype=np.uint8))
            gc0, gh0, gs0 = q5_rooms(mk, rng, 1024, 4096)
            gc1, gh1, gs1 = q5_rooms(mk, rng, 1024, 4096)
            bc, bh, bs = q5_rooms(mk, rng, H, 2048)
            half_attn_r = mk(make_next_half(rng))
            half_ffn_r = mk(make_next_half(rng))

            sc0, sh0, ss0 = q5_rooms(mk, rng, 576, 5120)
            sc1, sh1, ss1 = q5_rooms(mk, rng, 576, 5120)
            low_m_r = mk(rng.integers(0, 2**32, size=(160, 18, 32, 4), dtype=np.uint32))
            step_m_r = mk(rng.uniform(0.001, 0.01, size=(160, 18, 32, 2)).astype(np.float32))
            top_m_r = mk(rng.integers(0, 2**32, size=(160, 18, 32), dtype=np.uint32))
            router_r = mk(np.zeros((384, H), dtype=np.uint16))
            bias_r = mk(np.zeros(384, dtype=np.float32))
            layer_weights.append(
                dict(
                    qa_r=qa_r, qas_r=qas_r, kv_r=kv_r, kvs_r=kvs_r, qc=qc, qh=qh, qs=qs,
                    cache_r=cache_r, gc0=gc0, gh0=gh0, gs0=gs0, gc1=gc1, gh1=gh1, gs1=gs1,
                    bc=bc, bh=bh, bs=bs, half_attn_r=half_attn_r, half_ffn_r=half_ffn_r,
                    sc0=sc0, sh0=sh0, ss0=ss0, sc1=sc1, sh1=sh1, ss1=ss1,
                    low_m_r=low_m_r, step_m_r=step_m_r, top_m_r=top_m_r,
                    router_r=router_r, bias_r=bias_r,
                )
            )

        def make_layer_doors(k_attn: Kind, k_links: Kind, k_experts: Kind, w: dict) -> tuple:
            op_split = k_attn.door(
                "latent_split", status=status_u32_r, rows=ROWS, rank=0, hidden=hidden_r,
                qa=w["qa_r"], qa_scale=w["qas_r"], kv=w["kv_r"], kv_scale=w["kvs_r"], norm=qnorm_r,
                box0=split_boxes[0], box1=split_boxes[1], box2=split_boxes[2], box3=split_boxes[3],
                low=low_r, raw=raw_r,
            )
            op_query = k_attn.door("latent_query", hidden=low_r, codes0=w["qc"], high0=w["qh"], scale0=w["qs"], output=q_r)
            op_mixed = k_attn.door(
                "latent_mixed", status=status_u32_r, query=q_r, raw=raw_r, norm=knorm_r, ring=ring_r,
                positions=pos_r, valid=valid_r, sink=sink_attn_r, angles=angles_r,
                groups=1024, ratio=2, chosen=chosen_r, cache=w["cache_r"],
                scores=scores_r, taken=taken_r, made=made_r, output=seen_r,
                late=ROWS, sums=sums_r, half=w["half_attn_r"], pre=pre_r, mix=mix_r,
            )
            op_groups = k_attn.door(
                "latent_groups", hidden=seen_r, codes0=w["gc0"], high0=w["gh0"], scale0=w["gs0"],
                codes1=w["gc1"], high1=w["gh1"], scale1=w["gs1"], output=mid_r,
            )
            op_back = k_attn.door(
                "latent_back", hidden=mid_r, codes0=w["bc"], high0=w["bh"], scale0=w["bs"], output=part_r,
            )
            op_settle_a = k_links.door(
                "six_settle", rows=ROWS, rank=0, status=status_r,
                mail0=settle_mails[0], mail1=settle_mails[1], mail2=settle_mails[2], mail3=settle_mails[3],
                part=part_r, routes=None, weights=None, mix=mix_r, pre=pre_r, next=w["half_ffn_r"],
                wide=wide_r, hidden=hidden_r, sums=sums_r, told=told_r,
            )
            op_moe = k_experts.door(
                "six_moe", status=status_u32_r, rows=ROWS, hidden=hidden_r, router=w["router_r"], bias=w["bias_r"],
                sums=sums_r, half=w["half_ffn_r"], pre=pre_r, mix=mix_r,
                up=up_ptr, up_scale=us_ptr, down=dn_ptr, down_scale=ds_ptr,
                codes0=w["sc0"], high0=w["sh0"], scale0=w["ss0"], codes1=w["sc1"], high1=w["sh1"], scale1=w["ss1"],
                low=w["low_m_r"], step=w["step_m_r"], top=w["top_m_r"],
                scores=scores_moe_r, weights=weights_moe_r, ids=ids_moe_r, jobs=jobs_moe_r,
                work=work_moe_r, middle=middle_moe_r, routes=routes_moe_r, shared=shared_moe_r,
            )
            op_settle_e = k_links.door(
                "six_settle", rows=ROWS, rank=0, status=status_r,
                mail0=settle_mails[0], mail1=settle_mails[1], mail2=settle_mails[2], mail3=settle_mails[3],
                part=shared_moe_r, routes=routes_moe_r, weights=weights_moe_r, mix=mix_r, pre=pre_r, next=w["half_attn_r"],
                wide=wide_r, hidden=hidden_r, sums=sums_r, told=told_r,
            )
            return op_split, op_query, op_mixed, op_groups, op_back, op_settle_a, op_moe, op_settle_e

        expert_total_bytes = 1152 * 2560 + 1152 * 160 + H * 288 + H * 18  # 4,700,160 B per routed expert
        shared_total_bytes = 2 * (576 * 5120 * 3 // 4) + (160 * 18 * 32 * 28)
        router_bytes = 384 * H * 2

        ours_layers = [make_layer_doors(attn, links, experts, w) for w in layer_weights]
        base_layers = [make_layer_doors(base_attn, base_links, base_experts, w) for w in layer_weights] if has_base else None
        prev_layers = [make_layer_doors(prev_attn, prev_links, prev_experts, w) for w in layer_weights] if has_prev else None

        # Verify all 12 layers on ours: fit each layer's BF16 router to exact 24 distinct experts for both A and E0.
        reset_state()
        moe_bytes_per_layer: list[tuple[int, int]] = []
        target_per_layer: list[np.ndarray] = []
        for L, (op_split, op_query, op_mixed, op_groups, op_back, op_settle_a, op_moe, op_settle_e) in enumerate(ours_layers):
            refill_split(); op_split(); op_query(); op_mixed(); op_groups(); op_back()
            refill_settle(); op_settle_a()
            card.wait()
            x_after_attn = hidden_r.get()
            target = make_target_ids(32 * L)
            target_per_layer.append(target)
            r_bf16, b_f32 = make_bf16_router_for(rng, target, x_after_attn, hidden0_host)
            layer_weights[L]["router_r"].put(r_bf16)
            layer_weights[L]["bias_r"].put(b_f32)
            op_moe(); refill_settle(); op_settle_e()
            card.wait()
            f_u32 = int(status_u32_r.get()[0])
            f_box = struct.unpack("<I", status_r.get().tobytes()[:4])[0]
            assert f_u32 == 0 and f_box == 0, f"layer {L} fault: u32={f_u32} box={f_box}"
            ids = ids_moe_r.get()
            assert np.array_equal(ids, target), f"layer {L} A ids mismatch:\n{ids}\nvs\n{target}"
            uniq = len(np.unique(ids))
            assert uniq >= 20, f"layer {L} only chose {uniq} distinct experts (< 20)"
            read_bytes = (router_bytes + shared_total_bytes + uniq * expert_total_bytes) // 16 * 16
            moe_bytes_per_layer.append((uniq, read_bytes))

        # Confirm E0 (hidden0_r) selects the exact same 24 distinct experts on every layer.
        hidden_r.put(hidden0_host)
        for L, (_, _, _, _, _, _, op_moe, _) in enumerate(ours_layers):
            op_moe()
            card.wait()
            ids_e0 = ids_moe_r.get()
            assert np.array_equal(ids_e0, target_per_layer[L]), f"layer {L} E0 ids mismatch:\n{ids_e0}"
        # Confirm a clean replay of A selects the exact same 24 distinct experts on every layer.
        reset_state()
        for L, (op_split, op_query, op_mixed, op_groups, op_back, op_settle_a, op_moe, op_settle_e) in enumerate(ours_layers):
            refill_split(); op_split(); op_query(); op_mixed(); op_groups(); op_back()
            refill_settle(); op_settle_a(); op_moe(); refill_settle(); op_settle_e()
            card.wait()
            assert np.array_equal(ids_moe_r.get(), target_per_layer[L]), f"layer {L} replay A ids mismatch"

        ours_final = {
            "hidden": hidden_r.get(), "wide": wide_r.get(), "low": low_r.get(), "raw": raw_r.get(),
            "q": q_r.get(), "seen": seen_r.get(), "mid": mid_r.get(), "part": part_r.get(),
            "ids": ids_moe_r.get(), "weights": weights_moe_r.get(),
            "routes": routes_moe_r.get(), "shared": shared_moe_r.get(),
            "ring": ring_r.get(), "made": made_r.get(),
        }
        for name, arr in ours_final.items():
            if np.issubdtype(arr.dtype, np.floating):
                assert np.isfinite(arr).all(), f"ours {name} has non-finite values"

        if base_layers is not None:
            reset_state()
            for L, (op_split, op_query, op_mixed, op_groups, op_back, op_settle_a, op_moe, op_settle_e) in enumerate(base_layers):
                refill_split(); op_split(); op_query(); op_mixed(); op_groups(); op_back()
                refill_settle(); op_settle_a(); op_moe(); refill_settle(); op_settle_e()
            card.wait()
            assert int(status_u32_r.get()[0]) == 0 and struct.unpack("<I", status_r.get().tobytes()[:4])[0] == 0
            base_final = {
                "hidden": hidden_r.get(), "wide": wide_r.get(), "low": low_r.get(), "raw": raw_r.get(),
                "q": q_r.get(), "seen": seen_r.get(), "mid": mid_r.get(), "part": part_r.get(),
                "ids": ids_moe_r.get(), "weights": weights_moe_r.get(),
                "routes": routes_moe_r.get(), "shared": shared_moe_r.get(),
                "ring": ring_r.get(), "made": made_r.get(),
            }
            for name in ours_final:
                assert_same_bytes(f"12-layer {name}", ours_final[name], base_final[name])

        avg_uniq = statistics.mean(u for u, _ in moe_bytes_per_layer)
        min_uniq = min(u for u, _ in moe_bytes_per_layer)
        max_uniq = max(u for u, _ in moe_bytes_per_layer)
        avg_mb = statistics.mean(b for _, b in moe_bytes_per_layer) / 1e6
        print(
            f"PASS  12 cold layers verified (0 faults, {min_uniq}..{max_uniq} avg {avg_uniq:.1f} distinct experts = {avg_mb:.2f} MB/layer"
            + (", bit-for-bit == r8-base)" if base_layers is not None else ")"),
            flush=True,
        )

        if not do_times:
            return

        # Build Form A call lists (and diagnostic probe ops)
        calls_a_ours: list = [reset_state]
        for (op_split, op_query, op_mixed, op_groups, op_back, op_settle_a, op_moe, op_settle_e) in ours_layers:
            calls_a_ours.extend([refill_split, op_split, op_query, op_mixed, op_groups, op_back, refill_settle, op_settle_a, op_moe, refill_settle, op_settle_e])

        if base_layers is not None:
            calls_a_base: list = [reset_state]
            for (op_split, op_query, op_mixed, op_groups, op_back, op_settle_a, op_moe, op_settle_e) in base_layers:
                calls_a_base.extend([refill_split, op_split, op_query, op_mixed, op_groups, op_back, refill_settle, op_settle_a, op_moe, refill_settle, op_settle_e])
            time_pair_steady(card, "A_pair (r8-base vs new, 12 cold layers)", calls_a_base, calls_a_ours, N_LAYERS, reps=3, laps=24, warm_s=2.0)

        if prev_layers is not None:
            calls_a_prev: list = [reset_state]
            for (op_split, op_query, op_mixed, op_groups, op_back, op_settle_a, op_moe, op_settle_e) in prev_layers:
                calls_a_prev.extend([refill_split, op_split, op_query, op_mixed, op_groups, op_back, refill_settle, op_settle_a, op_moe, refill_settle, op_settle_e])
            time_pair_steady(card, "A_inc  (r8-prev vs new, 12 cold layers)", calls_a_prev, calls_a_ours, N_LAYERS, reps=3, laps=24, warm_s=2.0)

        # Owner's diagnostic graphs (A, B, C, P, S, E0, E1, F64, F113, G) on ours
        graphs: dict[str, list] = {n: [] for n in ("A", "B", "C", "P", "S", "E0", "E1", "F64", "F113", "G")}
        def reset_hidden() -> None:
            card("cuMemcpyDtoDAsync_v2", C.c_uint64(hidden_r.at), C.c_uint64(hidden0_r.at), C.c_size_t(hidden0_r.bytes), card.queue)

        graphs["A"].append(reset_state)
        graphs["B"].append(reset_state)
        graphs["C"].append(reset_state)
        graphs["P"].append(reset_state)
        graphs["E0"].append(reset_hidden)
        graphs["E1"].append(reset_hidden)
        max_rb = max(b for _, b in moe_bytes_per_layer)
        slice_stride = ((up_total_bytes - max_rb) // max(N_LAYERS - 1, 1)) // 16 * 16
        for L, (op_split, op_query, op_mixed, op_groups, op_back, op_settle_a, op_moe, op_settle_e) in enumerate(ours_layers):
            _, read_bytes = moe_bytes_per_layer[L]
            slice_ptr = up_ptr + L * slice_stride
            op_small = (
                lambda ptr=slice_ptr, rb=read_bytes: probe.probe_small_moe(
                    C.c_void_p(ptr), C.c_uint64(rb), C.c_void_p(routes_moe_r.at), C.c_uint64(routes_moe_r.bytes), card.queue
                )
            )
            op_f64 = lambda s=L: probe.probe_flush_64k(C.c_void_p(sink_r.at), C.c_uint32(1664525 + s), C.c_uint32(1013904223 + 3 * s), card.queue)  # noqa: E731
            op_f113 = lambda s=L: probe.probe_flush_113k(C.c_void_p(sink_r.at), C.c_uint32(1664525 + s), C.c_uint32(1013904223 + 3 * s), card.queue)  # noqa: E731
            half = [refill_split, op_split, op_query, op_mixed, op_groups, op_back, refill_settle, op_settle_a]
            end = [refill_settle, op_settle_e]
            graphs["A"] += [*half, op_moe, *end]
            graphs["B"] += [*half, op_small, *end]
            graphs["C"] += [*half, op_small, op_f64, *end]
            graphs["P"] += [*half, *end]
            graphs["S"] += [op_small]
            graphs["E0"] += [op_moe]
            graphs["E1"] += [op_moe, op_f113]
            graphs["F64"] += [op_f64]
            graphs["F113"] += [op_f113]
            graphs["G"] += [op_f64, op_f113]

        built = {n: build_graph(card, c) for n, c in graphs.items()}
        try:
            r = time_graphs(card, [(n, built[n][1]) for n in built], N_LAYERS, reps=6, laps=12)
            med = statistics.median
            for n in built:
                print(f"TIME  {n:5s} {med(r[n]):8.3f} us/L (spread {max(r[n]) - min(r[n]):.3f})", flush=True)

            def say(name, f):
                laps = [f(i) for i in range(12)]
                print(f"RESULT {name}: {med(laps):+.2f} us/L (laps {min(laps):+.2f} to {max(laps):+.2f})", flush=True)

            say("whole, one way    (A - B) - (E0 - S)", lambda i: (r["A"][i] - r["B"][i]) - (r["E0"][i] - r["S"][i]))
            say("whole, other way  (C - B) + (E1 - E0) - G", lambda i: (r["C"][i] - r["B"][i]) + (r["E1"][i] - r["E0"][i]) - r["G"][i])
            say("whole with the data's L2   A - P - E0", lambda i: r["A"][i] - r["P"][i] - r["E0"][i])
            say("data's L2 alone   B - P - S", lambda i: r["B"][i] - r["P"][i] - r["S"][i])
            say("attention, at most (C - B) - F64", lambda i: (r["C"][i] - r["B"][i]) - r["F64"][i])
            say("experts, at most   (E1 - E0) - F113", lambda i: (r["E1"][i] - r["E0"][i]) - r["F113"][i])
            say("the flushers' own fetching  G - F64 - F113", lambda i: r["G"][i] - r["F64"][i] - r["F113"][i])
        finally:
            for g, ex in built.values():
                card("cuGraphExecDestroy", ex)
                card("cuGraphDestroy", g)
    finally:
        for rm in rooms:
            rm.free()
        for ptr in raw_ptrs:
            card("cuMemFree", C.c_uint64(ptr))


if __name__ == "__main__":
    main()
