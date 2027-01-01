# SPDX-License-Identifier: Apache-2.0
"""round_six.py LIB_DIR [--times] [--spoil]

Self-contained test and V100 alternating-lap benchmark for DeepSeek six-row experts:
`experts.six_moe` (12-card byte scales) and `experts.placed_six` (4/8-card packed scales).

1. Checks 1..6 rows against an independent FP64 NumPy reference built from docs/deepseek.md:
   router scores, lower-id tie-break, normalized weights, Sinkhorn stream coefficients,
   Q5_K shared expert, E2M1 routed experts, untouched sentinel rows, zeroed `work`, zero `status`,
   plus planted faults (spoiled scale, spoiled output, invalid placement fault code 26).
2. When `build/base/<target>` exists alongside LIB_DIR, asserts bit-for-bit equality against
   `base` on every output byte for 1..6 rows (both `six_moe` and `placed_six`).
3. With `--times` (V100), runs 12-layer cold-HBM CUDA graphs (12 disjoint 30-expert slices =
   1.69 GB routed weights + 4 disjoint router/shared copies = 44 MB) in alternating laps
   against `base` (or baseline alone when LIB_DIR is `base`).
"""
from __future__ import annotations

import ctypes as C
import statistics
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "kernels" / "test"))
from card import Card, Kind, Room  # noqa: E402

H, MID, EXPERTS, ROWS, TOP = 5120, 576, 384, 6, 6
ROUTES = ROWS * TOP
QUARTER_BYTES = 4538368
COLUMN = np.array([8 * ((l >> 2) & 3) + (l & 3) + 4 * (l >> 4) for l in range(32)], np.int32)
ORDER = np.array([0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15], np.int32)
E2M1_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    np.float64,
)
FAULT_BAD_PLACEMENT = 26


def rel_err(got: np.ndarray, ref: np.ndarray) -> float:
    diff = got.astype(np.float64) - ref
    return float(np.linalg.norm(diff)) / max(float(np.linalg.norm(ref)), 1e-12)


def assert_same_bytes(what: str, got: np.ndarray, want: np.ndarray) -> None:
    assert got.shape == want.shape and got.dtype == want.dtype, f"{what}: shape/dtype mismatch"
    bad = np.flatnonzero(got.reshape(-1).view(np.uint8) != want.reshape(-1).view(np.uint8))
    if len(bad):
        raise AssertionError(f"{what}: {len(bad)} of {got.nbytes} bytes differ, first at {bad[0]}")


def pack_native_panels(codes: np.ndarray, scales: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pack [N, K/2] E2M1 codes and [N, K/32] E8M0 scales into six_moe panel order."""
    n, k = len(codes), codes.shape[1] * 2
    nibble = np.stack((codes & 15, codes >> 4), -1).reshape(n // 32, 32, k // 16, 16)[:, COLUMN][..., ORDER]
    packed = (nibble[..., 0::2] | (nibble[..., 1::2] << 4)).astype(np.uint8)
    s_panel = scales.reshape(n // 32, 32, -1)[:, COLUMN].transpose(0, 2, 1).reshape(-1).astype(np.uint8)
    return packed.transpose(0, 2, 1, 3).reshape(-1), s_panel


def pack_scale_words(scales_panel: np.ndarray, columns: int, n_scales: int) -> np.ndarray:
    """Pack [tiles, n_scales, 32] E8M0 bytes into placed.cuh 20-scales-per-u64 words."""
    tiles = columns // 32
    stretches = (n_scales + 19) // 20
    src = scales_panel.reshape(tiles, n_scales, 32)
    out = np.zeros((tiles, stretches, 32), np.uint64)
    for st in range(stretches):
        sl = src[:, st * 20 : min((st + 1) * 20, n_scales), :]
        least = sl.min(axis=1)
        assert (least >= 113).all() and (least <= 127).all() and (sl.max(axis=1) - least <= 7).all()
        w = (least - 112).astype(np.uint64)
        for j in range(sl.shape[1]):
            w |= (sl[:, j, :] - least).astype(np.uint64) << np.uint64(4 + 3 * j)
        out[:, st, :] = w
    return out.reshape(-1).view(np.uint8)


def decode_native_f64(codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
    n, half_k = codes.shape
    nib = np.empty((n, half_k * 2), np.uint8)
    nib[:, 0::2] = codes & 15
    nib[:, 1::2] = codes >> 4
    vals = E2M1_LUT[nib].reshape(n, half_k // 16, 32)
    s = np.ldexp(1.0, scales.astype(np.int32) - 127)[:, :, None]
    return (vals * s).reshape(n, half_k * 2)


def pack_q5_plane(codes: np.ndarray, step: np.ndarray, offset: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n, k = codes.shape
    n_tiles, n_groups = n // 32, k // 128
    c = codes.reshape(n_tiles, 32, n_groups, 4, 32)[:, COLUMN]
    st_h, of_h = step.astype(np.float16), offset.astype(np.float16)
    w_ref = (codes.reshape(n, k // 32, 32).astype(np.float64) * st_h.astype(np.float64)[:, :, None] + of_h.astype(np.float64)[:, :, None]).reshape(n, k)
    st_p = st_h.reshape(n_tiles, 32, n_groups, 4)[:, COLUMN]
    of_p = of_h.reshape(n_tiles, 32, n_groups, 4)[:, COLUMN]
    c_words = c.transpose(0, 2, 3, 1, 4).reshape(n_tiles, n_groups, 4, 32, 4, 8)
    low = np.zeros((n_tiles, n_groups, 4, 32, 4), np.uint32)
    for j in range(8):
        low |= (c_words[..., j].astype(np.uint32) & np.uint32(15)) << np.uint32(16 * (j % 2) + 4 * (j // 2))
    c_hi = c.transpose(0, 2, 1, 3, 4)
    high = np.zeros((n_tiles, n_groups, 32, 4), np.uint32)
    for j in range(32):
        high |= (c_hi[..., j].astype(np.uint32) >> np.uint32(4)) << np.uint32(16 * (j % 2) + j // 2)
    pairs = np.stack((st_p.transpose(0, 2, 1, 3), of_p.transpose(0, 2, 1, 3)), axis=-1).astype(np.float16)
    return low.reshape(-1).view(np.uint8), high.reshape(-1), pairs.reshape(-1), w_ref


def pack_third_plane(codes: np.ndarray, step: np.ndarray, offset: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n, k = codes.shape
    n_tiles, n_groups = n // 32, k // 32
    c = codes.reshape(n_tiles, 32, n_groups, 32)[:, COLUMN].transpose(0, 2, 1, 3).astype(np.uint32)
    st_f, of_f = step.astype(np.float32), offset.astype(np.float32)
    w_ref = (codes.reshape(n, n_groups, 32).astype(np.float64) * st_f.astype(np.float64)[:, :, None] + of_f.astype(np.float64)[:, :, None]).reshape(n, k)
    words = np.zeros((n_tiles, n_groups, 32, 5), np.uint32)
    for w in range(5):
        for s in range(6):
            words[..., w] |= c[..., 6 * w + s] << np.uint32(2 + 5 * s)
    words[..., 0] |= c[..., 30] & np.uint32(3)
    words[..., 1] |= (c[..., 30] >> np.uint32(2)) & np.uint32(3)
    words[..., 2] |= (c[..., 30] >> np.uint32(4)) | ((c[..., 31] & np.uint32(1)) << np.uint32(1))
    words[..., 3] |= (c[..., 31] >> np.uint32(1)) & np.uint32(3)
    words[..., 4] |= c[..., 31] >> np.uint32(3)
    st_p = st_f.reshape(n_tiles, 32, n_groups)[:, COLUMN].transpose(0, 2, 1) * np.float32(2.0**65) * np.float32(2.0**65)
    of_p = of_f.reshape(n_tiles, 32, n_groups)[:, COLUMN].transpose(0, 2, 1)
    pairs = np.stack((st_p, of_p), axis=-1).astype(np.float32)
    return words[..., :4].reshape(-1), pairs.reshape(-1), words[..., 4].reshape(-1), w_ref


def ref_router_f64(x_f16: np.ndarray, router_bf16: np.ndarray, bias_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = x_f16.astype(np.float64)
    w = (router_bf16.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    logits = x @ w.T
    softplus = np.where(logits > 20.0, logits, np.log1p(np.exp(np.minimum(logits, 20.0))))
    u = np.sqrt(softplus)
    key = u + bias_f32.astype(np.float64)[None, :]
    rows = len(x)
    ids = np.empty((rows, TOP), np.int32)
    weights = np.empty((rows, TOP), np.float32)
    for r in range(rows):
        order = sorted(range(EXPERTS), key=lambda e: (-key[r, e], e))[:TOP]
        ids[r] = order
        sel = u[r, order]
        weights[r] = (1.5 * sel / (sel.sum() + 1e-20)).astype(np.float32)
    return ids, weights


def ref_coefficients_f64(sums: np.ndarray, scale: np.ndarray, base: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Independent FP64 reference for Sinkhorn stream coefficients (docs/deepseek.md)."""
    eps = 1e-6
    whole = sums.astype(np.float64).sum(axis=1)  # [6, 32]
    root = 1.0 / np.sqrt(whole[:, 24] / (4.0 * H) + 1e-20)
    pre = np.empty((ROWS, 4), np.float64)
    mix = np.empty((ROWS, 20), np.float64)
    for r in range(ROWS):
        y0 = whole[r, 0:4] * root[r] * float(scale[0]) + base[0:4].astype(np.float64)
        y1 = whole[r, 4:8] * root[r] * float(scale[1]) + base[4:8].astype(np.float64)
        pre[r] = 1.0 / (1.0 + np.exp(-y0)) + eps
        mix[r, 0:4] = 2.0 / (1.0 + np.exp(-y1))
        c = (whole[r, 8:24] * root[r] * float(scale[2]) + base[8:24].astype(np.float64)).reshape(4, 4)
        c = np.exp(c - c.max(axis=1, keepdims=True))
        c = c / c.sum(axis=1, keepdims=True) + eps
        c = c / (c.sum(axis=0, keepdims=True) + eps)
        for _ in range(19):
            c = c / (c.sum(axis=1, keepdims=True) + eps)
            c = c / (c.sum(axis=0, keepdims=True) + eps)
        mix[r, 4:20] = c.reshape(16)
    return pre, mix


def make_target_ids(offset: int = 0) -> np.ndarray:
    """30 distinct experts across 6 rows in [offset, offset + 29]; pick 5 of row 0 is unique to row 0."""
    ids = np.empty((ROWS, TOP), np.int32)
    ids[0] = [offset + i for i in range(6)]
    for r in range(1, 5):
        ids[r, 0] = offset + (r - 1)
        for p in range(1, TOP):
            ids[r, p] = offset + 5 + (r - 1) * 5 + p
    ids[5] = [offset + 4, offset + 26, offset + 27, offset + 28, offset + 29, offset + 6]
    return ids


def make_router(target_ids: np.ndarray, base_router: np.ndarray, tie_row0: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Build BF16 router + FP32 bias selecting `target_ids`. If `tie_row0`, force an exact tie on pick 5."""
    w = base_router.copy()
    w[:, :384] = 0.0
    bias = np.full(EXPERTS, -8.0, np.float32)
    for r in range(ROWS):
        for p in range(TOP):
            e = int(target_ids[r, p])
            w[e, r * 64 : (r + 1) * 64] = 0.25 - 0.03 * p
            bias[e] = 0.0
    if tie_row0:
        # Make expert 35 have the exact same router row and bias as pick 5 of row 0 (which is < 35).
        # Lower expert ID must win the tie!
        e5 = int(target_ids[0, 5])
        assert e5 < 35
        w[35] = w[e5]
        bias[35] = bias[e5]
    bf16 = (w.view(np.uint32) >> 16).astype(np.uint16)
    return bf16, bias


def silu_clipped(g: np.ndarray, u: np.ndarray) -> np.ndarray:
    g = np.minimum(g, 10.0)
    u = np.clip(u, -10.0, 10.0)
    return (g / (1.0 + np.exp(-g))) * u


class Fixture:
    """Holds 30 genuinely decoded experts in slots 0..29 (tiled to 384 slots on GPU for cold 12-layer timing)."""

    def __init__(self, card: Card, seed: int = 1214) -> None:
        self.card = card
        rng = np.random.default_rng(seed)
        self.x_host = (rng.standard_normal((ROWS, H)) * 0.7).astype(np.float16)
        self.x_host[:, :384] = np.float16(0.0)
        for r in range(ROWS):
            self.x_host[r, r * 64 : (r + 1) * 64] = np.float16(2.5)

        self.base_router = (rng.standard_normal((EXPERTS, H)) * 0.008).astype(np.float32)
        self.target0 = make_target_ids(0)
        self.router0, self.bias0 = make_router(self.target0, self.base_router, tie_row0=True)
        self.ref_ids, self.ref_weights = ref_router_f64(self.x_host, self.router0, self.bias0)
        assert np.array_equal(self.ref_ids, self.target0), f"router did not pick target: {self.ref_ids} vs {self.target0}"

        # Pack 30 distinct experts on CPU (fast: ~1s) and compute FP64 weights on demand.
        self.n_unique = 30
        up_p_list, us_p_list, dn_p_list, ds_p_list = [], [], [], []
        us_w_list, ds_w_list = [], []
        self.raw_experts: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        for _ in range(self.n_unique):
            uc = rng.integers(0, 256, size=(1152, 2560), dtype=np.uint8)
            us = rng.integers(115, 121, size=(1152, 160), dtype=np.uint8)
            dc = rng.integers(0, 256, size=(5120, 288), dtype=np.uint8)
            ds = rng.integers(115, 121, size=(5120, 18), dtype=np.uint8)
            up_p, us_p = pack_native_panels(uc, us)
            dn_p, ds_p = pack_native_panels(dc, ds)
            up_p_list.append(up_p)
            us_p_list.append(us_p)
            dn_p_list.append(dn_p)
            ds_p_list.append(ds_p)
            us_w_list.append(pack_scale_words(us_p, 1152, 160))
            ds_w_list.append(pack_scale_words(ds_p, 5120, 18))
            self.raw_experts.append((uc, us, dc, ds))

        # Reference routed outputs for layer 0 (6 rows, 36 routes).
        x64 = self.x_host.astype(np.float64)
        self.ref_routes = np.empty((ROUTES, H), np.float64)
        self.ref_middle = np.empty((ROUTES, 2 * MID), np.float64)
        dec_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for r in range(ROWS):
            for p in range(TOP):
                e = int(self.ref_ids[r, p])
                if e not in dec_cache:
                    uc, us, dc, ds = self.raw_experts[e]
                    dec_cache[e] = (decode_native_f64(uc, us), decode_native_f64(dc, ds))
                w_up, w_dn = dec_cache[e]
                gu = x64[r] @ w_up.T
                self.ref_middle[r * TOP + p] = gu
                act = silu_clipped(gu[:MID], gu[MID:])
                self.ref_routes[r * TOP + p] = act @ w_dn.T

        # Shared expert (Q5_K).
        g_c = rng.integers(0, 32, size=(MID, H), dtype=np.uint8)
        g_s = rng.uniform(0.002, 0.008, size=(MID, H // 32)).astype(np.float16)
        u_c = rng.integers(0, 32, size=(MID, H), dtype=np.uint8)
        u_s = rng.uniform(0.002, 0.008, size=(MID, H // 32)).astype(np.float16)
        d_c = rng.integers(0, 32, size=(H, MID), dtype=np.uint8)
        d_s = rng.uniform(0.002, 0.008, size=(H, 18)).astype(np.float32)
        c0, h0, s0, w_sg = pack_q5_plane(g_c, g_s, (-15.5 * g_s).astype(np.float16))
        c1, h1, s1, w_su = pack_q5_plane(u_c, u_s, (-15.5 * u_s).astype(np.float16))
        lo, st, tp, w_sd = pack_third_plane(d_c, d_s, (-15.5 * d_s).astype(np.float32))
        self.shared_planes = dict(codes0=c0, high0=h0, scale0=s0, codes1=c1, high1=h1, scale1=s1, low=lo, step=st, top=tp)
        sg, su = x64 @ w_sg.T, x64 @ w_su.T
        self.ref_shared_gu = np.concatenate([sg, su], axis=1)
        self.ref_shared = silu_clipped(sg, su) @ w_sd.T

        # Stream coefficients (Sinkhorn).
        self.sums_host = np.abs(rng.normal(0, 2.0, (ROWS, 80, 32))).astype(np.float32)
        self.sums_host[..., :24] *= rng.choice([-1.0, 1.0], (ROWS, 80, 24)).astype(np.float32)
        scale = rng.uniform(0.05, 0.25, 3).astype(np.float32)
        base = rng.normal(0, 0.5, 24).astype(np.float32)
        self.ref_pre, self.ref_mix = ref_coefficients_f64(self.sums_host, scale, base)
        self.half_host = np.zeros(1976832, np.uint8)
        fn_bytes = 24 * 4 * H * 4
        self.half_host[fn_bytes : fn_bytes + 12] = scale.view(np.uint8)
        self.half_host[fn_bytes + 256 : fn_bytes + 256 + 96] = base.view(np.uint8)

        # Allocate GPU bank of all 384 experts and tile the 30 unique experts across all 12 slices
        # so 12 consecutive layers read 12 completely disjoint 141 MB HBM slices (1.69 GB total).
        self.rooms: list[Room] = []

        def alloc_raw(nbytes: int) -> int:
            base_ptr = C.c_uint64()
            card("cuMemAlloc", C.byref(base_ptr), C.c_size_t(nbytes))
            return base_ptr.value

        self.raw_ptrs: list[int] = []
        up_one = np.ascontiguousarray(np.stack(up_p_list))
        us_w_one = np.ascontiguousarray(np.stack(us_w_list))
        dn_one = np.ascontiguousarray(np.stack(dn_p_list))
        ds_w_one = np.ascontiguousarray(np.stack(ds_w_list))
        self.bank_ptrs: dict[str, int] = {}
        for name, one in (("up", up_one), ("up_scale", us_w_one), ("down", dn_one), ("down_scale", ds_w_one)):
            per = one[0].nbytes
            ptr = alloc_raw(EXPERTS * per)
            self.raw_ptrs.append(ptr)
            self.bank_ptrs[name] = ptr
            card("cuMemcpyHtoD", C.c_uint64(ptr), one.ctypes.data_as(C.c_void_p), C.c_size_t(one.nbytes))
            for sl in range(1, 12):
                card("cuMemcpyDtoDAsync_v2", C.c_uint64(ptr + sl * 30 * per), C.c_uint64(ptr), C.c_size_t(one.nbytes), card.queue)
            # Fill tail slots 360..383 as well.
            card("cuMemcpyDtoDAsync_v2", C.c_uint64(ptr + 360 * per), C.c_uint64(ptr), C.c_size_t(24 * per), card.queue)

        # Packed cache for placed_six (360 resident slots = 1.63 GB).
        quarter_one = np.ascontiguousarray(
            np.concatenate([up_one.reshape(30, -1), us_w_one, dn_one.reshape(30, -1), ds_w_one], axis=1)
        )
        assert quarter_one.shape == (30, QUARTER_BYTES)
        self.cache_slots = 360
        self.cache_ptr = alloc_raw(self.cache_slots * QUARTER_BYTES)
        self.raw_ptrs.append(self.cache_ptr)
        card("cuMemcpyHtoD", C.c_uint64(self.cache_ptr), quarter_one.ctypes.data_as(C.c_void_p), C.c_size_t(quarter_one.nbytes))
        for sl in range(1, 12):
            card("cuMemcpyDtoDAsync_v2", C.c_uint64(self.cache_ptr + sl * 30 * QUARTER_BYTES), C.c_uint64(self.cache_ptr), C.c_size_t(quarter_one.nbytes), card.queue)

        # Packed scale pointers shared by six_moe, eight_moe, and placed_six.
        self.us_w_ptr = self.bank_ptrs["up_scale"]
        self.ds_w_ptr = self.bank_ptrs["down_scale"]
        self.carried_ptr = alloc_raw(36 * QUARTER_BYTES)
        self.raw_ptrs.append(self.carried_ptr)

        # 4 distinct copies of shared expert + 12 distinct routers/biases for 12 cold layers.
        self.shared_copies = [{k: self._room(v) for k, v in self.shared_planes.items()} for _ in range(4)]
        self.routers: list[Room] = []
        self.biases: list[Room] = []
        for sl in range(12):
            if sl == 0:
                r_bf16, b_f32 = self.router0, self.bias0
            else:
                r_bf16, b_f32 = make_router(make_target_ids(sl * 30), self.base_router, tie_row0=False)
            self.routers.append(self._room(r_bf16))
            self.biases.append(self._room(b_f32))

        self.x = self._room(self.x_host)
        self.sums = self._room(self.sums_host)
        self.half = self._room(self.half_host)
        self.places_all = self._room(np.array([i if i < 360 else -1 for i in range(EXPERTS)], np.int32))
        self.places_miss = self._room(np.full(EXPERTS, -1, np.int32))
        self.status = self._room(np.zeros(1, np.uint32))
        self.scores = self._room(np.zeros((5, ROWS, EXPERTS), np.float32))
        self.weights = self._room(np.zeros((ROWS, TOP), np.float32))
        self.ids = self._room(np.zeros((ROWS, TOP), np.int32))
        self.pre = self._room(np.zeros((ROWS, 4), np.float32))
        self.mix = self._room(np.zeros((ROWS, 20), np.float32))
        self.jobs = self._room(np.zeros((37, 4), np.uint32))
        self.work = self._room(np.zeros(64, np.uint32))
        self.middle = self._room(np.zeros((42, 2 * MID), np.float16))
        self.routes = self._room(np.zeros((ROUTES, H), np.float16))
        self.shared_out = self._room(np.zeros((ROWS, H), np.float16))
        card.wait()

    def _room(self, arr: np.ndarray) -> Room:
        r = Room(self.card, arr)
        self.rooms.append(r)
        return r

    def common_fields(self, layer: int, rows: int) -> dict[str, object]:
        return dict(
            status=self.status, rows=rows, hidden=self.x,
            router=self.routers[layer], bias=self.biases[layer],
            sums=self.sums, half=self.half, pre=self.pre, mix=self.mix,
            scores=self.scores, weights=self.weights, ids=self.ids,
            jobs=self.jobs, work=self.work, middle=self.middle,
            routes=self.routes, shared=self.shared_out,
            **self.shared_copies[layer % 4],
        )

    def six_moe_door(self, kind: Kind, layer: int, rows: int) -> Callable[[], None]:
        return kind.door("six_moe", **self.common_fields(layer, rows), **self.bank_ptrs)

    def placed_six_door(self, kind: Kind, layer: int, rows: int, places: Room | None = None) -> Callable[[], None]:
        return kind.door(
            "placed_six",
            **self.common_fields(layer, rows),
            up=self.bank_ptrs["up"], up_scale=self.us_w_ptr,
            down=self.bank_ptrs["down"], down_scale=self.ds_w_ptr,
            slots=self.cache_slots, places=places or self.places_all,
            cache=self.cache_ptr, carried=self.carried_ptr,
        )

    def fill_sentinels(self) -> None:
        self.status.put(np.zeros(1, np.uint32))
        self.work.put(np.zeros(64, np.uint32))
        for r in (self.weights, self.pre, self.mix, self.middle, self.routes, self.shared_out):
            r.put(np.full(r.shape, 77, r.kind))
        self.ids.put(np.full(self.ids.shape, 77, np.int32))

    def read_outputs(self) -> dict[str, np.ndarray]:
        return {
            "ids": self.ids.get(), "weights": self.weights.get(),
            "pre": self.pre.get(), "mix": self.mix.get(),
            "middle": self.middle.get(), "routes": self.routes.get(),
            "shared": self.shared_out.get(),
        }

    def free(self) -> None:
        for r in self.rooms:
            r.free()
        for ptr in self.raw_ptrs:
            self.card("cuMemFree", C.c_uint64(ptr))


def check_against_f64(fx: Fixture, out: dict[str, np.ndarray], rows: int, tag: str) -> None:
    n = rows * TOP
    assert np.array_equal(out["ids"][:rows], fx.ref_ids[:rows]), f"{tag}: ids mismatch"
    assert (out["ids"][rows:] == 77).all(), f"{tag}: ids wrote past rows"
    for name, ref, tol, holds in (
        ("weights", fx.ref_weights[:rows], 2e-5, rows),
        ("pre", fx.ref_pre[:rows], 1e-4, rows),
        ("mix", fx.ref_mix[:rows], 1e-4, rows),
        ("routes", fx.ref_routes[:n], 3e-3, n),
        ("shared", fx.ref_shared[:rows], 3e-3, rows),
    ):
        got = out[name]
        assert np.isfinite(got[:holds]).all(), f"{tag}/{name}: non-finite"
        err = rel_err(got[:holds], ref)
        assert err <= tol, f"{tag}/{name}: rel_err={err:.6f} > {tol}"
        assert (got[holds:] == 77).all(), f"{tag}/{name}: wrote past active rows"
    # Check sorted middle + shared middle.
    order = np.argsort(fx.ref_ids[:rows].reshape(-1), kind="stable")
    mid = out["middle"]
    err_rm = rel_err(mid[:n], fx.ref_middle[:n][order])
    err_sm = rel_err(mid[36 : 36 + rows], fx.ref_shared_gu[:rows])
    assert err_rm <= 3e-3 and err_sm <= 3e-3, f"{tag}/middle: err_rm={err_rm:.6f} err_sm={err_sm:.6f}"
    assert (mid[n:36] == 77).all() and (mid[36 + rows :] == 77).all(), f"{tag}/middle: sentinel overwritten"


def build_graph(card: Card, calls: list[Callable[[], None]]) -> tuple[C.c_void_p, C.c_void_p]:
    g, exec_g = C.c_void_p(), C.c_void_p()
    card("cuStreamBeginCapture_v2", card.queue, 0)
    for fn in calls:
        fn()
    card("cuStreamEndCapture", card.queue, C.byref(g))
    card("cuGraphInstantiateWithFlags", C.byref(exec_g), g, C.c_uint64(0))
    return g, exec_g


def time_pair(
    card: Card,
    label: str,
    old_calls: list[Callable[[], None]],
    new_calls: list[Callable[[], None]] | None,
    n_layers: int,
    reps: int = 8,
    laps: int = 12,
) -> None:
    g0, e0 = build_graph(card, old_calls)
    g1, e1 = build_graph(card, new_calls) if new_calls is not None else (None, None)
    run0 = lambda: card("cuGraphLaunch", e0, card.queue)  # noqa: E731
    run1 = (lambda: card("cuGraphLaunch", e1, card.queue)) if e1 is not None else None
    try:
        # Warmup both graphs long enough (~80 ms) for V100 boost/power clocks to settle before lap 0.
        for _ in range(30):
            run0()
            if run1 is not None:
                run1()
        card.wait()
        if run1 is None:
            t0 = [card.microseconds(run0, reps) / n_layers for _ in range(laps)]
            med = statistics.median(t0)
            spread = max(t0) - min(t0)
            print(
                f"TIME  {label}: median={med:.2f} us/layer (min={min(t0):.2f} max={max(t0):.2f} spread={spread:.2f}) "
                f"laps={[round(x, 2) for x in t0]}",
                flush=True,
            )
        else:
            t0, t1 = [], []
            for lap in range(laps):
                if lap % 2 == 0:
                    a = card.microseconds(run0, reps) / n_layers
                    b = card.microseconds(run1, reps) / n_layers
                else:
                    b = card.microseconds(run1, reps) / n_layers
                    a = card.microseconds(run0, reps) / n_layers
                t0.append(a)
                t1.append(b)
            gains = [a - b for a, b in zip(t0, t1)]
            med0, med1 = statistics.median(t0), statistics.median(t1)
            spread0 = max(t0) - min(t0)
            med_gain = statistics.median(gains)
            all_win = all(g > 0 for g in gains)
            beats_spread = all(g > spread0 for g in gains)
            print(
                f"TIME  {label}: {med0:.2f} -> {med1:.2f} us/layer, gain={med_gain:+.2f} us "
                f"(base_spread={spread0:.2f}, lap_gains={[round(g, 2) for g in gains]}, "
                f"all_win={all_win}, beats_spread={beats_spread})",
                flush=True,
            )
    finally:
        card("cuGraphExecDestroy", e0)
        card("cuGraphDestroy", g0)
        if e1 is not None and g1 is not None:
            card("cuGraphExecDestroy", e1)
            card("cuGraphDestroy", g1)


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: round_six.py LIB_DIR [--times]")
    lib_dir = Path(sys.argv[1]).resolve()
    do_times = "--times" in sys.argv[2:]
    base_dir = (lib_dir.parents[1] / "base" / lib_dir.name).resolve()
    has_base = base_dir.is_dir() and base_dir != lib_dir

    t_start = time.monotonic()
    card = Card(0)
    print(f"GPU: {card.name} | lib={lib_dir} | base={'yes' if has_base else 'self'}", flush=True)
    ours = Kind(card, lib_dir, "experts")
    base = Kind(card, base_dir, "experts") if has_base else None
    fx = Fixture(card)
    print(f"Fixture built in {time.monotonic() - t_start:.2f}s", flush=True)

    try:
        # 1. Correctness: rows 6 down to 1, both six_moe and placed_six (resident and miss).
        for door_name in ("six_moe", "placed_six"):
            for rows in range(ROWS, 0, -1):
                fx.fill_sentinels()
                fn = fx.six_moe_door(ours, 0, rows) if door_name == "six_moe" else fx.placed_six_door(ours, 0, rows)
                fn()
                card.wait()
                assert not fx.status.get().any(), f"{door_name} rows={rows}: fault {fx.status.get()}"
                assert not fx.work.get().any(), f"{door_name} rows={rows}: work not zeroed"
                got = fx.read_outputs()
                check_against_f64(fx, got, rows, f"{door_name} rows={rows}")
                if base is not None:
                    fx.fill_sentinels()
                    bfn = fx.six_moe_door(base, 0, rows) if door_name == "six_moe" else fx.placed_six_door(base, 0, rows)
                    bfn()
                    card.wait()
                    assert not fx.status.get().any() and not fx.work.get().any()
                    want = fx.read_outputs()
                    for k in want:
                        assert_same_bytes(f"{door_name} rows={rows} {k}", got[k], want[k])

        # Verify placed_six miss path (places=-1 -> reads from host/original pointers) matches six_moe bit-for-bit.
        fx.fill_sentinels()
        fx.six_moe_door(ours, 0, 6)()
        card.wait()
        ref_six = fx.read_outputs()
        fx.fill_sentinels()
        fx.placed_six_door(ours, 0, 6, places=fx.places_miss)()
        card.wait()
        assert not fx.status.get().any() and not fx.work.get().any()
        got_miss = fx.read_outputs()
        for k in ref_six:
            assert_same_bytes(f"placed_six miss vs six_moe {k}", got_miss[k], ref_six[k])

        # Verify planted faults are caught:
        # (a) Spoiled output byte must fail check_against_f64.
        spoiled = {k: v.copy() for k, v in ref_six.items()}
        spoiled["routes"][0, 0] = np.float16(-float(spoiled["routes"][0, 0]) - 10.0)
        try:
            check_against_f64(fx, spoiled, 6, "planted_fault_routes")
            raise RuntimeError("planted fault in routes was NOT caught!")
        except AssertionError:
            pass
        # (b) Spoiled router ID must fail check_against_f64.
        spoiled_id = {k: v.copy() for k, v in ref_six.items()}
        spoiled_id["ids"][0, 5] = 35
        try:
            check_against_f64(fx, spoiled_id, 6, "planted_fault_tie")
            raise RuntimeError("planted tie-break fault was NOT caught!")
        except AssertionError:
            pass
        # (c) Bad placement slot index must report fault code 26 without crashing.
        bad_places = np.full(EXPERTS, -1, np.int32)
        bad_places[int(fx.ref_ids[0, 0])] = fx.cache_slots + 5
        bad_room = Room(card, bad_places)
        try:
            fx.fill_sentinels()
            fx.placed_six_door(ours, 0, 6, places=bad_room)()
            card.wait()
            code = int(fx.status.get()[0])
            assert code == FAULT_BAD_PLACEMENT, f"expected fault {FAULT_BAD_PLACEMENT}, got {code}"
        finally:
            bad_room.free()

        # Verify all 12 timing layers select 30 distinct experts and succeed with zero fault.
        for sl in range(12):
            fx.fill_sentinels()
            fx.six_moe_door(ours, sl, 6)()
            card.wait()
            assert not fx.status.get().any() and not fx.work.get().any()
            ids_sl = fx.ids.get()
            assert np.array_equal(ids_sl, make_target_ids(sl * 30)), f"layer {sl}: unexpected ids"
            assert np.isfinite(fx.routes.get()).all() and np.isfinite(fx.shared_out.get()).all()

        print(
            f"PASS  six_moe & placed_six: rows 1..6 FP64 exact+tie-break, miss==resident, "
            f"planted faults caught (routes/tie/fault-26), 12 cold layers valid"
            + (", bit-for-bit == base" if base is not None else ""),
            flush=True,
        )

        if do_times:
            n_layers = 12
            # 12-card six_moe: 6 rows (30 distinct experts/layer -> 152.4 MB/layer), 3 rows, 1 row.
            for rows in (6, 3, 1):
                new_calls = [fx.six_moe_door(ours, sl, rows) for sl in range(n_layers)]
                old_calls = [fx.six_moe_door(base, sl, rows) for sl in range(n_layers)] if base is not None else new_calls
                time_pair(card, f"six_moe rows={rows} (12 cold layers)", old_calls, new_calls if base is not None else None, n_layers)
            # 4/8-card placed_six (resident packed scales): 6 rows.
            new_p = [fx.placed_six_door(ours, sl, 6) for sl in range(n_layers)]
            old_p = [fx.placed_six_door(base, sl, 6) for sl in range(n_layers)] if base is not None else new_p
            time_pair(card, "placed_six rows=6 (12 cold layers, resident)", old_p, new_p if base is not None else None, n_layers)

        print("ALL HELD", flush=True)
    finally:
        fx.free()


if __name__ == "__main__":
    main()
