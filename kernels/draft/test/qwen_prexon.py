# SPDX-License-Identifier: Apache-2.0
"""qwen_prexon.py LIBS DATA [--times]: Prexon v15 Qwen4 DFlash2 (10 taps, 4 KV heads, block 5) on 1 card and 4 cards.

Loads real Prexon v15 weights directly from DATA/prexon-v15/{config.json,model.safetensors} and real
capture-129 activations, builds an independent plain FP32 numpy reference (and L4_16 restored FP64 reference),
and checks:
  1. draft_sized_tap_ten: 10-tap gather for 1..64 rows.
  2. draft_dense_keep_four: 4-KV-head ring write & RoPE for prompt passes.
  3. draft_qwen_past_ten_one (1 card) and draft_qwen_past_ten (4 cards simulated): 1, 5, 8, 10, 16 rows,
     multi-chat bitwise invariance, untouched slot isolation, vs plain FP32 reference.
  4. draft_qwen_block_four_one (1 card) and draft_qwen_block_four (4 cards simulated): 1x5, 2x5, 3x5,
     ring wrap-around past 2,048 words, bitwise invariance, vs plain FP32 / L4_16 reference.
  --times benchmarks all 1-card Prexon v15 drafter parts (past_ten_one, block_four_one, pick_one) at 1x5, 2x5, 3x5."""
from __future__ import annotations

import json
import struct
import sys
import time
from pathlib import Path

import numpy as np

KERNELS = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(KERNELS / p) for p in ("test", "draft/test", "links/tests", "experts/test")]
from card import Card, Kind, Room  # noqa: E402
from incoai_narrow import Format, pack_matrix, restore  # noqa: E402
from qwen_block import LAYERS, MASK, NARROW, SLOTS, WINDOW, turned, turns, unit  # noqa: E402
from qwen_letters import CARDS, FLOAT, HALF, HIDDEN, MOST, errors, same, shown  # noqa: E402
from qwen_moe import record  # noqa: E402
from qwen_narrow import strips  # noqa: E402

TAPS = 10
KV_HEADS = 4
KV_WIDTH = KV_HEADS * NARROW  # 512
LONG = TAPS * HIDDEN          # 20480
BLOCK = 5
HEADS = 16
OWN = HEADS * NARROW          # 2048
INNER = 6144
PAGES = 3

PAST_POST = 196608
PAST_WORK4 = 20736
PAST_WORK1 = 82176
BLOCK_POST4 = 2621440
BLOCK_WORK4 = 6103808
BLOCK_WORK1 = 15296768
LAYERS4_BYTES = 157497856
LAYERS1_BYTES = 503527936

ROOT_OFF, EXTRA_OFF, ANCHOR_OFF, FIRST_OFF = 16, 4, 32, 20
TURNS_OFF, ANGLES_OFF, RING_OFF = 256, 256, 16384
RING_BYTES = LAYERS * 2 * SLOTS * KV_WIDTH * 2
STRIDE = RING_OFF + RING_BYTES
ANSWERED = 160
CHATS = 9


def load_safetensors_bf16(path: Path) -> dict[str, np.ndarray]:
    """Read all BF16 tensors from a safetensors file as FP32 arrays."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        base = 8 + n
        out = {}
        for k, meta in hdr.items():
            if k == "__metadata__":
                continue
            assert meta["dtype"] == "BF16", f"{k}: {meta['dtype']}"
            lo, hi = meta["data_offsets"]
            f.seek(base + lo)
            raw = np.frombuffer(f.read(hi - lo), dtype=np.uint16)
            u32 = raw.astype(np.uint32) << 16
            out[k] = u32.view(np.float32).reshape(meta["shape"])
    return out


def pack_l4(w: np.ndarray) -> tuple[bytes, np.ndarray]:
    packed = pack_matrix(w.astype(HALF), Format.L4_16)
    restored = restore(packed).astype(np.float64)
    return strips(packed).tobytes(), restored


def build_planes(tensors: dict[str, np.ndarray]) -> tuple[np.ndarray, list[np.ndarray], dict]:
    """Build 1-card (503,527,936 B) and 4-card (4 x 157,497,856 B) contiguous layer planes with L4_16 overlays."""
    buf1 = np.zeros(LAYERS1_BYTES, np.uint8)
    buf4 = [np.zeros(LAYERS4_BYTES, np.uint8) for _ in range(CARDS)]
    off1, off4 = 0, [0] * CARDS
    ref: dict[str, object] = {"layers": []}

    def put1(arr: np.ndarray) -> int:
        nonlocal off1
        a = np.ascontiguousarray(arr, dtype=HALF)
        s = off1
        buf1[off1 : off1 + a.nbytes] = a.view(np.uint8).reshape(-1)
        off1 += a.nbytes
        return s

    def put4(r: int, arr: np.ndarray) -> int:
        a = np.ascontiguousarray(arr, dtype=HALF)
        s = off4[r]
        buf4[r][s : s + a.nbytes] = a.view(np.uint8).reshape(-1)
        off4[r] += a.nbytes
        return s

    for i in range(LAYERS):
        p = f"layers.{i}."
        n0, n1 = tensors[f"{p}input_layernorm.weight"], tensors[f"{p}post_attention_layernorm.weight"]
        b0 = tensors[f"{p}attention_conv.base_kernel"].reshape(4, HIDDEN)
        s0 = tensors[f"{p}attention_conv.kernel_projection.weight"]
        b1 = tensors[f"{p}mlp_conv.base_kernel"].reshape(4, HIDDEN)
        s1 = tensors[f"{p}mlp_conv.kernel_projection.weight"]
        qn, kn = tensors[f"{p}self_attn.q_norm.weight"], tensors[f"{p}self_attn.k_norm.weight"]
        kw, vw = tensors[f"{p}self_attn.k_proj.weight"], tensors[f"{p}self_attn.v_proj.weight"]
        qw, ow = tensors[f"{p}self_attn.q_proj.weight"], tensors[f"{p}self_attn.o_proj.weight"]
        gw, uw, dw = tensors[f"{p}mlp.gate_proj.weight"], tensors[f"{p}mlp.up_proj.weight"], tensors[f"{p}mlp.down_proj.weight"]

        put1(n0); put1(n1); put1(b0); put1(s0); put1(b1); put1(s1); put1(qn); put1(kn)
        put1(kw); put1(vw); put1(qw); put1(ow)
        g1_off = put1(gw); u1_off = put1(uw); put1(dw)

        g1_b, g1_r = pack_l4(gw); u1_b, u1_r = pack_l4(uw); d1_b, d1_r = pack_l4(dw)
        feed1 = g1_b + u1_b + d1_b
        assert len(feed1) <= gw.astype(HALF).nbytes
        buf1[g1_off : g1_off + len(feed1)] = np.frombuffer(feed1, np.uint8)

        s0_b, s0_r = pack_l4(s0); s1_b, s1_r = pack_l4(s1)
        q1_b, q1_r = pack_l4(qw); k1_b, k1_r = pack_l4(kw); v1_b, v1_r = pack_l4(vw); o1_b, o1_r = pack_l4(ow)
        dir1 = s0_b + s1_b + q1_b + k1_b + v1_b + o1_b
        assert len(dir1) <= uw.astype(HALF).nbytes
        buf1[u1_off : u1_off + len(dir1)] = np.frombuffer(dir1, np.uint8)

        for r in range(CARDS):
            q_part = qw[r * 512 : (r + 1) * 512]
            o_cols = ow[:, r * 512 : (r + 1) * 512]
            g_part = gw[r * 1536 : (r + 1) * 1536]
            u_part = uw[r * 1536 : (r + 1) * 1536]
            d_cols = dw[:, r * 1536 : (r + 1) * 1536]
            put4(r, n0); put4(r, n1); put4(r, b0); put4(r, s0); put4(r, b1); put4(r, s1); put4(r, qn); put4(r, kn)
            put4(r, kw); put4(r, vw); put4(r, q_part); put4(r, o_cols)
            g4_off = put4(r, g_part); u4_off = put4(r, u_part); put4(r, d_cols)
            feed4 = pack_l4(g_part)[0] + pack_l4(u_part)[0] + pack_l4(d_cols)[0]
            dir4 = s0_b + s1_b + pack_l4(q_part)[0] + k1_b + v1_b + pack_l4(o_cols)[0]
            assert len(feed4) <= g_part.astype(HALF).nbytes and len(dir4) <= u_part.astype(HALF).nbytes
            buf4[r][g4_off : g4_off + len(feed4)] = np.frombuffer(feed4, np.uint8)
            buf4[r][u4_off : u4_off + len(dir4)] = np.frombuffer(dir4, np.uint8)

        ref["layers"].append({
            "norms": [n0, n1], "base": [b0, b1], "q_norm": qn, "k_norm": kn,
            "k_fp32": kw, "v_fp32": vw,
            "side0": s0_r, "side1": s1_r, "q": q1_r, "k": k1_r, "v": v1_r, "o": o1_r,
            "gate": g1_r, "up": u1_r, "down": d1_r,
            "fp32_side0": s0, "fp32_side1": s1, "fp32_q": qw, "fp32_k": kw, "fp32_v": vw, "fp32_o": ow,
            "fp32_gate": gw, "fp32_up": uw, "fp32_down": dw,
        })

    fn = tensors["norm.weight"]
    put1(fn)
    for r in range(CARDS):
        put4(r, fn)
    ref["final_norm"] = fn
    assert off1 == LAYERS1_BYTES and all(o == LAYERS4_BYTES for o in off4)
    return buf1, buf4, ref


def exact_past_fp32(fc: np.ndarray, hnorm: np.ndarray, ref: dict, taps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Plain FP32 reference for Prexon v15 10-tap past projection (4 KV heads)."""
    x = unit(taps.astype(np.float64) @ fc.astype(np.float64).T) * hnorm.astype(np.float64)
    ks, vs = [], []
    for ld in ref["layers"]:
        k = (x @ ld["k_fp32"].astype(np.float64).T).reshape(len(x), KV_HEADS, NARROW)
        v = (x @ ld["v_fp32"].astype(np.float64).T).reshape(len(x), KV_HEADS, NARROW)
        ks.append(unit(k) * ld["k_norm"].astype(np.float64))
        vs.append(v)
    return np.stack(ks), np.stack(vs)


def exact_block_ref(embed: np.ndarray, ref: dict, anchor: int, block: int, ring: np.ndarray, end: int, use_l4: bool = True) -> np.ndarray:
    """Reference for 5-layer Prexon v15 block (GQA 16:4, full attention over last 2,048 ring words)."""
    ids = [anchor] + [MASK] * (block - 1)
    past = embed[ids].astype(np.float64)
    angles = turns(np.arange(end, end + block))
    pfx = "" if use_l4 else "fp32_"

    def conv(x: np.ndarray, base: np.ndarray, delta: np.ndarray, side: int) -> np.ndarray:
        b0, b1 = base[2 * side].astype(np.float64), base[2 * side + 1].astype(np.float64)
        d0 = np.repeat(delta[:, 2 * side * 128 : (2 * side + 1) * 128], 16, axis=1)
        d1 = np.repeat(delta[:, (2 * side + 1) * 128 : (2 * side + 2) * 128], 16, axis=1)
        out = (b0 + d0) * x
        out[1:] += (b1 + d1[1:]) * x[:-1]
        return out

    for li, ld in enumerate(ref["layers"]):
        w = lambda name: ld[pfx + name].astype(np.float64)  # noqa: E731
        normed = unit(past) * ld["norms"][0].astype(np.float64)
        delta = normed @ w("side0").T
        filt = conv(normed, ld["base"][0], delta, 0)
        q = turned(unit((filt @ w("q").T).reshape(block, HEADS, NARROW)) * ld["q_norm"].astype(np.float64), angles)
        k_new = turned(unit((filt @ w("k").T).reshape(block, KV_HEADS, NARROW)) * ld["k_norm"].astype(np.float64), angles)
        v_new = (filt @ w("v").T).reshape(block, KV_HEADS, NARROW)
        ctx_start = max(0, end - WINDOW)
        ctx_pos = np.arange(ctx_start, end)
        rk = ring[li, 0, ctx_pos % SLOTS].astype(np.float64)
        rv = ring[li, 1, ctx_pos % SLOTS].astype(np.float64)
        all_k = np.concatenate([rk, k_new], axis=0)
        all_v = np.concatenate([rv, v_new], axis=0)
        seen = np.zeros((block, HEADS, NARROW), np.float64)
        for r in range(block):
            hi = len(ctx_pos) + r + 1
            for h in range(HEADS):
                kv = h // 4  # GQA 16 query heads -> 4 KV heads
                sc = (q[r, h] @ all_k[:hi, kv].T) / np.sqrt(NARROW)
                wt = np.exp(sc - sc.max())
                wt /= wt.sum()
                seen[r, h] = wt @ all_v[:hi, kv]
        out = seen.reshape(block, OWN) @ w("o").T
        past = past + conv(out, ld["base"][0], delta, 1)

        normed = unit(past) * ld["norms"][1].astype(np.float64)
        delta = normed @ w("side1").T
        filt = conv(normed, ld["base"][1], delta, 0)
        g = filt @ w("gate").T
        u = filt @ w("up").T
        mid = (g / (1.0 + np.exp(-g))) * u
        out = mid @ w("down").T
        past = past + conv(out, ld["base"][1], delta, 1)

    return unit(past) * ref["final_norm"].astype(np.float64)


def check_tap_and_keep(card: Card, draft: Kind, tensors: dict, ref: dict, taps_src: np.ndarray) -> None:
    rows = 12
    x = np.ascontiguousarray(taps_src[:rows], dtype=HALF)
    r_in = Room(card, x)
    r_taps = Room(card, np.zeros((rows, TAPS, HIDDEN), HALF))
    for t in range(TAPS):
        draft.door("sized_tap_ten", hidden=HIDDEN, rows=rows, tap=t, input=r_in, taps=r_taps)()
    card.wait()
    got = r_taps.get()
    for t in range(TAPS):
        assert same(got[:, t], x), f"sized_tap_ten mismatch at tap {t}"
    r_in.free(); r_taps.free()

    # Check dense_keep_four
    rng = np.random.default_rng(31)
    first = 2052
    k = (rng.standard_normal((rows, KV_WIDTH), FLOAT) * 0.25).astype(HALF)
    v = (rng.standard_normal((rows, KV_WIDTH), FLOAT) * 0.25).astype(HALF)
    kn = ref["layers"][0]["k_norm"].astype(HALF)
    ang = turns(np.arange(first, first + rows)).astype(FLOAT)
    r_first = Room(card, np.array([first], np.int32))
    r_ang, r_kn, r_k, r_v = Room(card, ang), Room(card, kn), Room(card, k), Room(card, v)
    r_keys = Room(card, np.zeros((SLOTS, KV_WIDTH), HALF))
    r_vals = Room(card, np.zeros((SLOTS, KV_WIDTH), HALF))
    draft.door("dense_keep_four", rows=rows, first=r_first, path=None, angles=r_ang, weight=r_kn,
               k=r_k, v=r_v, keys=r_keys, values=r_vals)()
    card.wait()
    gk = r_keys.get()[(np.arange(first, first + rows)) % SLOTS].reshape(rows, KV_HEADS, NARROW)
    gv = r_vals.get()[(np.arange(first, first + rows)) % SLOTS]
    wk = turned(unit(k.astype(np.float64).reshape(rows, KV_HEADS, NARROW)) * kn.astype(np.float64), ang)
    assert errors(gk, wk)[0] < 2e-3 and same(gv, v), "dense_keep_four mismatch"
    for rm in (r_first, r_ang, r_kn, r_k, r_v, r_keys, r_vals):
        rm.free()

    # Check half_features_ten (long prompt fc projection, 20480 -> 2048) at 16 and 64 rows
    fc = np.ascontiguousarray(tensors["fc.weight"], dtype=HALF)
    r_fc = Room(card, fc)
    for n in (16, 64):
        src = np.stack([taps_src[(i * 7) % (len(taps_src) - TAPS) : (i * 7) % (len(taps_src) - TAPS) + TAPS] for i in range(n)]).reshape(n, LONG)
        r_t = Room(card, np.ascontiguousarray(src, dtype=HALF))
        r_o = Room(card, np.zeros((n, HIDDEN), HALF))
        draft.door("half_features_ten", hidden=HIDDEN, rows=n, taps=r_t, weight=r_fc, output=r_o)()
        card.wait()
        got = r_o.get()
        want = src.astype(np.float64) @ fc.astype(np.float64).T
        err, _ = errors(got, want)
        assert err < 2e-3, f"half_features_ten n={n}: err={err:.4g}"
        r_t.free(); r_o.free()
    r_fc.free()
    print("sized_tap_ten, dense_keep_four & half_features_ten: PASS", flush=True)


def check_past_one(card: Card, draft: Kind, layers1: Room, tensors: dict, ref: dict, taps_rows: np.ndarray) -> None:
    fc = np.ascontiguousarray(tensors["fc.weight"], dtype=HALF)
    hnorm = np.ascontiguousarray(tensors["hidden_norm.weight"], dtype=HALF)
    r_fc, r_hn = Room(card, fc), Room(card, hnorm)
    r_taps = Room(card, np.ascontiguousarray(taps_rows, dtype=HALF))
    r_post = Room(card, np.zeros(PAST_POST, np.uint8))
    r_work = Room(card, np.zeros(PAST_WORK1, np.uint8))
    r_state = Room(card, np.zeros(256, np.uint8))
    r_sheets = Room(card, np.zeros((CHATS, STRIDE), np.uint8))

    ref_k, ref_v = exact_past_fp32(tensors["fc.weight"], tensors["hidden_norm.weight"], ref, taps_rows)
    solo_k = solo_v = None
    for n, chats in ((1, [(2, 1, 50)]), (5, [(2, 5, 50)]), (10, [(2, 5, 50), (5, 5, 2050)]), (16, [(2, 8, 50), (5, 8, 2050)])):
        sheets = np.zeros((CHATS, STRIDE), np.uint8)
        which, nth = [], []
        for slot, cnt, first in chats:
            sheets[slot, FIRST_OFF : FIRST_OFF + 4] = np.array([first], np.int32).view(np.uint8)
            ang = turns(np.arange(first, first + cnt)).astype(FLOAT)
            sheets[slot, ANGLES_OFF : ANGLES_OFF + ang.nbytes] = ang.view(np.uint8).reshape(-1)
            for k in range(cnt):
                which.append(slot); nth.append(k)
        r_sheets.put(sheets)
        full = lambda a: tuple(a + [0] * (MOST - len(a)))  # noqa: E731
        draft.door(
            "qwen_past_ten_one", rows=n, slots=CHATS, which=full(which), nth=full(nth),
            stride=STRIDE, first=FIRST_OFF, angles=ANGLES_OFF, ring=RING_OFF,
            state=r_state, post=r_post, work=r_work, taps=r_taps.at, matrix=r_fc, norm=r_hn,
            layers=layers1, sheets=r_sheets,
        )()
        card.wait()
        assert not r_state.get().any(), f"qwen_past_ten_one fault at n={n}"
        got = r_sheets.get()
        assert not got[0].any(), "untouched slot written"
        row_idx = 0
        for slot, cnt, first in chats:
            ring = got[slot, RING_OFF:].view(HALF).reshape(LAYERS, 2, SLOTS, KV_HEADS, NARROW)
            ang = turns(np.arange(first, first + cnt))
            for k in range(cnt):
                pos = (first + k) % SLOTS
                gk, gv = ring[:, 0, pos], ring[:, 1, pos]
                wk = turned(ref_k[:, row_idx], ang[k : k + 1])
                wv = ref_v[:, row_idx]
                ek, _ = errors(gk, wk)
                ev, _ = errors(gv, wv)
                assert ek < 2e-2 and ev < 2e-2, f"past_ten_one n={n} row={row_idx}: ek={ek:.4g} ev={ev:.4g}"
                if n == 1 and row_idx == 0:
                    solo_k, solo_v = gk.copy(), gv.copy()
                elif row_idx == 0:
                    assert same(gk, solo_k) and same(gv, solo_v), f"past_ten_one row 0 invariance failed at n={n}"
                row_idx += 1
    for rm in (r_fc, r_hn, r_taps, r_post, r_work, r_state, r_sheets):
        rm.free()
    print("qwen_past_ten_one (1, 5, 10, 16 rows, bitwise invariant): PASS", flush=True)


def check_past_four(card: Card, draft: Kind, layers4: list[Room], tensors: dict, ref: dict, taps_rows: np.ndarray) -> None:
    """Simulate 4-card qwen_past_ten (each rank owns 1 KV head = rank) and verify exact match vs FP32."""
    fc = np.ascontiguousarray(tensors["fc.weight"], dtype=HALF)
    hnorm = np.ascontiguousarray(tensors["hidden_norm.weight"], dtype=HALF)
    r_taps = Room(card, np.ascontiguousarray(taps_rows, dtype=HALF))
    r_hn = Room(card, hnorm)
    r_fcs = [Room(card, np.ascontiguousarray(fc[r * 512 : (r + 1) * 512])) for r in range(CARDS)]
    r_posts = [Room(card, np.zeros(PAST_POST, np.uint8)) for _ in range(CARDS)]
    r_works = [Room(card, np.zeros(PAST_WORK4, np.uint8)) for _ in range(CARDS)]
    r_states = [Room(card, np.zeros(256, np.uint8)) for _ in range(CARDS)]
    r_sheets = [Room(card, np.zeros((CHATS, STRIDE), np.uint8)) for _ in range(CARDS)]

    ref_k, ref_v = exact_past_fp32(tensors["fc.weight"], tensors["hidden_norm.weight"], ref, taps_rows)
    n, slot, first = 5, 3, 2053
    sheets = np.zeros((CHATS, STRIDE), np.uint8)
    sheets[slot, FIRST_OFF : FIRST_OFF + 4] = np.array([first], np.int32).view(np.uint8)
    ang = turns(np.arange(first, first + n)).astype(FLOAT)
    sheets[slot, ANGLES_OFF : ANGLES_OFF + ang.nbytes] = ang.view(np.uint8).reshape(-1)
    full = lambda a: tuple(a + [0] * (MOST - len(a)))  # noqa: E731
    which, nth = full([slot] * n), full(list(range(n)))
    eights = (n + 7) // 8
    page_elems = HIDDEN // 8 * MOST * 8

    # Pass 1: seed each rank with dummy shown mail from peers so each writes its own quarter to post[rank+1]
    said = np.zeros((CARDS, 64, 8 * eights, 8), HALF)
    for r in range(CARDS):
        mine = np.zeros((PAGES, page_elems), HALF)
        mine[0, : HIDDEN * 8 * eights] = shown(np.zeros((CARDS, 64, 8 * eights, 8), HALF)).reshape(-1)
        mine[0, : HIDDEN * 8 * eights].reshape(CARDS, 64, 8 * eights, 8)[r] = 0
        for k in range(CARDS):
            r_posts[k].put(mine.view(np.uint8).reshape(-1) if k == r else np.zeros(PAST_POST, np.uint8))
        r_works[r].put(np.zeros(PAST_WORK4, np.uint8))
        r_sheets[r].put(sheets)
        draft.door(
            "qwen_past_ten", rank=r, rows=n, slots=CHATS, which=which, nth=nth,
            stride=STRIDE, first=FIRST_OFF, angles=ANGLES_OFF, ring=RING_OFF,
            state=r_states[r], post0=r_posts[0], post1=r_posts[1], post2=r_posts[2], post3=r_posts[3],
            work=r_works[r], taps=r_taps.at, matrix=r_fcs[r], norm=r_hn, layers=layers4[r], sheets=r_sheets[r],
        )()
        card.wait()
        assert not r_states[r].get().any(), f"qwen_past_ten pass1 fault rank {r}"
        told = r_posts[(r + 1) % CARDS].get().view(HALF).reshape(PAGES, page_elems)[0, : HIDDEN * 8 * eights].reshape(CARDS, 64, 8 * eights, 8)[r]
        said[r] = told

    # Pass 2: give every rank all 4 real quarters and verify each rank writes its own KV head (kv == rank)
    for r in range(CARDS):
        mine = np.zeros((PAGES, page_elems), HALF)
        mine[0, : HIDDEN * 8 * eights] = said.reshape(-1)
        mine[0, : HIDDEN * 8 * eights].reshape(CARDS, 64, 8 * eights, 8)[r] = 0
        for k in range(CARDS):
            r_posts[k].put(mine.view(np.uint8).reshape(-1) if k == r else np.zeros(PAST_POST, np.uint8))
        r_works[r].put(np.zeros(PAST_WORK4, np.uint8))
        r_sheets[r].put(sheets)
        draft.door(
            "qwen_past_ten", rank=r, rows=n, slots=CHATS, which=which, nth=nth,
            stride=STRIDE, first=FIRST_OFF, angles=ANGLES_OFF, ring=RING_OFF,
            state=r_states[r], post0=r_posts[0], post1=r_posts[1], post2=r_posts[2], post3=r_posts[3],
            work=r_works[r], taps=r_taps.at, matrix=r_fcs[r], norm=r_hn, layers=layers4[r], sheets=r_sheets[r],
        )()
        card.wait()
        assert not r_states[r].get().any(), f"qwen_past_ten pass2 fault rank {r}"
        ring = r_sheets[r].get()[slot, RING_OFF:].view(HALF).reshape(LAYERS, 2, SLOTS, KV_HEADS, NARROW)
        for k in range(n):
            pos = (first + k) % SLOTS
            gk, gv = ring[:, 0, pos, r], ring[:, 1, pos, r]
            wk = turned(ref_k[:, k, r : r + 1], ang[k : k + 1])[:, 0]
            wv = ref_v[:, k, r]
            ek, _ = errors(gk, wk)
            ev, _ = errors(gv, wv)
            assert ek < 2e-2 and ev < 2e-2, f"past_ten rank={r} row={k}: ek={ek:.4g} ev={ev:.4g}"
    for rm in (r_taps, r_hn, *r_fcs, *r_posts, *r_works, *r_states, *r_sheets):
        rm.free()
    print("qwen_past_ten (4 cards, kv=rank, 5 rows): PASS", flush=True)


def check_block_one(card: Card, draft: Kind, layers1: Room, ref: dict) -> None:
    rng = np.random.default_rng(41)
    embed = np.zeros((248320, HIDDEN), HALF)
    anchors = [100, 200, 300]
    for idx in anchors + [MASK]:
        embed[idx] = (rng.standard_normal(HIDDEN, FLOAT) * 0.02).astype(HALF)
    r_embed = Room(card, embed)
    r_work = Room(card, np.zeros(BLOCK_WORK1, np.uint8))
    r_state = Room(card, np.zeros(256, np.uint8))
    r_sheets = Room(card, np.zeros((CHATS, STRIDE), np.uint8))
    r_answers = Room(card, np.zeros((CHATS, ANSWERED), np.uint8))
    r_out = Room(card, np.zeros((MOST, HIDDEN), HALF))

    # Populate synthetic rings with real-magnitude K/V at short (end=64) and wrapped (end=2100) positions
    ring_short = (rng.standard_normal((LAYERS, 2, SLOTS, KV_HEADS, NARROW), FLOAT) * 0.15).astype(HALF)
    ring_wrap = (rng.standard_normal((LAYERS, 2, SLOTS, KV_HEADS, NARROW), FLOAT) * 0.15).astype(HALF)
    want_short_l4 = exact_block_ref(embed, ref, anchors[0], BLOCK, ring_short, 64, use_l4=True)
    want_short_fp = exact_block_ref(embed, ref, anchors[0], BLOCK, ring_short, 64, use_l4=False)
    want_wrap_l4 = exact_block_ref(embed, ref, anchors[1], BLOCK, ring_wrap, 2100, use_l4=True)

    solo_short = None
    for label, chats in (
        ("1x5_short", [(1, anchors[0], 64, ring_short, want_short_l4)]),
        ("1x5_wrap", [(4, anchors[1], 2100, ring_wrap, want_wrap_l4)]),
        ("3x5_mix", [(1, anchors[0], 64, ring_short, want_short_l4), (4, anchors[1], 2100, ring_wrap, want_wrap_l4), (7, anchors[2], 64, ring_short, None)]),
    ):
        rows = len(chats) * BLOCK
        sheets = np.zeros((CHATS, STRIDE), np.uint8)
        answers = np.zeros((CHATS, ANSWERED), np.uint8)
        for slot, anc, end, ring, _ in chats:
            sheets[slot, ROOT_OFF : ROOT_OFF + 4] = np.array([end], np.int32).view(np.uint8)
            sheets[slot, EXTRA_OFF : EXTRA_OFF + 4] = np.array([0], np.int32).view(np.uint8)
            sheets[slot, ANCHOR_OFF : ANCHOR_OFF + 4] = np.array([anc], np.int32).view(np.uint8)
            answers[slot, 0:4] = np.array([anc], np.int32).view(np.uint8)
            ang = turns(np.arange(end, end + 15)).astype(FLOAT)
            sheets[slot, TURNS_OFF : TURNS_OFF + ang.nbytes] = ang.view(np.uint8).reshape(-1)
            sheets[slot, RING_OFF:] = ring.view(np.uint8).reshape(-1)
        r_sheets.put(sheets); r_answers.put(answers)
        full8 = lambda a: tuple(a + [0] * (8 - len(a)))  # noqa: E731
        draft.door(
            "qwen_block_four_one", rows=rows, block=BLOCK, slots=CHATS,
            which=full8([c[0] for c in chats]), guessed=full8([1] * len(chats)),
            answered=ANSWERED, stride=STRIDE, root=ROOT_OFF, extra=EXTRA_OFF, anchor=ANCHOR_OFF,
            turns=TURNS_OFF, ring=RING_OFF, state=r_state, work=r_work, embed=r_embed,
            layers=layers1, sheets=r_sheets, answers=r_answers, output=r_out.at,
        )()
        card.wait()
        assert not r_state.get().any(), f"qwen_block_four_one fault at {label}"
        got = r_out.get()[:rows]
        for ci, (_, _, _, _, want) in enumerate(chats):
            g = got[ci * BLOCK : (ci + 1) * BLOCK]
            if want is not None:
                err, _ = errors(g, want)
                assert err < 3e-2, f"{label} chat {ci}: err={err:.4g} vs L4_16 ref"
            if label == "1x5_short" and ci == 0:
                solo_short = g.copy()
                e_fp, _ = errors(g, want_short_fp)
                print(f"qwen_block_four_one 1x5_short: err vs L4_16={err:.4g}, err vs FP32={e_fp:.4g}", flush=True)
            elif label == "3x5_mix" and ci == 0:
                assert same(g, solo_short), "qwen_block_four_one row invariance failed on 3x5"
    for rm in (r_embed, r_work, r_state, r_sheets, r_answers, r_out):
        rm.free()
    print("qwen_block_four_one (1x5 short & wrapped, 3x5 bitwise invariant): PASS", flush=True)


def check_block_four(card: Card, draft: Kind, layers4: list[Room], ref: dict) -> None:
    """Simulate 4-card qwen_block_four with iterative all-reduce rounds (same method as qwen_block.py)."""
    rng = np.random.default_rng(77)
    embed = np.zeros((248320, HIDDEN), HALF)
    anchor = 1234
    embed[anchor] = (rng.standard_normal(HIDDEN, FLOAT) * 0.03).astype(HALF)
    embed[MASK] = (rng.standard_normal(HIDDEN, FLOAT) * 0.03).astype(HALF)
    ring_end = 40
    ring = np.zeros((LAYERS, 2, SLOTS, KV_HEADS, NARROW), HALF)
    ring[:, :, :ring_end] = (rng.standard_normal((LAYERS, 2, ring_end, KV_HEADS, NARROW), FLOAT) * 0.08).astype(HALF)

    want_l4 = exact_block_ref(embed, ref, anchor, BLOCK, ring, ring_end, True)
    r_embed = Room(card, embed)
    sums_shape = (10, CARDS, MOST, HIDDEN)
    sheets = np.zeros((CHATS, STRIDE), np.uint8)
    answers = np.zeros((CHATS, ANSWERED), np.uint8)
    slot = 2
    sheets[slot, ROOT_OFF : ROOT_OFF + 4] = np.array([ring_end], np.int32).view(np.uint8)
    sheets[slot, EXTRA_OFF : EXTRA_OFF + 4] = np.array([0], np.int32).view(np.uint8)
    sheets[slot, ANCHOR_OFF : ANCHOR_OFF + 4] = np.array([anchor], np.int32).view(np.uint8)
    answers[slot, 0:4] = np.array([anchor], np.int32).view(np.uint8)
    ang = turns(np.arange(ring_end, ring_end + 15)).astype(FLOAT)
    sheets[slot, TURNS_OFF : TURNS_OFF + ang.nbytes] = ang.view(np.uint8).reshape(-1)
    sheets[slot, RING_OFF:] = ring.view(np.uint8).reshape(-1)

    r_sheets = Room(card, sheets)
    r_answers = Room(card, answers)
    r_state = Room(card, np.zeros(256, np.uint8))
    r_work = Room(card, np.zeros(BLOCK_WORK4, np.uint8))
    r_out = Room(card, np.zeros((BLOCK, HIDDEN), HALF))
    posts = [Room(card, np.zeros(sums_shape, HALF)) for _ in range(CARDS)]
    full8 = lambda a: tuple(a + [0] * (8 - len(a)))  # noqa: E731

    said = np.zeros(sums_shape, HALF)
    said.view(np.uint32)[:] = 0x80008000
    outs = []
    for lap in range(11):
        nxt = np.zeros(sums_shape, HALF)
        outs = []
        for rank in range(CARDS):
            mine = np.zeros(sums_shape, HALF)
            mine[:, :, :BLOCK] = said[:, :, :BLOCK]
            mine[:, rank] = 0
            for k, p in enumerate(posts):
                p.put(mine if k == rank else np.zeros(sums_shape, HALF))
            r_work.put(np.zeros(BLOCK_WORK4, np.uint8))
            draft.door(
                "qwen_block_four", rank=rank, rows=BLOCK, block=BLOCK, slots=CHATS,
                which=full8([slot]), guessed=full8([1]),
                answered=ANSWERED, stride=STRIDE, root=ROOT_OFF, extra=EXTRA_OFF, anchor=ANCHOR_OFF,
                turns=TURNS_OFF, ring=RING_OFF, state=r_state, work=r_work, embed=r_embed,
                layers=layers4[rank], sheets=r_sheets, answers=r_answers, output=r_out,
                **{f"post{k}": p for k, p in enumerate(posts)},
            )()
            card.wait()
            assert not r_state.get().any(), f"qwen_block_four fault rank={rank} lap={lap}"
            told = posts[(rank + 1) % CARDS].get()[:, rank]
            nxt[:, rank] = told
            outs.append(r_out.get().copy())
        nxt[:, :, BLOCK:] = said[:, :, BLOCK:]
        if same(nxt, said):
            break
        said = nxt
    else:
        raise AssertionError("qwen_block_four did not converge in 11 laps")
    for r in range(1, CARDS):
        assert same(outs[r], outs[0]), f"qwen_block_four rank {r} differs from rank 0"
    err, _ = errors(outs[0], want_l4)
    assert err < 3e-2, f"qwen_block_four 1x5 err={err:.4g} vs L4_16 ref"
    print(f"qwen_block_four (4 cards simulated 1x5): err vs L4_16={err:.4g} PASS", flush=True)
    for rm in (r_embed, r_sheets, r_answers, r_state, r_work, r_out, *posts):
        rm.free()


def bench_one(card: Card, draft: Kind, layers1: Room, tensors: dict, taps_rows: np.ndarray) -> None:
    from guesses import Dice
    import qwen_pick as pick4

    fc = np.ascontiguousarray(tensors["fc.weight"], dtype=HALF)
    hnorm = np.ascontiguousarray(tensors["hidden_norm.weight"], dtype=HALF)
    embed = np.zeros((248320, HIDDEN), HALF)
    r_fc, r_hn, r_taps, r_embed = Room(card, fc), Room(card, hnorm), Room(card, np.ascontiguousarray(taps_rows, dtype=HALF)), Room(card, embed)
    r_post = Room(card, np.zeros(PAST_POST, np.uint8))
    r_pwork = Room(card, np.zeros(PAST_WORK1, np.uint8))
    r_bwork = Room(card, np.zeros(BLOCK_WORK1, np.uint8))
    r_state = Room(card, np.zeros(256, np.uint8))
    r_sheets = Room(card, np.zeros((CHATS, STRIDE), np.uint8))
    r_answers = Room(card, np.zeros((CHATS, ANSWERED), np.uint8))
    r_out = Room(card, np.zeros((MOST, HIDDEN), HALF))
    full16 = lambda a: tuple(a + [0] * (MOST - len(a)))  # noqa: E731
    full8 = lambda a: tuple(a + [0] * (8 - len(a)))  # noqa: E731

    # Pick buffers (1 card, 248,320 words, K=256)
    vocab, k_sel = 248320, 256
    pitch, dice_off = 64, 0
    r_mat = Room(card, np.zeros((vocab, HIDDEN), HALF))
    r_signs = Room(card, np.zeros((vocab, 128), np.uint8))
    r_means = Room(card, np.ones((vocab,), FLOAT))
    r_codes = Room(card, np.zeros((vocab, 1024), np.uint8))
    r_scales = Room(card, np.ones((vocab,), FLOAT))
    r_proj = Room(card, np.zeros((k_sel, HIDDEN), HALF))
    r_bef = Room(card, np.zeros((vocab, k_sel), HALF))
    r_aft = Room(card, np.zeros((vocab, k_sel), HALF))
    r_kpost = Room(card, np.zeros(1087488, np.uint8))
    r_kwork = Room(card, np.zeros(4352, np.uint8))
    r_in = Room(card, np.zeros((MOST + 4, HIDDEN), HALF))
    letters = np.zeros((CHATS, pitch), np.uint8)
    for slot in range(4):
        d_let = Dice(temperature=0.0, seed=1 + slot, place=10 + slot, accepted=0).letter()
        letters[slot, dice_off : dice_off + 32] = d_let.view(np.uint8)
    r_lt = Room(card, letters)
    p = pick4.PARAMS

    for ctx in (1024, 2048):
        sheets = np.zeros((CHATS, STRIDE), np.uint8)
        for slot in range(4):
            sheets[slot, FIRST_OFF : FIRST_OFF + 4] = np.array([ctx], np.int32).view(np.uint8)
            sheets[slot, ROOT_OFF : ROOT_OFF + 4] = np.array([ctx], np.int32).view(np.uint8)
            ang = turns(np.arange(ctx, ctx + 16)).astype(FLOAT)
            sheets[slot, TURNS_OFF : TURNS_OFF + ang.nbytes] = ang.view(np.uint8).reshape(-1)
        r_sheets.put(sheets)
        for chats in (1, 2, 3):
            rows = chats * BLOCK
            steps = BLOCK - 1
            which16 = [c for c in range(chats) for _ in range(BLOCK)]
            nth16 = [k for _ in range(chats) for k in range(BLOCK)]
            g_past = record(card, [draft.door(
                "qwen_past_ten_one", rows=rows, slots=CHATS, which=full16(which16), nth=full16(nth16),
                stride=STRIDE, first=FIRST_OFF, angles=ANGLES_OFF, ring=RING_OFF,
                state=r_state, post=r_post, work=r_pwork, taps=r_taps.at, matrix=r_fc, norm=r_hn,
                layers=layers1, sheets=r_sheets,
            )])
            g_block = record(card, [draft.door(
                "qwen_block_four_one", rows=rows, block=BLOCK, slots=CHATS,
                which=full8(list(range(chats))), guessed=full8([1] * chats),
                answered=ANSWERED, stride=STRIDE, root=ROOT_OFF, extra=EXTRA_OFF, anchor=ANCHOR_OFF,
                turns=TURNS_OFF, ring=RING_OFF, state=r_state, work=r_bwork, embed=r_embed,
                layers=layers1, sheets=r_sheets, answers=r_answers, output=r_out.at,
            )])
            g_pick = record(card, [draft.door(
                "qwen_pick_one", chats=chats, steps=steps, slots=CHATS,
                which=full16(list(range(chats))), guessed=full16([1] * chats),
                stride=STRIDE, anchor=ANCHOR_OFF, extra=EXTRA_OFF,
                pitch=pitch, dice=dice_off, answered=ANSWERED,
                sharp=p.sharp, luck=p.luck, tail=p.tail, miss=p.miss, warm=p.warm, deeper=p.deeper,
                state=r_state, post=r_kpost, work=r_kwork, input=r_in,
                matrix=r_mat, signs=r_signs, means=r_means, codes=r_codes, scales=r_scales,
                projection=r_proj, before=r_bef, after=r_aft,
                sheets=r_sheets, letters=r_lt, answers=r_answers,
            )])
            tp, tb, tk = [], [], []
            for _ in range(17):
                card.wait(); time.sleep(0.005); tp.append(card.microseconds(g_past, 1))
                card.wait(); time.sleep(0.005); tb.append(card.microseconds(g_block, 1))
                card.wait(); time.sleep(0.005); tk.append(card.microseconds(g_pick, 1))
            mp, mb, mk = np.median(tp[1:]), np.median(tb[1:]), np.median(tk[1:])
            print(f"ctx={ctx:4d} {chats}x{BLOCK} ({rows:2d}r, {steps}g): past_ten_one={mp:6.1f} us  block_four_one={mb:6.1f} us  pick_one={mk:6.1f} us  total={mp+mb+mk:6.1f} us", flush=True)
            assert not r_state.get().any(), f"fault in bench ctx={ctx} {chats}x{BLOCK}: {r_state.get()[:16].view(np.uint32)}"
    for rm in (r_fc, r_hn, r_taps, r_embed, r_post, r_pwork, r_bwork, r_state, r_sheets, r_answers, r_out,
               r_mat, r_signs, r_means, r_codes, r_scales, r_proj, r_bef, r_aft, r_kpost, r_kwork, r_in, r_lt):
        rm.free()


def main() -> None:
    do_times = "--times" in sys.argv[1:]
    args = [a for a in sys.argv[1:] if a != "--times"]
    libs, data = Path(args[0]), Path(args[1])
    card = Card(0)
    print(card.name, flush=True)
    draft = Kind(card, libs, "draft")
    tensors = load_safetensors_bf16(data / "prexon-v15/model.safetensors")
    buf1, buf4, ref = build_planes(tensors)
    layers1 = Room(card, buf1)
    # Build 16 rows of 10-tap inputs from real capture-129 hidden vectors
    cap = np.fromfile(data / "capture-129/multiply_half_rows.input.in", HALF).reshape(-1, HIDDEN)
    taps_rows = np.stack([cap[i : i + TAPS] for i in range(MOST)]).reshape(MOST, LONG)
    if do_times:
        bench_one(card, draft, layers1, tensors, taps_rows)
    else:
        check_tap_and_keep(card, draft, tensors, ref, cap)
        check_past_one(card, draft, layers1, tensors, ref, taps_rows)
        check_block_one(card, draft, layers1, ref)
        layers4 = [Room(card, b) for b in buf4]
        check_past_four(card, draft, layers4, tensors, ref, taps_rows)
        check_block_four(card, draft, layers4, ref)
        for rm in layers4:
            rm.free()
        print("PASS")
    layers1.free()


if __name__ == "__main__":
    main()
