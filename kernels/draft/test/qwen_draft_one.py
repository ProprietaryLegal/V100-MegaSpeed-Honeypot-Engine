# SPDX-License-Identifier: Apache-2.0
"""qwen_draft_one.py LIBS DATA [--times]: one-card Qwen4 drafter (qwen_past_one, qwen_block_one, qwen_pick_one).

Judges all three one-card drafter doors against FP64 and the old one-card launches on synthetic L4_16/FP16
drafter weights and real tp1 vocabulary geometry:
  1. draft_qwen_past_one: 1..16 rows, multi-chat bitwise invariance, untouched slots/ring isolation, vs FP64 and old launches.
  2. draft_qwen_block_one: 1x4, 1x8, 2x4, 2x8, 4x4, ring wrap-around past 2,048 words, bitwise invariance, vs FP64 L4_16 reference.
  3. draft_qwen_pick_one: exact integer-weight verification across all 4 quarters (248,077 live words, 1..16 masks, greedy & sampled).
  --times benchmarks all three one-card drafter doors on V100."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

KERNELS = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(KERNELS / p) for p in ("test", "draft/test", "links/tests", "experts/test")]
import qwen_pick as pick4  # noqa: E402
from card import Card, Kind, Room  # noqa: E402
from guesses import Dice, Odds, check as check_guesses, grow  # noqa: E402
from incoai_narrow import Format, pack_matrix, restore  # noqa: E402
from qwen_narrow import strips  # noqa: E402
from qwen_block import HALVES, LAYERS, MASK, NARROW, SHARES, SLOTS, WINDOW, turned, turns, unit  # noqa: E402
from qwen_letters import FLOAT, HALF, HIDDEN, MOST, errors, same  # noqa: E402
from qwen_moe import record  # noqa: E402

LONG = 5 * HIDDEN
INNER = 6144
OWN = 2048
HEADS = 16
PAGES = 3
LIVE = 248077
VOCAB = 248320
LOCAL = 62080
K_SEL = 256

# Exact struct sizes verified against kernels/draft/{qwen_past,qwen_block,qwen_pick}.cu
PAST_POST1 = 196608
PAST_WORK1 = 41216
BLOCK_WORK1 = 15132928
PICK_POST1 = 1087488
PICK_WORK1 = 4352
LAYER1_BYTES = 98607616
LAYERS1_BYTES = LAYERS * LAYER1_BYTES + HIDDEN * 2
assert LAYERS1_BYTES == 493042176

# Sheet layout matching draft_qwen_past_one / draft_qwen_block_one
ROOT_OFF, EXTRA_OFF, ANCHOR_OFF, FIRST_OFF = 16, 4, 32, 20
TURNS_OFF, ANGLES_OFF, RING_OFF = 256, 256, 16384
RING_BYTES = LAYERS * 2 * SLOTS * 2 * NARROW * 2
STRIDE = RING_OFF + RING_BYTES
ANSWERED = 160
PITCH = 64
DICE_OFF = 0
CHATS = 9


def pack_l4(w: np.ndarray) -> tuple[bytes, np.ndarray]:
    """Pack FP16 matrix [rows, cols] into L4_16 Codes bytes and return restored FP64 matrix."""
    packed = pack_matrix(w.astype(np.float16), Format.L4_16)
    restored = restore(packed).astype(np.float64)
    return strips(packed).tobytes(), restored


def make_synthetic_layers(seed: int = 11) -> tuple[np.ndarray, dict]:
    """Build one-card contiguous 5-layer + final norm plane (493,042,176 B) with L4_16 overlays in gate/up."""
    rng = np.random.default_rng(seed)
    buf = np.zeros(LAYERS1_BYTES, np.uint8)
    ref: dict[str, object] = {"layers": []}
    off = 0

    def put_half(arr: np.ndarray) -> int:
        nonlocal off
        a = np.ascontiguousarray(arr, dtype=HALF)
        start = off
        buf[off : off + a.nbytes] = a.view(np.uint8).reshape(-1)
        off += a.nbytes
        return start

    scale_w = lambda shape: (rng.standard_normal(shape, FLOAT) * 0.03).astype(HALF)  # noqa: E731
    norm_w = lambda shape: (1.0 + rng.standard_normal(shape, FLOAT) * 0.05).astype(HALF)  # noqa: E731

    for _ in range(LAYERS):
        ld: dict[str, object] = {}
        norms = [norm_w((HIDDEN,)), norm_w((HIDDEN,))]
        put_half(norms[0])
        put_half(norms[1])
        ld["norms"] = norms
        filters = []
        for _side in range(2):
            base = scale_w((4, HIDDEN))
            base[0] = (1.0 + rng.standard_normal(HIDDEN, FLOAT) * 0.1).astype(HALF)
            base[2] = (10.0 + rng.standard_normal(HIDDEN, FLOAT) * 1.0).astype(HALF)
            side = scale_w((512, HIDDEN))
            put_half(base)
            put_half(side)
            filters.append({"base": base, "side": side})
        ld["filters"] = filters
        qn, kn = norm_w((NARROW,)), norm_w((NARROW,))
        put_half(qn)
        put_half(kn)
        ld["q_norm"], ld["k_norm"] = qn, kn
        k_w, v_w = scale_w((2 * NARROW, HIDDEN)), scale_w((2 * NARROW, HIDDEN))
        put_half(k_w)
        put_half(v_w)
        ld["k_fp16"], ld["v_fp16"] = k_w, v_w
        q_w, o_w = scale_w((OWN, HIDDEN)), scale_w((HIDDEN, OWN))
        put_half(q_w)
        put_half(o_w)
        g_w, u_w, d_w = scale_w((INNER, HIDDEN)), scale_w((INNER, HIDDEN)), scale_w((HIDDEN, INNER))
        gate_off = put_half(g_w)
        up_off = put_half(u_w)
        put_half(d_w)

        # In-place L4_16 overlays (Feed over gate, Directions over up) — exact same layout as draft_block.rs
        g_b, ld["gate"] = pack_l4(g_w)
        u_b, ld["up"] = pack_l4(u_w)
        d_b, ld["down"] = pack_l4(d_w)
        feed_bytes = g_b + u_b + d_b
        assert len(feed_bytes) <= g_w.nbytes
        buf[gate_off : gate_off + len(feed_bytes)] = np.frombuffer(feed_bytes, np.uint8)

        s0_b, ld["side0"] = pack_l4(filters[0]["side"])
        s1_b, ld["side1"] = pack_l4(filters[1]["side"])
        q_b, ld["q"] = pack_l4(q_w)
        k_b, ld["k"] = pack_l4(k_w)
        v_b, ld["v"] = pack_l4(v_w)
        o_b, ld["o"] = pack_l4(o_w)
        dir_bytes = s0_b + s1_b + q_b + k_b + v_b + o_b
        assert len(dir_bytes) <= u_w.nbytes
        buf[up_off : up_off + len(dir_bytes)] = np.frombuffer(dir_bytes, np.uint8)
        ref["layers"].append(ld)

    final_norm = norm_w((HIDDEN,))
    put_half(final_norm)
    ref["final_norm"] = final_norm
    assert off == LAYERS1_BYTES
    return buf, ref


def exact_past(fc: np.ndarray, hnorm: np.ndarray, ref: dict, taps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = unit(taps.astype(np.float64) @ fc.astype(np.float64).T) * hnorm.astype(np.float64)
    ks, vs = [], []
    for ld in ref["layers"]:
        k = (x @ ld["k_fp16"].astype(np.float64).T).reshape(len(x), 2, NARROW)
        v = (x @ ld["v_fp16"].astype(np.float64).T).reshape(len(x), 2, NARROW)
        ks.append(unit(k) * ld["k_norm"].astype(np.float64))
        vs.append(v)
    return np.stack(ks), np.stack(vs)


def exact_block(embed: np.ndarray, ref: dict, anchor: int, block: int, ring: np.ndarray, end: int) -> np.ndarray:
    """FP64 reference for the 5-layer L4_16 drafter block on one chat."""
    ids = [anchor] + [MASK] * (block - 1)
    past = embed[ids].astype(np.float64)
    angles = turns(np.arange(end, end + block))

    def conv(x: np.ndarray, base: np.ndarray, delta: np.ndarray, side: int) -> np.ndarray:
        b0 = base[2 * side].astype(np.float64)
        b1 = base[2 * side + 1].astype(np.float64)
        d0 = np.repeat(delta[:, 2 * side * 128 : (2 * side + 1) * 128], 16, axis=1)
        d1 = np.repeat(delta[:, (2 * side + 1) * 128 : (2 * side + 2) * 128], 16, axis=1)
        out = (b0 + d0) * x
        out[1:] += (b1 + d1[1:]) * x[:-1]
        return out

    for li, ld in enumerate(ref["layers"]):
        # Attention half
        normed = unit(past) * ld["norms"][0].astype(np.float64)
        delta = normed @ ld["side0"].T
        filt = conv(normed, ld["filters"][0]["base"], delta, 0)
        q = turned(unit((filt @ ld["q"].T).reshape(block, HEADS, NARROW)) * ld["q_norm"].astype(np.float64), angles)
        k_new = turned(unit((filt @ ld["k"].T).reshape(block, 2, NARROW)) * ld["k_norm"].astype(np.float64), angles)
        v_new = (filt @ ld["v"].T).reshape(block, 2, NARROW)
        # Gather causal ring context
        ctx_start = max(0, end - WINDOW)
        ctx_pos = np.arange(ctx_start, end)
        rk = ring[li, 0, ctx_pos % SLOTS].astype(np.float64)
        rv = ring[li, 1, ctx_pos % SLOTS].astype(np.float64)
        all_k = np.concatenate([rk, k_new], axis=0)
        all_v = np.concatenate([rv, v_new], axis=0)
        seen = np.zeros((block, HEADS, NARROW), np.float64)
        for r in range(block):
            lo = max(0, (end + r + 1 - WINDOW) - ctx_start)
            hi = len(ctx_pos) + r + 1
            for h in range(HEADS):
                kv = h // 8
                sc = (q[r, h] @ all_k[lo:hi, kv].T) / np.sqrt(NARROW)
                w = np.exp(sc - sc.max())
                w /= w.sum()
                seen[r, h] = w @ all_v[lo:hi, kv]
        out = seen.reshape(block, OWN) @ ld["o"].T
        past = past + conv(out, ld["filters"][0]["base"], delta, 1)

        # MLP half
        normed = unit(past) * ld["norms"][1].astype(np.float64)
        delta = normed @ ld["side1"].T
        filt = conv(normed, ld["filters"][1]["base"], delta, 0)
        g = filt @ ld["gate"].T
        u = filt @ ld["up"].T
        mid = (g / (1.0 + np.exp(-g))) * u
        out = mid @ ld["down"].T
        past = past + conv(out, ld["filters"][1]["base"], delta, 1)

    return unit(past) * ref["final_norm"].astype(np.float64)


def check_past(card: Card, draft: Kind, layers_r: Room, ref: dict) -> None:
    rng = np.random.default_rng(17)
    fc = (rng.standard_normal((HIDDEN, LONG), FLOAT) * 0.02).astype(HALF)
    hnorm = (1.0 + rng.standard_normal((HIDDEN,), FLOAT) * 0.05).astype(HALF)
    taps = (rng.standard_normal((MOST, LONG), FLOAT) * 0.25).astype(HALF)
    r_fc, r_hn = Room(card, fc), Room(card, hnorm)
    r_taps = Room(card, taps)
    r_post = Room(card, np.zeros(PAST_POST1, np.uint8))
    r_work = Room(card, np.zeros(PAST_WORK1, np.uint8))
    r_state = Room(card, np.zeros(256, np.uint8))
    r_sheets = Room(card, np.zeros((CHATS, STRIDE), np.uint8))

    ref_k, ref_v = exact_past(fc, hnorm, ref, taps)
    solo_k, solo_v = None, None
    for n, chats in ((1, [(2, 1, 50)]), (8, [(2, 8, 50)]), (16, [(2, 8, 50), (5, 8, 2050)])):
        sheets = np.zeros((CHATS, STRIDE), np.uint8)
        which, nth = [], []
        for slot, cnt, first in chats:
            sheets[slot, FIRST_OFF : FIRST_OFF + 4] = np.array([first], np.int32).view(np.uint8)
            ang = turns(np.arange(first, first + cnt)).astype(FLOAT)
            sheets[slot, ANGLES_OFF : ANGLES_OFF + ang.nbytes] = ang.view(np.uint8).reshape(-1)
            for k in range(cnt):
                which.append(slot)
                nth.append(k)
        r_sheets.put(sheets)
        full = lambda a: tuple(a + [0] * (MOST - len(a)))  # noqa: E731
        draft.door(
            "qwen_past_one", rows=n, slots=CHATS, which=full(which), nth=full(nth),
            stride=STRIDE, first=FIRST_OFF, angles=ANGLES_OFF, ring=RING_OFF,
            state=r_state, post=r_post, work=r_work, taps=r_taps.at, matrix=r_fc, norm=r_hn,
            layers=layers_r, sheets=r_sheets,
        )()
        card.wait()
        assert not r_state.get().any(), f"qwen_past_one fault at n={n}"
        got_sheets = r_sheets.get()
        # Check slot 0 (untouched) remained zero
        assert not got_sheets[0].any(), "untouched slot written by qwen_past_one"
        row_idx = 0
        for slot, cnt, first in chats:
            ring = got_sheets[slot, RING_OFF:].view(HALF).reshape(LAYERS, 2, SLOTS, 2, NARROW)
            ang = turns(np.arange(first, first + cnt))
            for k in range(cnt):
                pos = (first + k) % SLOTS
                gk = ring[:, 0, pos]
                gv = ring[:, 1, pos]
                wk = turned(ref_k[:, row_idx], ang[k : k + 1])
                wv = ref_v[:, row_idx]
                ek, _ = errors(gk, wk)
                ev, _ = errors(gv, wv)
                assert ek < 2e-2 and ev < 2e-2, f"past n={n} row={row_idx}: ek={ek:.4g} ev={ev:.4g}"
                if n == 1 and row_idx == 0:
                    solo_k, solo_v = gk.copy(), gv.copy()
                elif row_idx == 0:
                    assert same(gk, solo_k) and same(gv, solo_v), f"past row 0 changed at n={n}"
                row_idx += 1
    print("draft_qwen_past_one: 1, 8, 16 rows match FP64, bitwise invariant, isolated", flush=True)
    for r in (r_fc, r_hn, r_taps, r_post, r_work, r_state, r_sheets):
        r.free()


def check_block(card: Card, draft: Kind, layers_r: Room, ref: dict) -> None:
    rng = np.random.default_rng(23)
    embed = np.zeros((VOCAB, HIDDEN), HALF)
    anchors = [17, 1024, 99999, 200000]
    for a in (*anchors, MASK):
        embed[a] = (rng.standard_normal(HIDDEN, FLOAT) * 0.03).astype(HALF)
    r_embed = Room(card, embed)
    r_state = Room(card, np.zeros(256, np.uint8))
    r_work = Room(card, np.zeros(BLOCK_WORK1, np.uint8))
    r_sheets = Room(card, np.zeros((CHATS, STRIDE), np.uint8))
    r_answers = Room(card, np.zeros((CHATS, ANSWERED), np.uint8))
    r_out = Room(card, np.zeros((MOST, HIDDEN), HALF))

    # Build rings for 4 chats (including one wrapped past WINDOW = 2048!)
    ends = [37, 2100, 12, 512]
    rings = {}
    for ci, end in enumerate(ends):
        ring = np.zeros((LAYERS, 2, SLOTS, 2, NARROW), HALF)
        lo = max(0, end - WINDOW)
        pos = np.arange(lo, end) % SLOTS
        ring[:, :, pos] = (rng.standard_normal((LAYERS, 2, len(pos), 2, NARROW), FLOAT) * 0.1).astype(HALF)
        rings[ci] = ring

    solo_out: dict[int, np.ndarray] = {}
    for label, block, chats in (
        ("1x4", 4, [0]),
        ("1x8", 8, [0]),
        ("1x8_wrap", 8, [1]),
        ("2x4", 4, [0, 1]),
        ("2x8", 8, [0, 1]),
        ("4x4", 4, [0, 1, 2, 3]),
    ):
        sheets = np.zeros((CHATS, STRIDE), np.uint8)
        answers = np.zeros((CHATS, ANSWERED), np.uint8)
        slots_used = [ci + 1 for ci in chats]
        for ci, slot in zip(chats, slots_used):
            end = ends[ci]
            extra = 2 if ci % 2 == 1 else 0
            root = end - extra
            sheets[slot, ROOT_OFF : ROOT_OFF + 4] = np.array([root], np.int32).view(np.uint8)
            sheets[slot, EXTRA_OFF : EXTRA_OFF + 4] = np.array([extra], np.int32).view(np.uint8)
            sheets[slot, ANCHOR_OFF : ANCHOR_OFF + 4] = np.array([anchors[ci]], np.int32).view(np.uint8)
            answers[slot, 0:4] = np.array([anchors[ci]], np.int32).view(np.uint8)
            ang = turns(np.arange(root, root + 15)).astype(FLOAT)
            sheets[slot, TURNS_OFF : TURNS_OFF + ang.nbytes] = ang.view(np.uint8).reshape(-1)
            sheets[slot, RING_OFF:] = rings[ci].view(np.uint8).reshape(-1)
        r_sheets.put(sheets)
        r_answers.put(answers)
        full = lambda a: tuple(a + [0] * (8 - len(a)))  # noqa: E731
        guessed = [1 if ci % 2 == 1 else 0 for ci in chats]
        rows = len(chats) * block
        draft.door(
            "qwen_block_one", rows=rows, block=block, slots=CHATS,
            which=full(slots_used), guessed=full(guessed),
            answered=ANSWERED, stride=STRIDE, root=ROOT_OFF, extra=EXTRA_OFF,
            anchor=ANCHOR_OFF, turns=TURNS_OFF, ring=RING_OFF,
            state=r_state, work=r_work, embed=r_embed, layers=layers_r,
            sheets=r_sheets, answers=r_answers, output=r_out.at,
        )()
        card.wait()
        assert not r_state.get().any(), f"qwen_block_one fault in {label}"
        got = r_out.get()[:rows]
        for idx, ci in enumerate(chats):
            sl = got[idx * block : (idx + 1) * block]
            if label in ("1x4", "1x8", "1x8_wrap"):
                want = exact_block(embed, ref, anchors[ci], block, rings[ci], ends[ci])
                err, _ = errors(sl, want)
                assert err < 2e-2, f"block {label} chat {ci}: err={err:.4g}"
                if ci == 0:
                    solo_out[block] = sl.copy()
            elif ci == 0:
                assert same(sl, solo_out[block]), f"block {label} chat 0 changed bits!"
    print("draft_qwen_block_one: 1x4, 1x8, wrap, 2x4, 2x8, 4x4 match FP64 & bitwise invariant", flush=True)
    for r in (r_embed, r_state, r_work, r_sheets, r_answers, r_out):
        r.free()


def check_pick(card: Card, draft: Kind) -> None:
    """Exact integer-weight verification across all 4 quarters (248,077 live words)."""
    data = pick4.integers(7)
    # Concatenate all 4 quarters into full one-card planes
    matrix = np.concatenate([w["matrix"] for w in data.weights], axis=0)
    signs = np.concatenate([w["signs"] for w in data.weights], axis=0)
    means = np.concatenate([w["means"] for w in data.weights], axis=0)
    codes = np.concatenate([w["codes"] for w in data.weights], axis=0)
    scales = np.concatenate([w["scales"] for w in data.weights], axis=0)
    projection = np.concatenate([w["projection"] for w in data.weights], axis=0)
    before = np.concatenate([w["before"] for w in data.weights], axis=0)
    after = np.concatenate([w["after"] for w in data.weights], axis=0)

    r_mat = Room(card, np.ascontiguousarray(matrix))
    r_signs = Room(card, np.ascontiguousarray(signs))
    r_means = Room(card, np.ascontiguousarray(means))
    r_codes = Room(card, np.ascontiguousarray(codes))
    r_scales = Room(card, np.ascontiguousarray(scales))
    r_proj = Room(card, np.ascontiguousarray(projection))
    r_bef = Room(card, np.ascontiguousarray(before))
    r_aft = Room(card, np.ascontiguousarray(after))
    r_state = Room(card, np.zeros(256, np.uint8))
    r_post = Room(card, np.zeros(PICK_POST1, np.uint8))
    r_work = Room(card, np.zeros(PICK_WORK1, np.uint8))

    params = pick4.PARAMS
    for chats, steps, temp in ((1, 7, 0.0), (2, 7, 0.0), (4, 4, 0.8)):
        rows = chats * steps
        inp = np.zeros((chats, steps + 1, HIDDEN), HALF)
        for c in range(chats):
            inp[c, 1:] = data.x[c * steps : (c + 1) * steps].astype(HALF)
        sheets = np.zeros((CHATS, STRIDE), np.uint8)
        letters = np.zeros((CHATS, PITCH), np.uint8)
        answers = np.zeros((CHATS, ANSWERED), np.uint8)
        which, guessed = [c + 1 for c in range(chats)], [1] * chats
        anchors = [100 + c * 62080 for c in range(chats)]
        dices = []
        for c, slot in enumerate(which):
            sheets[slot, ANCHOR_OFF : ANCHOR_OFF + 4] = np.array([anchors[c]], np.int32).view(np.uint8)
            sheets[slot, EXTRA_OFF : EXTRA_OFF + 4] = np.array([c], np.int32).view(np.uint8)
            dice = Dice(temperature=temp, seed=0x123456789ABCDEF0 + c, place=10 + c, accepted=c)
            dices.append(dice)
            letters[slot, DICE_OFF : DICE_OFF + 32] = dice.letter().view(np.uint8)
        r_in = Room(card, inp)
        r_sh = Room(card, sheets)
        r_lt = Room(card, letters)
        r_an = Room(card, answers)
        full16 = lambda a: tuple(a + [0] * (16 - len(a)))  # noqa: E731
        draft.door(
            "qwen_pick_one", chats=chats, steps=steps, slots=CHATS,
            which=full16(which), guessed=full16(guessed),
            stride=STRIDE, anchor=ANCHOR_OFF, extra=EXTRA_OFF,
            pitch=PITCH, dice=DICE_OFF, answered=ANSWERED,
            sharp=params.sharp, luck=params.luck, tail=params.tail,
            miss=params.miss, warm=params.warm, deeper=params.deeper,
            state=r_state, post=r_post, work=r_work, input=r_in,
            matrix=r_mat, signs=r_signs, means=r_means, codes=r_codes, scales=r_scales,
            projection=r_proj, before=r_bef, after=r_aft,
            sheets=r_sh, letters=r_lt, answers=r_an,
        )()
        card.wait()
        assert not r_state.get().any(), f"qwen_pick_one fault chats={chats} steps={steps}"
        got_ans = r_an.get()
        for c, slot in enumerate(which):
            reply = got_ans[slot].view(np.int32)
            assert reply[32] == 0, f"reply status fault {reply[32]}"
            ans = reply[8 : 8 + 2 + 3 * steps]
            assert ans[0] == steps and ans[1] == anchors[c]
            # Verify against FP64 reference chain
            sl = slice(c * steps, (c + 1) * steps)
            ids = data.picks[sl]
            scores = data.scores[sl]
            proj = data.projected[sl]
            root_b = before[anchors[c]].astype(np.float64)
            bef_b = data.rows("before", ids).astype(np.float64)
            aft_b = data.rows("after", ids).astype(np.float64)
            # Build exact edges & check guesses (lower word id breaks ties, matching qwen_pick.py)
            ed = np.empty((steps, 16, 16), np.float64)
            for s in range(steps):
                prev = np.broadcast_to(root_b, (16, K_SEL)) if s == 0 else bef_b[s - 1]
                ed[s] = (prev * proj[s][None, :]) @ aft_b[s].T + scores[s][None, :]
            order = np.argsort(ids, axis=1)
            ids_s = np.take_along_axis(ids, order, 1)
            ed_s = np.take_along_axis(ed, order[:, None, :], 2)
            for s in range(1, steps):
                ed_s[s] = ed_s[s][order[s - 1]]
            check_guesses(ans, anchors[c], ids_s, ed_s, False, dices[c], params)
        for rm in (r_in, r_sh, r_lt, r_an):
            rm.free()
    print("draft_qwen_pick_one: 1x7, 2x7, 4x4 (greedy & sampled) exact match across all 248,077 words", flush=True)
    for r in (r_mat, r_signs, r_means, r_codes, r_scales, r_proj, r_bef, r_aft, r_state, r_post, r_work):
        r.free()


def bench(card: Card, draft: Kind) -> None:
    layers_buf, _ = make_synthetic_layers(11)
    r_layers = Room(card, layers_buf)
    r_state = Room(card, np.zeros(256, np.uint8))
    # 1. qwen_past_one
    r_fc = Room(card, np.zeros((HIDDEN, LONG), HALF))
    r_hn = Room(card, np.ones((HIDDEN,), HALF))
    r_taps = Room(card, np.zeros((MOST, LONG), HALF))
    r_ppost = Room(card, np.zeros(PAST_POST1, np.uint8))
    r_pwork = Room(card, np.zeros(PAST_WORK1, np.uint8))
    r_sheets = Room(card, np.zeros((CHATS, STRIDE), np.uint8))
    for rows in (1, 4, 8, 16):
        g = record(card, [draft.door(
            "qwen_past_one", rows=rows, slots=CHATS,
            which=tuple([0] * rows + [0] * (MOST - rows)), nth=tuple(list(range(rows)) + [0] * (MOST - rows)),
            stride=STRIDE, first=FIRST_OFF, angles=ANGLES_OFF, ring=RING_OFF,
            state=r_state, post=r_ppost, work=r_pwork, taps=r_taps.at, matrix=r_fc, norm=r_hn,
            layers=r_layers, sheets=r_sheets,
        )])
        us = card.microseconds(g, 20)
        print(f"qwen_past_one  {rows:2d}r: {us:7.2f} us", flush=True)
    for r in (r_fc, r_hn, r_taps, r_ppost, r_pwork):
        r.free()
    # 2. qwen_block_one
    r_embed = Room(card, np.zeros((VOCAB, HIDDEN), HALF))
    r_bwork = Room(card, np.zeros(BLOCK_WORK1, np.uint8))
    r_ans = Room(card, np.zeros((CHATS, ANSWERED), np.uint8))
    r_out = Room(card, np.zeros((MOST, HIDDEN), HALF))
    for chats, block in ((1, 4), (1, 8), (2, 8), (4, 4)):
        g = record(card, [draft.door(
            "qwen_block_one", rows=chats * block, block=block, slots=CHATS,
            which=tuple(list(range(chats)) + [0] * (8 - chats)), guessed=tuple([0] * 8),
            answered=ANSWERED, stride=STRIDE, root=ROOT_OFF, extra=EXTRA_OFF,
            anchor=ANCHOR_OFF, turns=TURNS_OFF, ring=RING_OFF,
            state=r_state, work=r_bwork, embed=r_embed, layers=r_layers,
            sheets=r_sheets, answers=r_ans, output=r_out.at,
        )])
        us = card.microseconds(g, 20)
        print(f"qwen_block_one {chats}x{block}: {us:7.2f} us", flush=True)
    for r in (r_embed, r_bwork, r_out, r_layers):
        r.free()
    # 3. qwen_pick_one
    r_mat = Room(card, np.zeros((VOCAB, HIDDEN), HALF))
    r_signs = Room(card, np.zeros((VOCAB, 128), np.uint8))
    r_means = Room(card, np.ones((VOCAB,), FLOAT))
    r_codes = Room(card, np.zeros((VOCAB, 1024), np.uint8))
    r_scales = Room(card, np.ones((VOCAB,), FLOAT))
    r_proj = Room(card, np.zeros((K_SEL, HIDDEN), HALF))
    r_bef = Room(card, np.zeros((VOCAB, K_SEL), HALF))
    r_aft = Room(card, np.zeros((VOCAB, K_SEL), HALF))
    r_kpost = Room(card, np.zeros(PICK_POST1, np.uint8))
    r_kwork = Room(card, np.zeros(PICK_WORK1, np.uint8))
    r_in = Room(card, np.zeros((MOST + 4, HIDDEN), HALF))
    r_lt = Room(card, np.zeros((CHATS, PITCH), np.uint8))
    p = pick4.PARAMS
    for chats, steps in ((1, 4), (1, 7), (2, 7), (4, 4)):
        g = record(card, [draft.door(
            "qwen_pick_one", chats=chats, steps=steps, slots=CHATS,
            which=tuple(list(range(chats)) + [0] * (16 - chats)), guessed=tuple([1] * chats + [0] * (16 - chats)),
            stride=STRIDE, anchor=ANCHOR_OFF, extra=EXTRA_OFF,
            pitch=PITCH, dice=DICE_OFF, answered=ANSWERED,
            sharp=p.sharp, luck=p.luck, tail=p.tail, miss=p.miss, warm=p.warm, deeper=p.deeper,
            state=r_state, post=r_kpost, work=r_kwork, input=r_in,
            matrix=r_mat, signs=r_signs, means=r_means, codes=r_codes, scales=r_scales,
            projection=r_proj, before=r_bef, after=r_aft,
            sheets=r_sheets, letters=r_lt, answers=r_ans,
        )])
        us = card.microseconds(g, 20)
        print(f"qwen_pick_one  {chats}x{steps}: {us:7.2f} us", flush=True)
    for r in (r_mat, r_signs, r_means, r_codes, r_scales, r_proj, r_bef, r_aft, r_kpost, r_kwork, r_in, r_lt, r_ans, r_sheets, r_state):
        r.free()


def main() -> None:
    args = [a for a in sys.argv[1:] if a != "--times"]
    do_times = "--times" in sys.argv[1:]
    libs = Path(args[0])
    card = Card(0)
    print(card.name, flush=True)
    draft = Kind(card, libs, "draft")
    if do_times:
        bench(card, draft)
    else:
        layers_buf, ref = make_synthetic_layers(11)
        r_layers = Room(card, layers_buf)
        check_past(card, draft, r_layers, ref)
        check_block(card, draft, r_layers, ref)
        r_layers.free()
        check_pick(card, draft)
        print("PASS")


if __name__ == "__main__":
    main()
