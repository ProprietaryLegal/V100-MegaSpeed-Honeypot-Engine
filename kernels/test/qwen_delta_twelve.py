# SPDX-License-Identifier: Apache-2.0
"""qwen_delta_twelve.py LIBS DATA [--times] | --unit: check and time twelve-bit Delta layer on one card.

Check mode (3090):
  python3 kernels/test/qwen_delta_twelve.py build/NAME/ptx data
Time mode (V100):
  python3 kernels/test/qwen_delta_twelve.py build/NAME/sm --times data

Verifies:
1. Bit-for-bit equality between state_qwen_delta_one (FP16) and state_qwen_delta_twelve_one (12-bit)
   for 1 to 16 rows (1..8 single chat, 9..16 multi-chat, fresh and taped pending states) when weights
   are held exactly in twelve bits.
2. Accuracy on unmodified tp1 weights against FP16 and FP64.
3. Spoiled weight detection (1-bit flip in matrix and in last) and invalid argument refusal.
4. --times: alternating FP16 vs 12-bit laps across 8 cold Delta layers (alone and with real MoE layers
   in between, as the round meets it) at 1x1, 1x4, 1x8, and 2x8.
"""
from __future__ import annotations

import argparse
import ctypes as C
import sys
import time
from pathlib import Path

import numpy as np

KERNELS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(KERNELS / p) for p in ("test", "links/tests", "experts/test", "state")]
import qwen_delta_test as delta4  # noqa: E402
import qwen_moe as moe4  # noqa: E402
from card import Card, Kind, Room  # noqa: E402
from qwen_letters import FLOAT, HALF, HIDDEN, INNER, MOST, PARTS, ROWS, STREAMS, errors, mixed, rounded, same  # noqa: E402

FRONT_MOST, FRONT_REST, BACK_MOST, BACK_REST = 0xA7E0A7E0, 0x18181818, 0x1F581F58, 0xA0A0A0A0

WIDE, PAST, HEADS, KEYS, VALUES, MIXED = 128, 3, 32, 2048, 4096, 8192
CHATS, SLOTS, FRESH = 8, 9, 32
PLACES = [3, 0, 8, 5, 1, 7, 2, 6]
TIME_LAYERS = (1, 2, 4, 5, 6, 8, 9, 10)

LETTER1 = np.dtype([
    ("sums", HALF, (PARTS, MOST, HIDDEN // PARTS)),
    ("hidden", HALF, (HIDDEN // 8, MOST, 8)),
    ("inner", HALF, (MOST, INNER)),
    ("gains", FLOAT, (STREAMS, MOST)),
    ("spare", np.uint32, 64),
])
POST1 = np.dtype([("page", np.uint32), ("spare", np.uint32, 63), ("pages", LETTER1, (3, 1))])
WORK1 = np.dtype([
    ("between", np.uint32, (2, MOST * 16 * (64 * 16 + 64 * 2))),
    ("size", FLOAT, (3, MOST, STREAMS)),
    ("ready", np.uint32, 3),
    ("spare", np.uint32, 13),
])
TAPE1 = np.dtype([
    ("window", HALF, (PAST + ROWS, MIXED)),
    ("keys", FLOAT, (ROWS, KEYS)),
    ("rises", FLOAT, (ROWS, VALUES)),
    ("stays", FLOAT, (ROWS, HEADS)),
])
PAGE1 = np.dtype([
    ("mixed", FLOAT, (MOST, MIXED)),
    ("gates", FLOAT, (2, MOST, HEADS)),
    ("opened", FLOAT, (MOST, VALUES)),
    ("squares", FLOAT, (MOST, HEADS, 32)),
    ("output", HALF, (MOST, VALUES)),
])
DWORK1 = np.dtype([
    ("page", np.uint32),
    ("next", np.uint32),
    ("through", np.uint32),
    ("spare", np.uint32, 61),
    ("pages", PAGE1, 2),
])
assert LETTER1.itemsize == 139776 and POST1.itemsize == 419584 and WORK1.itemsize == 2360128
assert TAPE1.itemsize == 377856 and DWORK1.itemsize == 1974528
STRIDE1 = 2 * TAPE1.itemsize + 4096


def exponent(matrix: np.ndarray) -> int:
    most, by = float(np.abs(matrix.astype(np.float32)).max()), 0
    while most >= 2.0 ** (by - 2):
        by += 1
    return by


def patterns_single(matrix: np.ndarray, by: int) -> np.ndarray:
    """Single-rounding FP16 -> 12-bit FP16 patterns (bottom 3 bits and bit 14 zero), matching crates/pack/src/twelve.rs."""
    f32 = matrix.astype(np.float32)
    sign = matrix.view(np.uint16) & np.uint16(0x8000)
    abs_f32 = np.abs(f32)
    # Normal range (>= 2^(by - 17)): multiply by 2^(3 - by), round mantissa to multiple of 8 (ties to even).
    scaled = (abs_f32 * np.float32(2.0 ** (3 - by))).astype(np.float16).view(np.uint16)
    rest = scaled & np.uint16(7)
    inc = np.where((rest > 4) | ((rest == 4) & (((scaled >> 3) & 1) == 1)), np.uint16(8), np.uint16(0))
    norm_size = (scaled & ~np.uint16(7)) + inc
    # Subnormal range (< 2^(by - 17)): round once straight to a multiple of 2^(by - 24).
    sub_mask = abs_f32 < np.float32(2.0 ** (by - 17))
    sub_units = np.rint(abs_f32 / np.float32(2.0 ** (by - 24))).astype(np.uint16)
    size = np.where(sub_mask, sub_units << np.uint16(3), norm_size)
    assert int(size.max()) < 0x4000, f"12-bit overflow: max={int(size.max()):#x} by={by}"
    return (sign | size).astype(np.uint16)


def settled_single(matrix: np.ndarray) -> tuple[np.ndarray, int]:
    """Exact FP16 weights represented by the 12-bit codes (single-rounding), and `by`."""
    by = exponent(matrix)
    pat = patterns_single(matrix, by)
    rec = (pat.view(np.float16).astype(np.float32) * np.float32(2.0 ** (by - 3))).astype(np.float16)
    return rec, by


def encode_qwen(matrix: np.ndarray) -> tuple[np.ndarray, int]:
    """Encode FP16 [N, K] into Qwen 12-bit coalesced unit layout [N//8, K//128, 3, 32, 4] uint32 and `by`.

    Unit (strip, unit_k) holds 8 outputs x 128 inputs in 1,536 bytes (12 whole 128-byte L2 cache lines).
    Lane l (0..31) owns Seat(l).line = (l & 3) + (l >> 4)*4 and Seat(l).group = (l >> 2) & 3,
    loading 3 coalesced uint4s for steps j = 0..3 at columns unit_k*128 + (4*j + group)*8 .. +7.
    """
    n_out, k_in = matrix.shape
    assert n_out % 8 == 0 and k_in % 128 == 0, (n_out, k_in)
    by = exponent(matrix)
    pat = patterns_single(matrix, by).astype(np.uint32)
    x = pat.reshape(n_out // 8, 8, k_in // 128, 4, 4, 4, 2)
    pairs = x[..., 0] | (x[..., 1] << np.uint32(16))  # [strip, line(8), unit, j(4), group(4), pair(4)]
    turn = lambda v, up: ((v << np.uint32(up)) | (v >> np.uint32(32 - up))) & np.uint32(0xFFFFFFFF)  # noqa: E731
    a, b, c, d = (pairs[..., k] for k in range(4))
    w0 = (a & np.uint32(FRONT_MOST)) | turn(b & np.uint32(BACK_MOST), 8)
    w1 = (c & np.uint32(FRONT_MOST)) | turn(d & np.uint32(BACK_MOST), 8)
    w2 = (a & np.uint32(FRONT_REST)) | (b & np.uint32(BACK_REST)) | turn(c & np.uint32(FRONT_REST), 30) | turn(d & np.uint32(BACK_REST), 1)
    words = np.stack([w0, w1, w2], axis=-1)  # [strip, line(8), unit, j(4), group(4), word(3)]
    words = words.transpose(0, 2, 4, 1, 3, 5).reshape(n_out // 8, k_in // 128, 4, 8, 12)
    lane = np.arange(32)
    by_lane = words[:, :, (lane >> 2) & 3, (lane & 3) + (lane >> 4) * 4, :]  # [strip, unit, lane(32), 12]
    out = by_lane.reshape(n_out // 8, k_in // 128, 32, 3, 4).transpose(0, 1, 3, 2, 4)
    return np.ascontiguousarray(out, dtype=np.uint32), by


def decode_qwen(codes: np.ndarray, by: int) -> np.ndarray:
    """Reference CPU decoder mirroring honeypot::twelve::open() in kernels/common/twelve.cuh."""
    n_strips, n_units = codes.shape[:2]
    assert codes.shape == (n_strips, n_units, 3, 32, 4)
    turn = lambda v, up: ((v << np.uint32(up)) | (v >> np.uint32(32 - up))) & np.uint32(0xFFFFFFFF)  # noqa: E731

    def open_three(first: np.ndarray, second: np.ndarray, both: np.ndarray) -> np.ndarray:
        r0 = (first & np.uint32(FRONT_MOST)) | (both & np.uint32(FRONT_REST))
        r1 = (turn(first, 24) & np.uint32(BACK_MOST)) | (both & np.uint32(BACK_REST))
        r2 = (second & np.uint32(FRONT_MOST)) | (turn(both, 2) & np.uint32(FRONT_REST))
        r3 = (turn(second, 24) & np.uint32(BACK_MOST)) | (turn(both, 31) & np.uint32(BACK_REST))
        return np.stack([r0, r1, r2, r3], axis=-1)  # [..., 4] uint32 = 8 halfs

    a, b, c = codes[:, :, 0], codes[:, :, 1], codes[:, :, 2]  # [strip, unit, 32, 4]
    j0 = open_three(a[..., 0], a[..., 1], a[..., 2])
    j1 = open_three(a[..., 3], b[..., 0], b[..., 1])
    j2 = open_three(b[..., 2], b[..., 3], c[..., 0])
    j3 = open_three(c[..., 1], c[..., 2], c[..., 3])
    # [strip, unit, lane(32), j(4), pair(4)]
    opened = np.stack([j0, j1, j2, j3], axis=3)
    # Invert lane -> (group, line)
    out = np.empty((n_strips, 8, n_units, 4, 4, 4), dtype=np.uint32)
    for lane in range(32):
        group, line = (lane >> 2) & 3, (lane & 3) + (lane >> 4) * 4
        out[:, line, :, :, group, :] = opened[:, :, lane, :, :]
    halves = np.empty((*out.shape, 2), dtype=np.uint16)
    halves[..., 0] = (out & np.uint32(0xFFFF)).astype(np.uint16)
    halves[..., 1] = (out >> np.uint32(16)).astype(np.uint16)
    pat = halves.reshape(n_strips * 8, n_units * 128)
    return (pat.view(np.float16).astype(np.float32) * np.float32(2.0 ** (by - 3))).astype(np.float16)


def unit_test() -> None:
    """CPU-only verification of encode_qwen / decode_qwen layout and exactness."""
    rng = np.random.default_rng(42)
    # 1. All 4,096 12-bit code patterns at every position of an 8x512 block.
    all_codes = np.array([(s << 15) | (m << 3) for s in range(2) for m in range(2048)], dtype=np.uint16).view(np.float16)
    for shift in range(8):
        mat = np.roll(all_codes, shift).reshape(8, 512)
        packed, by = encode_qwen(mat)
        assert by == 3 and packed.nbytes == mat.nbytes * 3 // 4
        got = decode_qwen(packed, by)
        assert np.array_equal(got.view(np.uint16), mat.view(np.uint16)), f"mismatch at shift {shift}"
    # 2. Random BF16 matrices in Qwen shapes (strip count x 2048 and 4096) across by = 0..5.
    for n_out, k_in, scale in ((16, 2048, 0.2), (24, 2048, 3.0), (16, 4096, 1.5), (32, 128, 7.0)):
        raw_f32 = (rng.standard_normal((n_out, k_in)).astype(np.float32) * scale)
        # Convert to exact BF16 then FP16
        bf16_f32 = (raw_f32.view(np.uint32) & np.uint32(0xFFFF0000)).view(np.float32)
        mat = bf16_f32.astype(np.float16)
        want, by0 = settled_single(mat)
        packed, by = encode_qwen(mat)
        assert by == by0 and packed.nbytes == n_out * k_in * 3 // 2
        got = decode_qwen(packed, by)
        assert np.array_equal(got, want), f"roundtrip failed for {(n_out, k_in, scale)}"
    # 3. Verify single-rounding beats double-rounding at 3.51 * 2^-24 with by=3.
    step = 2.0 ** (3 - 24)
    w = np.zeros((8, 128), dtype=np.float16)
    w[0, 0] = np.float16(1.5)  # forces by=3
    w[0, 1] = np.float16(3.5 * 2.0 ** -24 * 8)  # exact half-way subnormal
    w[0, 2] = np.float16(3.51 * step)  # closer to 4*step than 3*step
    want, by = settled_single(w)
    assert by == 3
    assert abs(float(want[0, 2]) - float(w[0, 2])) <= 0.5 * step + 1e-12
    print("UNIT PASS")


def run_delta_one(card: Card, state: Kind, door_name: str, w_rooms: dict[str, Room], mix_rooms: dict[str, Room],
                  chats_x: list[np.ndarray], chats_wide: list[np.ndarray], chats_gains: list[np.ndarray],
                  begin_states: np.ndarray, begin_tails: np.ndarray,
                  parts: list[tuple[int, int, int, int]], scale: tuple[float, float] | None = None,
                  tapes_init: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Run state_qwen_delta_one or state_qwen_delta_twelve_one and return outputs + states."""
    slots = [PLACES[c] for c, *_ in parts]
    rows = sum(n for _, _, n, _ in parts)
    x = np.concatenate([chats_x[c][first : first + n] for c, first, n, _ in parts], axis=0)
    wide = np.concatenate([chats_wide[c][first : first + n] for c, first, n, _ in parts], axis=0)
    gains = np.concatenate([chats_gains[c][first : first + n] for c, first, n, _ in parts], axis=0)
    words = np.full((SLOTS, 4), 15, np.uint32)
    words[slots, 0] = [word for *_, word in parts]
    full = lambda a: tuple(a) + (0,) * (CHATS - len(a))  # noqa: E731

    r_state = Room(card, np.zeros(256, np.uint8))
    r_post = Room(card, np.zeros(POST1.itemsize, np.uint8))
    r_hidden = Room(card, np.ascontiguousarray(x))
    r_pending = Room(card, words)
    r_before = Room(card, np.ascontiguousarray(begin_states))
    r_tail = Room(card, np.ascontiguousarray(begin_tails))
    tapes0 = np.full((SLOTS, STRIDE1), 77, np.uint8) if tapes_init is None else np.ascontiguousarray(tapes_init)
    r_tapes = Room(card, tapes0)
    r_wide = Room(card, np.ascontiguousarray(wide))
    r_mixed = Room(card, np.full((rows, HIDDEN), 7, HALF))
    r_gains = Room(card, np.ascontiguousarray(gains))
    r_mix_work = Room(card, np.zeros(WORK1.itemsize // 4, FLOAT))
    r_work = Room(card, np.zeros(DWORK1.itemsize // 4, np.uint32))

    fields: dict[str, object] = dict(
        rows=rows, slots=SLOTS, which=full(slots), counts=full([n for _, _, n, _ in parts]), stride=STRIDE1,
        state=r_state, post=r_post, hidden=r_hidden, pending=r_pending,
        before=r_before, tail=r_tail, tapes=r_tapes, wide=r_wide, mixed=r_mixed, gains=r_gains,
        mix_work=r_mix_work, work=r_work, **w_rooms, **mix_rooms,
    )
    if scale is not None:
        fields["scale"] = scale
    try:
        state.door(door_name, **fields)()
        card.wait()
        assert not r_state.get().any(), f"{door_name} fault {r_state.get().view(np.uint32)[0]}"
        work = r_work.get().view(DWORK1)[0]
        assert work["page"] == 1 and not work["next"] and not work["through"], "work counters not reset"
        assert not np.ascontiguousarray(work["pages"][1]).view(np.uint8).any(), "old work page not zeroed"
        tapes_out = r_tapes.get()
        before_out = r_before.get()
        away = [s for s in range(SLOTS) if s not in slots]
        assert same(before_out[away], begin_states[away]), "untouched slot state modified"
        assert same(tapes_out[away], tapes0[away]), "untouched slot tape modified"
        assert (tapes_out[:, 2 * TAPE1.itemsize :] == 77).all(), "bytes behind tapes modified"
        return {
            "mixed": r_mixed.get().copy(),
            "wide": r_wide.get().copy(),
            "gains": r_gains.get().copy(),
            "before": before_out.copy(),
            "tapes": tapes_out.copy(),
            "output": work["pages"][0]["output"][:rows].copy(),
        }
    finally:
        for rm in (r_state, r_post, r_hidden, r_pending, r_before, r_tail, r_tapes, r_wide, r_mixed, r_gains, r_mix_work, r_work):
            rm.free()


def check(card: Card, libs: Path, data: Path) -> None:
    state = Kind(card, libs, "state")
    pack = moe4.Pack(data / "tp1/rank0.hpk")
    capture = data / "capture-129"
    take = lambda name, kind, *shape: np.fromfile(capture / name, kind).reshape(shape)  # noqa: E731
    text = take("multiply_half_rows.input.in", HALF, -1, HIDDEN)
    wide_all = take("state_inject.wide.in", FLOAT, -1, STREAMS, HIDDEN)
    gains_all = take("state_inject.gains.in", FLOAT, -1, STREAMS)
    w_raw = delta4.weights(pack, 1)
    mix_raw = moe4.mixer(pack, "layers.1.mlp_hyper_connection")
    starts = [len(text) - ROWS * (c + 1) for c in range(CHATS)]
    ref_full = delta4.whole(text, take("state_delta.past.in", HALF, PAST, 8192),
                            take("state_delta.before.in", FLOAT, 32, WIDE, WIDE), w_raw,
                            range(starts[-1], starts[0] + 1, ROWS))
    chats_x = [text[s : s + ROWS] for s in starts]
    chats_wide = [wide_all[s : s + ROWS] for s in starts]
    chats_gains = [gains_all[s : s + ROWS] for s in starts]
    begin_states = np.full((SLOTS, HEADS, WIDE, WIDE), 5, FLOAT)
    begin_tails = np.full((SLOTS, PAST, MIXED), 3, HALF)
    for c, slot in enumerate(PLACES):
        begin_states[slot] = ref_full["states"][starts[c]].astype(FLOAT)
        begin_tails[slot] = ref_full["window"][starts[c] : starts[c] + PAST].astype(HALF)

    # Settle matrix, last, mix_down & mix_up so FP16 and 12-bit hold the EXACT same weights.
    mat_exact, by_m = settled_single(w_raw["matrix"])
    last_exact, by_l = settled_single(w_raw["last"])
    md_exact, by_md = settled_single(mix_raw["down"])
    mu_exact, by_mu = settled_single(mix_raw["up"])
    mat_codes, by_m2 = encode_qwen(w_raw["matrix"])
    last_codes, by_l2 = encode_qwen(w_raw["last"])
    md_codes, by_md2 = encode_qwen(mix_raw["down"])
    mu_codes, by_mu2 = encode_qwen(mix_raw["up"])
    assert (by_m, by_l, by_md, by_mu) == (by_m2, by_l2, by_md2, by_mu2)
    scales = tuple(float(2.0 ** (b - 3)) for b in (by_m, by_l, by_md, by_mu))

    common_w = {k: Room(card, np.ascontiguousarray(w_raw[k])) for k in ("conv", "decay", "bias", "norm")}
    common_m = {"mix_norm": Room(card, np.ascontiguousarray(mix_raw["norm"])), "mix_block": Room(card, np.ascontiguousarray(mix_raw["block"]))}
    mix_exact = common_m | {"mix_down": Room(card, np.ascontiguousarray(md_exact)), "mix_up": Room(card, np.ascontiguousarray(mu_exact))}
    mix_raw_r = common_m | {"mix_down": Room(card, np.ascontiguousarray(mix_raw["down"])), "mix_up": Room(card, np.ascontiguousarray(mix_raw["up"]))}
    mix_12 = common_m | {"mix_down": Room(card, md_codes), "mix_up": Room(card, mu_codes)}
    fp16_exact_rooms = common_w | {"matrix": Room(card, np.ascontiguousarray(mat_exact)), "last": Room(card, np.ascontiguousarray(last_exact))}
    twelve_rooms = common_w | {"matrix": Room(card, mat_codes), "last": Room(card, last_codes)}

    # 1. Exact byte-for-bit equality for 1..16 rows (every single row count 1..16, single chat & multi-chat!)
    cases: list[list[tuple[int, int, int, int]]] = []
    for r in range(1, 9):
        cases.append([(0, 0, r, FRESH)])
    for r in range(9, 17):
        cases.append([(0, 0, 8, FRESH), (1, 0, r - 8, FRESH)])
    cases.append([(0, 0, 2, FRESH), (1, 0, 2, FRESH), (2, 0, 2, FRESH), (3, 0, 2, FRESH),
                  (4, 0, 2, FRESH), (5, 0, 2, FRESH), (6, 0, 2, FRESH), (7, 0, 2, FRESH)])  # 8 chats x 2 = 16 rows
    for parts in cases:
        got_fp16 = run_delta_one(card, state, "qwen_delta_one", fp16_exact_rooms, mix_exact,
                                 chats_x, chats_wide, chats_gains, begin_states, begin_tails, parts)
        got_12 = run_delta_one(card, state, "qwen_delta_twelve_one", twelve_rooms, mix_12,
                               chats_x, chats_wide, chats_gains, begin_states, begin_tails, parts, scale=scales)
        for key in ("output", "mixed", "wide", "gains", "before", "tapes"):
            assert same(got_12[key], got_fp16[key]), f"exact 12b != FP16 on {parts} field {key}"
    print(f"exact weights: 1..16 rows ({len(cases)} shapes, 1..8 chats) bit-for-bit identical to FP16", flush=True)

    # Also check taped pending state update (non-fresh): run 8 rows fresh to populate tape 0, then advance with stay=5!
    first_12 = run_delta_one(card, state, "qwen_delta_twelve_one", twelve_rooms, mix_12,
                             chats_x, chats_wide, chats_gains, begin_states, begin_tails, [(0, 0, 8, FRESH + 16)], scale=scales)
    next_fp16 = run_delta_one(card, state, "qwen_delta_one", fp16_exact_rooms, mix_exact,
                              chats_x, chats_wide, chats_gains, begin_states, begin_tails, [(0, 5, 3, 5)], tapes_init=first_12["tapes"])
    next_12 = run_delta_one(card, state, "qwen_delta_twelve_one", twelve_rooms, mix_12,
                            chats_x, chats_wide, chats_gains, begin_states, begin_tails, [(0, 5, 3, 5)], scale=scales, tapes_init=first_12["tapes"])
    for key in ("output", "mixed", "wide", "gains", "before", "tapes"):
        assert same(next_12[key], next_fp16[key]), f"taped pending 12b != FP16 on {key}"
    print("exact weights: taped pending state bit-for-bit identical to FP16", flush=True)

    # 2. Unmodified tp1 weights: compare 12-bit against raw FP16 and FP64 reference.
    fp16_raw_rooms = common_w | {"matrix": Room(card, np.ascontiguousarray(w_raw["matrix"])), "last": Room(card, np.ascontiguousarray(w_raw["last"]))}
    want0 = delta4.whole(chats_x[0], begin_tails[PLACES[0]], begin_states[PLACES[0]], w_raw)
    want_mix = mixed(chats_wide[0], chats_gains[0], want0["output"] @ w_raw["last"].astype(np.float64).T, mix_raw)
    raw_fp16 = run_delta_one(card, state, "qwen_delta_one", fp16_raw_rooms, mix_raw_r,
                             chats_x, chats_wide, chats_gains, begin_states, begin_tails, [(0, 0, 8, FRESH)])
    raw_12 = run_delta_one(card, state, "qwen_delta_twelve_one", twelve_rooms, mix_12,
                           chats_x, chats_wide, chats_gains, begin_states, begin_tails, [(0, 0, 8, FRESH)], scale=scales)
    e_out_16, e_out_12 = errors(raw_fp16["output"], want0["output"]), errors(raw_12["output"], want0["output"])
    e_mix_16, e_mix_12 = errors(raw_fp16["mixed"], want_mix["hidden"]), errors(raw_12["mixed"], want_mix["hidden"])
    e_vs_16 = errors(raw_12["output"], raw_fp16["output"].astype(np.float64))
    print(f"raw tp1 1x8: output err vs FP64: fp16={e_out_16[0]:.3e} 12b={e_out_12[0]:.3e} (12b vs fp16={e_vs_16[0]:.3e})", flush=True)
    print(f"raw tp1 1x8: mixed  err vs FP64: fp16={e_mix_16[0]:.3e} 12b={e_mix_12[0]:.3e}", flush=True)
    assert e_out_12[0] <= max(e_out_16[0] * 1.02, 1e-6) and e_out_12[0] <= rounded(want0["output"])
    assert e_mix_12[0] <= max(e_mix_16[0] * 1.02, 1e-6) and e_mix_12[0] <= rounded(want_mix["hidden"])

    # 3. Spoiled weight detection: flipping 1 bit (top exponent bit 13) in matrix, last, mix_down, mix_up MUST change output!
    for which_name, src_codes, is_mix in (("matrix", mat_codes, False), ("last", last_codes, False), ("mix_down", md_codes, True), ("mix_up", mu_codes, True)):
        bad = src_codes.copy()
        bad[0, 0, 0, 0, 0] ^= np.uint32(1 << 13)  # top exponent bit of weight 0 in word 0 (FrontMost)
        bad_room = Room(card, bad)
        bad_rooms = dict(twelve_rooms)
        bad_mix = dict(mix_12)
        if is_mix:
            bad_mix[which_name] = bad_room
        else:
            bad_rooms[which_name] = bad_room
        try:
            got_bad = run_delta_one(card, state, "qwen_delta_twelve_one", bad_rooms, bad_mix,
                                    chats_x, chats_wide, chats_gains, begin_states, begin_tails, [(0, 0, 8, FRESH)], scale=scales)
            changed = any(not same(got_bad[k], raw_12[k]) for k in ("output", "wide", "mixed"))
            assert changed, f"spoiled {which_name} weight was NOT caught!"
        finally:
            bad_room.free()
    print("spoiled weights: 1-bit corruption in matrix, last, mix_down, mix_up all caught", flush=True)

    # 4. Invalid scale refusal.
    for idx in range(4):
        bad_scale = list(scales)
        bad_scale[idx] = 0.0
        try:
            run_delta_one(card, state, "qwen_delta_twelve_one", twelve_rooms, mix_12,
                          chats_x, chats_wide, chats_gains, begin_states, begin_tails, [(0, 0, 1, FRESH)], scale=tuple(bad_scale))
            raise AssertionError(f"invalid scale {bad_scale} was accepted!")
        except RuntimeError:
            pass
    print("invalid scale refusal: passed", flush=True)

    for rm in (*common_w.values(), *common_m.values(), mix_exact["mix_down"], mix_exact["mix_up"],
               mix_raw_r["mix_down"], mix_raw_r["mix_up"], mix_12["mix_down"], mix_12["mix_up"],
               fp16_exact_rooms["matrix"], fp16_exact_rooms["last"],
               twelve_rooms["matrix"], twelve_rooms["last"], fp16_raw_rooms["matrix"], fp16_raw_rooms["last"]):
        rm.free()


def bench(card: Card, libs: Path, data: Path) -> None:
    state = Kind(card, libs, "state")
    experts = Kind(card, libs, "experts")
    pack = moe4.Pack(data / "tp1/rank0.hpk")
    capture = data / "capture-129"
    text = np.fromfile(capture / "multiply_half_rows.input.in", HALF).reshape(-1, HIDDEN)[-MOST:]
    wide0 = np.fromfile(capture / "state_inject.wide.in", FLOAT).reshape(-1, STREAMS, HIDDEN)[-MOST:]
    gains0 = np.fromfile(capture / "state_inject.gains.in", FLOAT).reshape(-1, STREAMS)[-MOST:]

    # Load 8 cold Delta layers (>600 MB FP16, >470 MB 12-bit >> 6 MB V100 L2) + 8 real MoE layers in between.
    fp16_layers, twelve_layers, mix_layers, mix12_layers, moe_layers, layer_scales = [], [], [], [], [], []
    for layer in TIME_LAYERS:
        w = delta4.weights(pack, layer)
        mc, by_m = encode_qwen(w["matrix"])
        lc, by_l = encode_qwen(w["last"])
        mix_d = moe4.mixer(pack, f"layers.{layer}.mlp_hyper_connection")
        mdc, by_md = encode_qwen(mix_d["down"])
        muc, by_mu = encode_qwen(mix_d["up"])
        layer_scales.append(tuple(float(2.0 ** (b - 3)) for b in (by_m, by_l, by_md, by_mu)))
        common = {k: Room(card, np.ascontiguousarray(w[k])) for k in ("conv", "decay", "bias", "norm")}
        fp16_layers.append(common | {"matrix": Room(card, np.ascontiguousarray(w["matrix"])), "last": Room(card, np.ascontiguousarray(w["last"]))})
        twelve_layers.append(common | {"matrix": Room(card, mc), "last": Room(card, lc)})
        rn, rb = Room(card, np.ascontiguousarray(mix_d["norm"])), Room(card, np.ascontiguousarray(mix_d["block"]))
        mix_layers.append({"mix_norm": rn, "mix_block": rb, "mix_down": Room(card, np.ascontiguousarray(mix_d["down"])), "mix_up": Room(card, np.ascontiguousarray(mix_d["up"]))})
        mix12_layers.append({"mix_norm": rn, "mix_block": rb, "mix_down": Room(card, mdc), "mix_up": Room(card, muc)})
        base = f"layers.{layer}.mlp."
        md: dict[str, np.ndarray] = {
            "router": pack.half(base + "gate.weight"),
            "bypass": pack.half(base + "shared_expert_gate.weight"),
            "gate": pack.half(base + "shared_expert.gate_proj.weight"),
            "up": pack.half(base + "shared_expert.up_proj.weight"),
            "down": pack.half(base + "shared_expert.down_proj.weight"),
        }
        for key, kinds in (("13", ("gate", "up")), ("2", ("down",))):
            many = moe4.names(layer, *kinds)
            md["w" + key], md["s" + key] = pack.run(many), pack.run([n + "_scale" for n in many])
            md["g" + key] = np.array([pack.tensors[n]["global_scale"] for n in many[:: len(kinds)]], FLOAT)
        next_mix = moe4.mixer(pack, f"layers.{layer + 1}.attn_hyper_connection")
        moe_layers.append({k: Room(card, np.ascontiguousarray(v)) for k, v in md.items()} |
                          {f"mix_{k}": Room(card, np.ascontiguousarray(v)) for k, v in next_mix.items()})

    states = [Room(card, np.zeros((SLOTS, HEADS, WIDE, WIDE), FLOAT)) for _ in TIME_LAYERS]
    tails = [Room(card, np.zeros((SLOTS, PAST, MIXED), HALF)) for _ in TIME_LAYERS]
    tapes = [Room(card, np.zeros((SLOTS, STRIDE1), np.uint8)) for _ in TIME_LAYERS]
    r_hidden = Room(card, np.ascontiguousarray(text))
    r_mixed = Room(card, np.zeros((MOST, HIDDEN), HALF))
    r_wide = Room(card, np.ascontiguousarray(wide0))
    r_gains = Room(card, np.ascontiguousarray(gains0))
    r_state = Room(card, np.zeros(256, np.uint8))
    r_post = Room(card, np.zeros(POST1.itemsize, np.uint8))
    r_mix_work = Room(card, np.zeros(WORK1.itemsize // 4, FLOAT))
    r_work = Room(card, np.zeros(DWORK1.itemsize // 4, np.uint32))
    r_pending = Room(card, np.tile(np.array([FRESH, 0, 0, 0], np.uint32), (SLOTS, 1)))
    r_scores = Room(card, np.zeros((MOST, 32 * 3, 4), FLOAT))
    r_middle = Room(card, np.zeros((MOST * 8 + 1, MOST, 512), HALF))
    r_moe_work = Room(card, np.zeros(352, np.uint32))

    def build_graph(use_twelve: bool, with_moe: bool, chats: int, n: int):
        rows = chats * n
        which = tuple(range(chats)) + (0,) * (CHATS - chats)
        counts = (n,) * chats + (0,) * (CHATS - chats)
        calls = []
        for i in range(len(TIME_LAYERS)):
            common = dict(rows=rows, slots=SLOTS, which=which, counts=counts, stride=STRIDE1,
                          state=r_state, post=r_post, hidden=r_hidden, pending=r_pending,
                          before=states[i], tail=tails[i], tapes=tapes[i], wide=r_wide, mixed=r_mixed,
                          gains=r_gains, mix_work=r_mix_work, work=r_work)
            if use_twelve:
                calls.append(state.door("qwen_delta_twelve_one", scale=layer_scales[i], **common, **twelve_layers[i], **mix12_layers[i]))
            else:
                calls.append(state.door("qwen_delta_one", **common, **fp16_layers[i], **mix_layers[i]))
            if with_moe:
                calls.append(experts.door("qwen_moe_one", rows=rows, state=r_state, post=r_post,
                                          hidden=r_mixed, scores=r_scores, middle=r_middle, work=r_moe_work,
                                          wide=r_wide, gains=r_gains, mixed=r_hidden, mix_work=r_mix_work, **moe_layers[i]))
        return moe4.record(card, calls)

    # 1. Cold Delta alone (8 layers = 606 MB FP16 vs 471 MB 12-bit >> 6 MB L2)
    print("=== Cold Delta (8 distinct layers, FP16 vs 12-bit by turns) ===", flush=True)
    for chats, n in ((1, 1), (1, 4), (1, 8), (2, 8)):
        g_fp16 = build_graph(False, False, chats, n)
        g_12 = build_graph(True, False, chats, n)
        laps = []
        for lap in range(17):
            row = [0.0, 0.0]
            for idx in ((0, 1) if lap % 2 == 0 else (1, 0)):
                r_hidden.put(text)
                r_wide.put(wide0)
                r_gains.put(gains0)
                card.wait()
                time.sleep(0.008)
                row[idx] = card.microseconds((g_fp16, g_12)[idx], 1) / len(TIME_LAYERS)
            laps.append(row)
        laps = np.array(laps[1:])
        diff = laps[:, 1] - laps[:, 0]
        m16, m12 = float(np.median(laps[:, 0])), float(np.median(laps[:, 1]))
        # Exact weight + state traffic per layer (fresh): FP16=78.3 MB, 12b=61.5 MB
        print(f"delta {chats}x{n:1d} ({chats*n:2d}r): fp16={m16:7.2f} us/L ({78.3e3/m16:5.0f} GB/s)  "
              f"12b={m12:7.2f} us/L ({61.5e3/m12:5.0f} GB/s)  diff={float(np.median(diff)):+7.2f} us/L "
              f"({100*(m12-m16)/m16:+5.1f}%, laps {diff.min():+.2f}..{diff.max():+.2f})", flush=True)
        assert not r_state.get().any(), f"fault in delta bench {chats}x{n}"

    # 2. Cold Delta with real MoE layers passing by in between (as the round meets it)
    print("=== Cold Delta + MoE in between (8 full layers, FP16 vs 12-bit Delta by turns) ===", flush=True)
    for chats, n in ((1, 8), (2, 8)):
        g_fp16 = build_graph(False, True, chats, n)
        g_12 = build_graph(True, True, chats, n)
        laps = []
        for lap in range(17):
            row = [0.0, 0.0]
            for idx in ((0, 1) if lap % 2 == 0 else (1, 0)):
                r_hidden.put(text)
                r_wide.put(wide0)
                r_gains.put(gains0)
                card.wait()
                time.sleep(0.008)
                row[idx] = card.microseconds((g_fp16, g_12)[idx], 1) / len(TIME_LAYERS)
            laps.append(row)
        laps = np.array(laps[1:])
        diff = laps[:, 1] - laps[:, 0]
        m16, m12 = float(np.median(laps[:, 0])), float(np.median(laps[:, 1]))
        print(f"layer {chats}x{n:1d} ({chats*n:2d}r): fp16={m16:7.2f} us/L  12b={m12:7.2f} us/L  "
              f"diff={float(np.median(diff)):+7.2f} us/L (laps {diff.min():+.2f}..{diff.max():+.2f})", flush=True)
        assert not r_state.get().any(), f"fault in layer bench {chats}x{n}"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("libs", nargs="?", type=Path)
    p.add_argument("data", nargs="?", type=Path)
    p.add_argument("--times", action="store_true")
    p.add_argument("--unit", action="store_true")
    args = p.parse_args()
    if args.unit:
        unit_test()
        return
    assert args.libs is not None and args.data is not None, "usage: qwen_delta_twelve.py LIBS DATA [--times]"
    card = Card(0)
    print(card.name, flush=True)
    if args.times:
        bench(card, args.libs, args.data)
    else:
        check(card, args.libs, args.data)
        print("PASS")


if __name__ == "__main__":
    main()
