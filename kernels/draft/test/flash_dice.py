# SPDX-License-Identifier: Apache-2.0
"""Check draft_verify and draft_markov sampling on a card (V100 sm_70 or RTX 3090 compute_70).

  kernels/build.sh OUT/kernels compute_70 draft
  python3 -B kernels/draft/test/flash_dice.py OUT/kernels --faults OUT/faults

Checks draft_verify (1..=6 rows) and draft_markov (5 chained steps) on given logits across
temperatures 0, 0.7 and 1.0, several 64-bit keys and positions, against:
  (a) an independent CPU NumPy reference (including exact greedy tie-breaking and non-finite guards),
  (b) draft_spark_flat + draft_spark_verify + draft_spark_confirm and draft_spark_chain on the same
      logits, key and position.

With --faults WORK, also builds both faults in flash_dice_faults.json (position off by one; noise
left out) with kernels/test/one_kind.sh and asserts that both draft_verify and draft_markov catch
each fault independently.

With --selftest (no card needed), verifies the CPU reference, Q4 Markov packing, top-1/top-2 margins,
and fault patches.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

H, V, RANK = 5120, 129280, 256
MARKOV_SPAN = 2 * H + 1024 * V + 2 * (H + RANK)
CALIB = slice(H - 4, H)  # 4 calibration columns so s = 5 => s/H = 2^-10 => scale = 32
KEYS = (0, 42, 0x123456789ABCDEF0, -0x0123456789ABCDEF)
TEMPS = (0.0, 0.7, 1.0)
DEAD_WORD = 128799
INT32_MIN = np.iinfo(np.int32).min

HERE = Path(__file__).resolve().parent
KERNELS = HERE.parents[1]
FAULTS_FILE = HERE / "flash_dice_faults.json"


def f32_to_bf16(x: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even FP32 -> raw BF16 uint16."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    # Preserve NaNs without overflowing mantissa into quiet/sign changes.
    finite = (u & np.uint32(0x7F800000)) != np.uint32(0x7F800000)
    rounded = u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    out = np.where(finite, rounded, u)
    return (out >> np.uint32(16)).astype(np.uint16)


def bf16_to_f32(b: np.ndarray) -> np.ndarray:
    return (np.asarray(b, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)


def pack_dice(key: int, temperature: float, row_cost: float = -1.0) -> np.ndarray:
    u64 = key & 0xFFFFFFFFFFFFFFFF
    lo = np.uint32(u64 & 0xFFFFFFFF).view(np.int32)
    hi = np.uint32(u64 >> 32).view(np.int32)
    t_bits = np.float32(temperature).view(np.int32)
    c_bits = np.float32(row_cost).view(np.int32)
    return np.array([lo, hi, t_bits, c_bits], dtype=np.int32)


def pack_meta(first: int, input_count: int, piece: int = 0x1020304050607, slot: int = 2) -> np.ndarray:
    p_lo = np.uint32(piece & 0xFFFFFFFF).view(np.int32)
    p_hi = np.uint32((piece >> 32) & 0xFFFFFFFF).view(np.int32)
    return np.array([1, first, 7, 0, p_lo, p_hi, slot, input_count], dtype=np.int32)


def keyed_noise_cpu(key: int, pos: int) -> np.ndarray:
    """Independent CPU implementation of spark_pick.cuh's mix32 / row_seed / keyed_noise."""
    def mix(val: np.ndarray | np.uint32) -> np.ndarray:
        x = np.asarray(val, dtype=np.uint32)
        x = (x ^ (x >> np.uint32(16))) * np.uint32(0x7FEB352D)
        x = (x ^ (x >> np.uint32(15))) * np.uint32(0x846CA68B)
        return x ^ (x >> np.uint32(16))

    u64 = key & 0xFFFFFFFFFFFFFFFF
    with np.errstate(over="ignore"):
        hi = mix(np.uint32((u64 >> 32) ^ 0x9E3779B9))
        seed = mix(mix(np.uint32(u64 & 0xFFFFFFFF) ^ hi) ^ np.uint32(pos & 0xFFFFFFFF))
        tokens = np.arange(V, dtype=np.uint32)
        h = mix(mix(seed ^ tokens) ^ (seed + np.uint32(0x6A09E667)))
    u = ((h >> np.uint32(9)).astype(np.float32) + np.float32(0.5)) * np.float32(1.0 / 8388608.0)
    return -np.log(-np.log(u))


def best_cpu(
    logits: np.ndarray,
    key: int,
    temperature: float,
    pos_plus_one: int,
    *,
    pos_offset: int = 0,
    no_noise: bool = False,
) -> tuple[int, float]:
    """Return (winning_id_or_-1, top1_minus_top2_margin). Lowest id wins ties."""
    x = np.asarray(logits, dtype=np.float32)
    if not np.isfinite(x).all():
        return -1, float("inf")
    if temperature > 0.0:
        t = np.float32(temperature)
        scores = x / t
        if not no_noise:
            scores = scores + keyed_noise_cpu(key, pos_plus_one + pos_offset)
    else:
        scores = x
    win = int(np.argmax(scores))
    top = float(scores[win])
    if temperature > 0.0:
        # Any exact tie at T > 0 must be identical (logit, u) so GPU and CPU break it identically.
        tied = np.flatnonzero(scores == np.float32(top))
        if len(tied) > 1:
            assert np.all(x[tied] == x[win]), f"accidental non-identical float tie at {tied}"
    lower = scores[scores < np.float32(top)]
    margin = top - float(lower.max()) if lower.size else float("inf")
    return win, margin


def ref_verify(
    logits: np.ndarray,
    meta: np.ndarray,
    words: np.ndarray,
    key: int,
    temperature: float,
    *,
    pos_offset: int = 0,
    no_noise: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    rows = len(logits)
    report = np.full(14, -1, dtype=np.int32)
    report[0], report[1] = meta[4], meta[5]
    keep, last_id = 0, 0
    min_margin = float("inf")
    for r in range(rows):
        pos1 = int(meta[1]) + int(meta[7]) - rows + r + 1
        wid, margin = best_cpu(logits[r], key, temperature, pos1, pos_offset=pos_offset, no_noise=no_noise)
        if wid < 0:
            keep, last_id = 0, 0
            break
        if temperature > 0.0:
            min_margin = min(min_margin, margin)
        report[3 + r] = wid
        last_id = wid
        keep += 1
        if keep == rows or wid != int(words[keep]):
            break
    report[2] = keep
    nxt = meta.copy()
    nxt[1] = int(meta[1]) + int(meta[7]) - rows + keep
    nxt[7] = 5
    noise = np.array([last_id, DEAD_WORD, DEAD_WORD, DEAD_WORD, DEAD_WORD], dtype=np.int32)
    return report, nxt, noise, min_margin


def ref_markov(
    base_logits: np.ndarray,
    meta: np.ndarray,
    noise: np.ndarray,
    report_in: np.ndarray,
    emb: np.ndarray,
    markov: np.ndarray,
    w_conf: np.ndarray,
    cols: list[int],
    key: int,
    temperature: float,
    *,
    pos_offset: int = 0,
    no_noise: bool = False,
) -> tuple[np.ndarray, np.ndarray, float]:
    report = report_in.copy()
    confidence = np.empty(5, dtype=np.float32)
    min_margin = float("inf")
    calib_sum = float(w_conf[CALIB].sum())
    for row in range(5):
        prev = max(0, int(report[8 + row])) if row else int(noise[0])
        e = emb[prev]
        scores = base_logits[row] + markov @ e
        pos1 = int(meta[1]) + row + 1
        wid, margin = best_cpu(scores, key, temperature, pos1, pos_offset=pos_offset, no_noise=no_noise)
        if wid >= 0 and temperature > 0.0:
            min_margin = min(min_margin, margin)
        conf = np.float32(float(w_conf[cols[row]]) + calib_sum + float(np.dot(e, w_conf[H:])))
        if wid < 0 or not np.isfinite(conf):
            report[2] = 0
        report[9 + row] = wid
        confidence[row] = conf
    return report, confidence, min_margin


@dataclass
class MarkovTables:
    emb_f32: np.ndarray      # [V, 256] exact multiples of 0.125
    markov_f32: np.ndarray   # [V, 256] exact multiples of 0.125
    w_conf_f32: np.ndarray   # [H + 256] exact multiples of 0.125
    matrix_bytes: np.ndarray # [MARKOV_SPAN] uint8 for draft_markov
    code: np.ndarray         # [V, 128] uint8 for spark_chain
    bounds: np.ndarray       # [V, 4] f32 for spark_chain
    markov_bf16: np.ndarray  # [V, 256] uint16 for spark_chain
    embed_f16: np.ndarray    # [V, 256] float16 for spark_chain
    token: np.ndarray        # [V, 4] f32 for spark_chain
    error: np.ndarray        # [V] f32 for spark_chain


def build_markov_tables(norm_bf16: np.ndarray, nonzero: bool, seed: int) -> MarkovTables:
    """Build exact-quantized Markov tables so draft_markov (BF16) and spark_chain (FP16/Q4+BF16)
    compute the exact same dot products with zero rounding or quantization error."""
    up = np.float64(1.0 + 1e-6)
    rng = np.random.default_rng(seed)
    w_conf = np.zeros(H + RANK, dtype=np.float32)
    w_conf[:H] = np.float32(0.125) * ((np.arange(H) % 7) - 3).astype(np.float32)
    w_conf[CALIB] = np.float32(0.25)
    w_conf[H:] = np.float32(0.125) * ((np.arange(RANK) % 5) - 2).astype(np.float32)

    if nonzero:
        q = rng.integers(-2, 3, size=(V, RANK), dtype=np.int8)
        e8 = rng.integers(-4, 5, size=(V, RANK), dtype=np.int8)
        # Ensure every token has a nonzero embedding norm so se > 0.
        e8[:, 0] = np.where(e8[:, 0] == 0, 1, e8[:, 0])
    else:
        q = np.zeros((V, RANK), dtype=np.int8)
        e8 = np.zeros((V, RANK), dtype=np.int8)

    scale = np.float32(0.125)
    markov_f32 = q.astype(np.float32) * scale
    emb_f32 = e8.astype(np.float32) * scale
    markov_bf16 = f32_to_bf16(markov_f32)
    emb_bf16 = f32_to_bf16(emb_f32)
    embed_f16 = emb_f32.astype(np.float16)
    w_conf_bf16 = f32_to_bf16(w_conf)

    # Confirm exact representation in BF16 and FP16.
    assert np.array_equal(bf16_to_f32(markov_bf16), markov_f32)
    assert np.array_equal(bf16_to_f32(emb_bf16), emb_f32)
    assert np.array_equal(embed_f16.astype(np.float32), emb_f32)
    assert np.array_equal(bf16_to_f32(w_conf_bf16), w_conf)

    # Pack Q4 nibbles: for each 8-dim group, byte b (0..3) holds low=q[b]+8, high=q[b+4]+8.
    u = (q.astype(np.int16) + 8).astype(np.uint8).reshape(V, RANK // 8, 2, 4)
    code = np.ascontiguousarray((u[:, :, 0, :] | (u[:, :, 1, :] << np.uint8(4))).reshape(V, RANK // 2))

    w_norm = (np.linalg.norm(markov_f32.astype(np.float64), axis=1) * up).astype(np.float32)
    bounds = np.zeros((V, 4), dtype=np.float32)
    bounds[:, 0] = scale
    bounds[:, 1] = 0.0  # |w - scale * q| == 0
    bounds[:, 2] = w_norm

    e_norm = (np.linalg.norm(emb_f32.astype(np.float64), axis=1) * up).astype(np.float32)
    token = np.zeros((V, 4), dtype=np.float32)
    token[:, 0] = scale
    token[:, 1] = np.float32(8.0)  # 1 / 0.125 exact
    token[:, 2] = e_norm
    token[:, 3] = e8.sum(axis=1, dtype=np.int32).astype(np.float32)
    error = np.zeros(V, dtype=np.float32)

    matrix = np.empty(MARKOV_SPAN, dtype=np.uint8)
    off = 0
    for arr in (norm_bf16, emb_bf16, markov_bf16, w_conf_bf16):
        raw = np.ascontiguousarray(arr).view(np.uint8).ravel()
        matrix[off : off + raw.size] = raw
        off += raw.size
    assert off == MARKOV_SPAN

    return MarkovTables(
        emb_f32=emb_f32,
        markov_f32=markov_f32,
        w_conf_f32=w_conf,
        matrix_bytes=matrix,
        code=code,
        bounds=bounds,
        markov_bf16=markov_bf16,
        embed_f16=embed_f16,
        token=token,
        error=error,
    )


@dataclass
class Suite:
    norm_bf16: np.ndarray      # [H] uint16
    head_bf16: np.ndarray      # [V, H] uint16
    logits_bank: np.ndarray    # [num_cols, V] float32 (exact multiples of 0.125)
    verify_cases: list[dict]
    markov_cases: list[dict]
    markov_zero: MarkovTables
    markov_live: MarkovTables


def build_suite() -> Suite:
    """Construct exact-BF16/FP16 logit columns and comprehensive verify/markov test cases."""
    rng = np.random.default_rng(20261231)
    # 18 logit columns packed into head[:, 0:18]:
    #   0..6  : smooth random logits in [-4, 4] (step 0.125)
    #   6..12 : tight near-tie clusters (16 top candidates near 3.0, rest -4.0)
    #   12..18: explicit greedy tie-breaking & negative-max rows:
    #           12: same-thread tie (17 vs 145) -> 17
    #           13: cross-thread / cross-warp tie (31 vs 32, 127 vs 128) -> 31
    #           14: edge tie (0 vs 129279) -> 0
    #           15: high-end same-thread tie (129151 vs 129279) -> 129151
    #           16: all-negative logits, unique max -2.0 at 129279 -> 129279
    #           17: unique max at 65537 surrounded by close contenders
    num_cols = 18
    bank = np.empty((num_cols, V), dtype=np.float32)

    # 0..6: smooth random logits
    bank[0:6] = rng.integers(-32, 33, size=(6, V), dtype=np.int16).astype(np.float32) * np.float32(0.125)
    # Add small distinct peaks so greedy picks vary across rows.
    for r in range(6):
        peaks = rng.integers(0, V, size=12)
        bank[r, peaks] = np.float32(4.0) + rng.integers(0, 9, size=12).astype(np.float32) * np.float32(0.125)

    # 6..12: realistic peaked clusters sensitive to temperature (0.7 vs 1.0) and key/position
    bank[6:12] = np.float32(-4.0)
    for r in range(6):
        cands = rng.choice(V, size=31, replace=False)
        bank[6 + r, cands[0]] = np.float32(9.5)
        bank[6 + r, cands[1:7]] = np.float32(8.0) + rng.integers(0, 5, size=6).astype(np.float32) * np.float32(0.125)
        bank[6 + r, cands[7:]] = np.float32(6.5) + rng.integers(0, 5, size=24).astype(np.float32) * np.float32(0.125)

    # 12..18: explicit greedy edge/tie rows
    bank[12:18] = np.float32(-8.0)
    bank[12, [17, 145, 273]] = np.float32(3.5)            # same thread (t=17): lowest id 17 wins
    bank[13, [31, 32, 127, 128]] = np.float32(2.25)       # cross-warp & cross-block-half: 31 wins
    bank[14, [0, 129279]] = np.float32(0.0)               # first vs last vocab id, tie at 0.0: 0 wins
    bank[15, [129151, 129279]] = np.float32(1.75)         # high-end same-thread tie: 129151 wins
    bank[16, 129279] = np.float32(-2.0)                   # all negative, max at V-1: 129279 wins
    bank[17, [65536, 65537, 65538]] = np.array([1.875, 2.0, 1.875], dtype=np.float32)

    norm_f32 = np.zeros(H, dtype=np.float32)
    norm_f32[:num_cols] = np.float32(0.03125)  # 1/32 exact
    norm_bf16 = f32_to_bf16(norm_f32)
    assert np.array_equal(bf16_to_f32(norm_bf16), norm_f32)

    head_bf16 = np.zeros((V, H), dtype=np.uint16)
    for c in range(num_cols):
        col_bf = f32_to_bf16(bank[c])
        assert np.array_equal(bf16_to_f32(col_bf), bank[c])
        head_bf16[:, c] = col_bf

    # Verify cases:
    # - All rows 1..=6 across all three temperatures (0.0, 0.7, 1.0), multiple keys & positions,
    #   both partial-refusal and full-match draft prefixes, plus Job::Last-style (input_count > rows)
    #   and multi-stream pre=[0.5, 0.25, 0.25, 0.0].
    verify_cases: list[dict] = []
    positions = ((0, 0), (17, 13), (1048560, 0))  # (first, extra_input_count_above_rows)

    # 1. Greedy tie/edge check across rows 1..=6 with multiple keys (must be independent of key/pos).
    for key in (KEYS[0], KEYS[2], KEYS[3]):
        verify_cases.append(dict(
            name=f"verify_greedy_ties_key{key & 0xffff:x}",
            rows=6, cols=list(range(12, 18)), temp=0.0, key=key,
            first=50, input_count=6, match_mode="all", multi_stream=True,
        ))

    # 2. Every row count 1..=6 x temperatures (0.0, 0.7, 1.0), rotating keys, positions, clusters, match modes.
    idx = 0
    for rows in range(1, 7):
        for temp in TEMPS:
            key = KEYS[idx % len(KEYS)]
            first, extra = positions[idx % len(positions)]
            col_start = 0 if (idx % 2 == 0) else 6
            cols = list(range(col_start, col_start + rows))
            for match_mode in ("all", "mid") if rows > 1 else ("all",):
                verify_cases.append(dict(
                    name=f"verify_r{rows}_T{temp}_k{idx % len(KEYS)}_p{first}_{match_mode}",
                    rows=rows, cols=cols, temp=temp, key=key,
                    first=first, input_count=rows + extra, match_mode=match_mode,
                    multi_stream=(idx % 3 == 0),
                ))
            idx += 1

    # 3. Dedicated key-and-position sweep at rows=6 for T=0.7 and T=1.0 covering every key in KEYS.
    for temp in (0.7, 1.0):
        for k_i, key in enumerate(KEYS):
            for first in (0, 1, 1024, 1048560):
                verify_cases.append(dict(
                    name=f"verify_sweep_T{temp}_k{k_i}_p{first}",
                    rows=6, cols=list(range(6, 12)), temp=temp, key=key,
                    first=first, input_count=6 + (7 if first == 1 else 0),
                    match_mode="mid", multi_stream=False,
                ))

    # Markov cases:
    markov_zero = build_markov_tables(norm_bf16, nonzero=False, seed=101)
    markov_live = build_markov_tables(norm_bf16, nonzero=True, seed=202)
    markov_cases: list[dict] = []
    anchors = (0, 1337, 129279)

    # Zero-Markov greedy ties (independent of key) + sampled.
    for temp in TEMPS:
        for k_i, key in enumerate((KEYS[0], KEYS[2])):
            cols = list(range(12, 17)) if temp == 0.0 else list(range(6, 11))
            markov_cases.append(dict(
                name=f"markov_zero_T{temp}_k{k_i}",
                nonzero=False, cols=cols, temp=temp, key=key,
                first=20 + k_i, anchor=anchors[k_i], multi_stream=(k_i == 1),
            ))

    # Live (non-zero) Markov across all 3 temperatures, all 4 keys, multiple positions & anchors.
    m_idx = 0
    for temp in TEMPS:
        for k_i, key in enumerate(KEYS):
            first = (0, 31, 1048565)[m_idx % 3]
            anchor = anchors[m_idx % len(anchors)]
            cols = list(range(0, 5)) if (m_idx % 2 == 0) else list(range(6, 11))
            markov_cases.append(dict(
                name=f"markov_live_T{temp}_k{k_i}_p{first}_a{anchor}",
                nonzero=True, cols=cols, temp=temp, key=key,
                first=first, anchor=anchor, multi_stream=(m_idx % 2 == 1),
            ))
            m_idx += 1

    return Suite(
        norm_bf16=norm_bf16,
        head_bf16=head_bf16,
        logits_bank=bank,
        verify_cases=verify_cases,
        markov_cases=markov_cases,
        markov_zero=markov_zero,
        markov_live=markov_live,
    )


def make_wide_pre(cols: list[int], multi_stream: bool) -> tuple[np.ndarray, np.ndarray]:
    """Construct wide [6, 4, H] and pre [6, 4] so collapse gives 1.0 at col_r and CALIB."""
    wide = np.zeros((6, 4, H), dtype=np.float32)
    pre = np.zeros((6, 4), dtype=np.float32)
    for r, col in enumerate(cols):
        if multi_stream:
            pre[r] = [0.5, 0.25, 0.25, 0.0]
            wide[r, :3, col] = 1.0
            wide[r, :3, CALIB] = 1.0
        else:
            pre[r, 0] = 1.0
            wide[r, 0, col] = 1.0
            wide[r, 0, CALIB] = 1.0
    return wide, pre


def make_words(logits: np.ndarray, meta: np.ndarray, key: int, temp: float, match_mode: str) -> np.ndarray:
    """Draft word array of length 6 whose prefix matches according to match_mode."""
    rows = len(logits)
    words = np.full(6, 999, dtype=np.int32)
    words[0] = 12345
    targets = [
        best_cpu(logits[r], key, temp, int(meta[1]) + int(meta[7]) - rows + r + 1)[0]
        for r in range(rows)
    ]
    if match_mode == "all":
        for r in range(rows - 1):
            words[r + 1] = targets[r]
    elif match_mode == "mid":
        stop = rows // 2  # keep = stop + 1 < rows for rows >= 2
        for r in range(rows - 1):
            words[r + 1] = targets[r] if r < stop else (targets[r] ^ 1) % V
    else:
        raise ValueError(match_mode)
    return words


def selftest() -> None:
    """CPU-only verification of the reference, Q4 packing, margins, and fault patches."""
    t0 = time.monotonic()
    suite = build_suite()

    # 1. Verify Q4 code round-trip and exact dot4 match against float32 markov @ embed.
    mt = suite.markov_live
    packed = mt.code.reshape(V, RANK // 8, 4)
    lo = (packed & np.uint8(0x0F)).astype(np.int16) - 8
    hi = (packed >> np.uint8(4)).astype(np.int16) - 8
    unpacked = np.concatenate((lo, hi), axis=2).reshape(V, RANK)
    assert np.array_equal(unpacked.astype(np.float32) * mt.bounds[:, :1], mt.markov_f32), "Q4 pack mismatch"
    e8 = np.rint(mt.embed_f16[1337].astype(np.float32) * mt.token[1337, 1]).astype(np.int32)
    sum_u4 = (unpacked.astype(np.int32) + 8) @ e8
    near = mt.bounds[:, 0] * mt.token[1337, 0] * (sum_u4 - 8 * int(np.rint(mt.token[1337, 3]))).astype(np.float32)
    exact = mt.markov_f32 @ mt.emb_f32[1337]
    assert np.array_equal(near, exact), "Q4 dot4 product does not match exact BF16 dot product"

    # 2. Check margins and verify both faults are caught on BOTH verify and markov on CPU.
    min_v_margin = float("inf")
    v_caught_pos, v_caught_noise = 0, 0
    for case in suite.verify_cases:
        logits = suite.logits_bank[case["cols"]]
        meta = pack_meta(case["first"], case["input_count"])
        words = make_words(logits, meta, case["key"], case["temp"], case["match_mode"])
        rep, nxt, noi, margin = ref_verify(logits, meta, words, case["key"], case["temp"])
        if case["temp"] == 0.0 and case["cols"] == list(range(12, 18)):
            assert rep[2] == 6
            assert list(rep[3:9]) == [17, 31, 0, 129151, 129279, 65537], rep[3:9]
        if case["temp"] > 0.0:
            min_v_margin = min(min_v_margin, margin)
            rep_p, _, _, _ = ref_verify(logits, meta, words, case["key"], case["temp"], pos_offset=-1)
            rep_n, _, _, _ = ref_verify(logits, meta, words, case["key"], case["temp"], no_noise=True)
            v_caught_pos += int(not np.array_equal(rep, rep_p))
            v_caught_noise += int(not np.array_equal(rep, rep_n))
    assert min_v_margin > 1e-4, f"verify margin too tight: {min_v_margin}"
    assert v_caught_pos > 0 and v_caught_noise > 0
    # Confirm T=0.0, T=0.7 and T=1.0 all diverge across the verify sweep (proving /T and noise matter).
    t_diffs_07_10, t_diffs_00_07 = 0, 0
    for key in KEYS:
        for r in range(6):
            w00 = best_cpu(suite.logits_bank[6 + r], key, 0.0, r + 1)[0]
            w07 = best_cpu(suite.logits_bank[6 + r], key, 0.7, r + 1)[0]
            w10 = best_cpu(suite.logits_bank[6 + r], key, 1.0, r + 1)[0]
            t_diffs_00_07 += int(w00 != w07)
            t_diffs_07_10 += int(w07 != w10)
    assert t_diffs_00_07 > 0 and t_diffs_07_10 > 0, (t_diffs_00_07, t_diffs_07_10)

    min_m_margin = float("inf")
    m_caught_pos, m_caught_noise, markov_changed = 0, 0, 0
    base_rep = np.array([10, 20, 3, 11, 22, 33, -1, -1, -1, -1, -1, -1, -1, -1], dtype=np.int32)
    for case in suite.markov_cases:
        mt = suite.markov_live if case["nonzero"] else suite.markov_zero
        logits = suite.logits_bank[case["cols"]]
        meta = pack_meta(case["first"], 5)
        noi = np.array([case["anchor"], DEAD_WORD, DEAD_WORD, DEAD_WORD, DEAD_WORD], dtype=np.int32)
        rep, conf, margin = ref_markov(
            logits, meta, noi, base_rep, mt.emb_f32, mt.markov_f32, mt.w_conf_f32,
            case["cols"], case["key"], case["temp"],
        )
        assert np.isfinite(conf).all() and rep[2] == 3
        if case["nonzero"]:
            rep_z, _, _ = ref_markov(
                logits, meta, noi, base_rep, suite.markov_zero.emb_f32, suite.markov_zero.markov_f32,
                suite.markov_zero.w_conf_f32, case["cols"], case["key"], case["temp"],
            )
            markov_changed += int(not np.array_equal(rep[9:14], rep_z[9:14]))
        if case["temp"] > 0.0:
            min_m_margin = min(min_m_margin, margin)
            rep_p, _, _ = ref_markov(
                logits, meta, noi, base_rep, mt.emb_f32, mt.markov_f32, mt.w_conf_f32,
                case["cols"], case["key"], case["temp"], pos_offset=-1,
            )
            rep_n, _, _ = ref_markov(
                logits, meta, noi, base_rep, mt.emb_f32, mt.markov_f32, mt.w_conf_f32,
                case["cols"], case["key"], case["temp"], no_noise=True,
            )
            m_caught_pos += int(not np.array_equal(rep, rep_p))
            m_caught_noise += int(not np.array_equal(rep, rep_n))
    assert min_m_margin > 1e-4, f"markov margin too tight: {min_m_margin}"
    assert markov_changed == sum(1 for c in suite.markov_cases if c["nonzero"]), "Markov did not shift draws"
    assert m_caught_pos > 0 and m_caught_noise > 0

    # 3. Verify every fault patch matches uniquely in flash.cu.
    spec = json.loads(FAULTS_FILE.read_text())
    for fault in spec["faults"]:
        src = (HERE / fault["file"]).resolve().read_text()
        n = src.count(fault["old"])
        assert n == 1, f"{fault['name']}: expected 1 match for {fault['old']!r}, found {n}"
        assert fault["old"] != fault["new"]

    print(
        f"selftest ok ({time.monotonic() - t0:.2f}s): "
        f"{len(suite.verify_cases)} verify cases (min margin {min_v_margin:.4f}, "
        f"pos-fault {v_caught_pos}, noise-fault {v_caught_noise}), "
        f"{len(suite.markov_cases)} markov cases (min margin {min_m_margin:.4f}, "
        f"markov-shifted {markov_changed}, pos-fault {m_caught_pos}, noise-fault {m_caught_noise}), "
        f"{len(spec['faults'])} fault patches verified"
    )


def run_card(libs: Path, card_no: int, only: str | None) -> None:
    sys.path.insert(0, str(KERNELS / "test"))
    from card import Card, Kind, Room  # noqa: E402

    t0 = time.monotonic()
    suite = build_suite()
    card = Card(card_no)
    draft = Kind(card, libs, "draft")

    head_room = Room(card, suite.head_bf16)
    norm_room = Room(card, suite.norm_bf16)
    wide_room = Room(card, np.zeros((6, 4, H), dtype=np.float32))
    pre_room = Room(card, np.zeros((6, 4), dtype=np.float32))
    words_room = Room(card, np.zeros(6, dtype=np.int32))
    meta_room = Room(card, np.zeros(8, dtype=np.int32))
    dice_room = Room(card, np.zeros(4, dtype=np.int32))
    logits_f32 = Room(card, np.zeros((6, V), dtype=np.float32))
    logits_f16 = Room(card, np.zeros((6, V), dtype=np.float16))

    rep_flash = Room(card, np.zeros(14, dtype=np.int32))
    nxt_flash = Room(card, np.zeros(8, dtype=np.int32))
    noi_flash = Room(card, np.zeros(5, dtype=np.int32))

    # Spark buffers (shared across spark_flat / spark_verify / spark_confirm / spark_chain).
    control = Room(card, np.zeros(16, dtype=np.int32))
    positions = Room(card, np.zeros(6, dtype=np.uint64))
    trust = Room(card, np.zeros(10, dtype=np.float32))
    scratch = Room(card, np.zeros((6, 64, 2), dtype=np.int32))
    tokens = Room(card, np.zeros(6, dtype=np.uint64))
    kept = Room(card, np.zeros(1, dtype=np.int32))
    rep_spark = Room(card, np.zeros(14, dtype=np.int32))
    nxt_spark = Room(card, np.zeros(8, dtype=np.int32))
    noi_spark = Room(card, np.zeros(5, dtype=np.int32))

    if only in (None, "verify"):
        for case in suite.verify_cases:
            rows = case["rows"]
            desired = suite.logits_bank[case["cols"]]
            meta = pack_meta(case["first"], case["input_count"])
            dice = pack_dice(case["key"], case["temp"])
            words = make_words(desired, meta, case["key"], case["temp"], case["match_mode"])
            wide, pre = make_wide_pre(case["cols"], case["multi_stream"])

            meta_room.put(meta)
            dice_room.put(dice)
            words_room.put(words)
            wide_room.put(wide)
            pre_room.put(pre)
            rep_flash.put(np.full(14, -77, dtype=np.int32))
            nxt_flash.put(np.full(8, -77, dtype=np.int32))
            noi_flash.put(np.full(5, -77, dtype=np.int32))

            draft.door(
                "verify",
                rows=rows, meta=meta_room, dice=dice_room, wide=wide_room, pre=pre_room,
                words=words_room, norm=norm_room, head=head_room, logits=logits_f32,
                report=rep_flash, next=nxt_flash, noise=noi_flash,
            )()
            card.wait()

            got_logits = logits_f32.get()[:rows]
            assert np.array_equal(got_logits, desired), f"{case['name']}: injected logits did not match bit-for-bit"

            got_rep, got_nxt, got_noi = rep_flash.get(), nxt_flash.get(), noi_flash.get()
            exp_rep, exp_nxt, exp_noi, _ = ref_verify(desired, meta, words, case["key"], case["temp"])
            assert np.array_equal(got_rep, exp_rep), f"{case['name']} vs CPU report: {got_rep} != {exp_rep}"
            assert np.array_equal(got_nxt, exp_nxt), f"{case['name']} vs CPU next: {got_nxt} != {exp_nxt}"
            assert np.array_equal(got_noi, exp_noi), f"{case['name']} vs CPU noise: {got_noi} != {exp_noi}"

            # Compare bit-for-bit against spark_flat + spark_verify + spark_confirm on the same inputs.
            buf_f16 = np.zeros((6, V), dtype=np.float16)
            buf_f16[:rows] = desired.astype(np.float16)
            logits_f16.put(buf_f16)
            rep_spark.put(np.full(14, -77, dtype=np.int32))
            nxt_spark.put(np.full(8, -77, dtype=np.int32))
            noi_spark.put(np.full(5, -77, dtype=np.int32))

            draft.door(
                "spark_flat",
                rows=rows, wide=None, pre=None, meta=meta_room, dice=dice_room,
                anchor=None, hidden=None, positions=positions, trust=trust, control=control,
            )()
            draft.door(
                "spark_verify",
                rows=rows, dead=-1, logits=logits_f16,
                temperature=control.at + 16, key=control.at + 8,
                positions=positions, drafts=words_room, scratch=scratch,
                arrived=control.at + 44, tokens=tokens, kept=kept,
            )()
            draft.door(
                "spark_confirm",
                rows=rows, meta=meta_room, kept=kept, tokens=tokens,
                report=rep_spark, following=nxt_spark, noise=noi_spark,
            )()
            card.wait()

            s_rep, s_nxt, s_noi = rep_spark.get(), nxt_spark.get(), noi_spark.get()
            assert np.array_equal(got_rep, s_rep), f"{case['name']} vs spark report: {got_rep} != {s_rep}"
            assert np.array_equal(got_nxt, s_nxt), f"{case['name']} vs spark next: {got_nxt} != {s_nxt}"
            assert np.array_equal(got_noi, s_noi), f"{case['name']} vs spark noise: {got_noi} != {s_noi}"

    if only in (None, "markov"):
        matrix_room = Room(card, suite.markov_zero.matrix_bytes)
        conf_room = Room(card, np.zeros(5, dtype=np.float32))
        code_room = Room(card, suite.markov_zero.code)
        bounds_room = Room(card, suite.markov_zero.bounds)
        markov_room = Room(card, suite.markov_zero.markov_bf16)
        embed_room = Room(card, suite.markov_zero.embed_f16)
        token_room = Room(card, suite.markov_zero.token)
        error_room = Room(card, suite.markov_zero.error)
        best_work = Room(card, np.zeros((43, 2), dtype=np.int32))
        chain_tokens = Room(card, np.zeros(5, dtype=np.uint64))
        loaded_live: bool | None = False

        base_rep = np.array([10, 20, 3, 11, 22, 33, -1, -1, -1, -1, -1, -1, -1, -1], dtype=np.int32)
        for case in suite.markov_cases:
            mt = suite.markov_live if case["nonzero"] else suite.markov_zero
            if loaded_live != case["nonzero"]:
                matrix_room.put(mt.matrix_bytes)
                code_room.put(mt.code)
                bounds_room.put(mt.bounds)
                markov_room.put(mt.markov_bf16)
                embed_room.put(mt.embed_f16)
                token_room.put(mt.token)
                error_room.put(mt.error)
                loaded_live = case["nonzero"]

            desired = suite.logits_bank[case["cols"]]
            meta = pack_meta(case["first"], 5)
            dice = pack_dice(case["key"], case["temp"])
            noi = np.array([case["anchor"], DEAD_WORD, DEAD_WORD, DEAD_WORD, DEAD_WORD], dtype=np.int32)
            wide, pre = make_wide_pre(case["cols"], case["multi_stream"])

            meta_room.put(meta)
            dice_room.put(dice)
            noi_flash.put(noi)
            wide_room.put(wide)
            pre_room.put(pre)
            rep_flash.put(base_rep)
            conf_room.put(np.full(5, np.nan, dtype=np.float32))

            draft.door(
                "markov",
                meta=meta_room, dice=dice_room, wide=wide_room, pre=pre_room,
                noise=noi_flash, head=head_room, span=MARKOV_SPAN, matrix=matrix_room,
                logits=logits_f32, report=rep_flash, confidence=conf_room,
            )()
            card.wait()

            got_rep, got_conf = rep_flash.get(), conf_room.get()
            exp_rep, exp_conf, _ = ref_markov(
                desired, meta, noi, base_rep, mt.emb_f32, mt.markov_f32, mt.w_conf_f32,
                case["cols"], case["key"], case["temp"],
            )
            assert np.array_equal(got_rep, exp_rep), f"{case['name']} vs CPU report: {got_rep} != {exp_rep}"
            assert np.array_equal(got_conf, exp_conf), f"{case['name']} vs CPU confidence: {got_conf} != {exp_conf}"

            # Compare bit-for-bit against spark_flat(anchor=noise) + spark_chain.
            buf_f16 = np.zeros((6, V), dtype=np.float16)
            buf_f16[:5] = desired.astype(np.float16)
            logits_f16.put(buf_f16)
            chain_tokens.put(np.zeros(5, dtype=np.uint64))

            draft.door(
                "spark_flat",
                rows=5, wide=None, pre=None, meta=meta_room, dice=dice_room,
                anchor=noi_flash, hidden=None, positions=positions, trust=trust, control=control,
            )()
            draft.door(
                "spark_chain",
                dead=-1, logits=logits_f16,
                code=code_room, bounds=bounds_room, markov=markov_room,
                embed=embed_room, token=token_room, error=error_room,
                anchor=control.at + 0, temperature=control.at + 16, key=control.at + 8,
                positions=positions, floor=control.at + 24, best=best_work,
                arrived=control.at + 44, flag=control.at + 48, tokens=chain_tokens,
                trust=None, trust_embed=None, row_cost=None,
            )()
            card.wait()

            ctrl = control.get()
            assert np.all(ctrl[6:11] == INT32_MIN) and ctrl[11] == 0, f"{case['name']}: spark_chain state dirty"
            got_chain = chain_tokens.get().astype(np.int32)
            assert np.array_equal(got_rep[9:14], got_chain), (
                f"{case['name']} vs spark_chain: {got_rep[9:14]} != {got_chain}"
            )

    # Non-finite logit guards (NaN, +inf, -inf) for greedy (T=0) and sampled (T=0.7).
    # Put one non-finite entry in head at a time so 0 * inf in another row cannot contaminate it.
    bad_specs = (
        ("nan", np.uint16(0x7FC0), 0, 77777, np.isnan),
        ("posinf", np.uint16(0x7F80), 1, 0, np.isposinf),
        ("neginf", np.uint16(0xFF80), 0, V - 1, np.isneginf),
    )
    bad_head = suite.head_bf16.copy()
    for label, bits, bad_row, bad_id, pred in bad_specs:
        saved = bad_head[bad_id, bad_row]
        bad_head[bad_id, bad_row] = bits
        head_room.put(bad_head)
        try:
            if only in (None, "verify"):
                cols = list(range(3))
                wide, pre = make_wide_pre(cols, False)
                wide_room.put(wide)
                pre_room.put(pre)
                meta = pack_meta(100, 3)
                meta_room.put(meta)
                for temp in (0.0, 0.7):
                    dice_room.put(pack_dice(KEYS[1], temp))
                    # Make row 0 match words[1] so bad_row=1 is always reached!
                    w0 = best_cpu(suite.logits_bank[0], KEYS[1], temp, 101)[0]
                    words = np.array([1, w0, 2, 3, 4, 5], dtype=np.int32)
                    words_room.put(words)
                    draft.door(
                        "verify",
                        rows=3, meta=meta_room, dice=dice_room, wide=wide_room, pre=pre_room,
                        words=words_room, norm=norm_room, head=head_room, logits=logits_f32,
                        report=rep_flash, next=nxt_flash, noise=noi_flash,
                    )()
                    card.wait()
                    lg = logits_f32.get()[:3]
                    assert pred(lg[bad_row, bad_id]), f"verify {label} logit not injected"
                    rep, nxt, noi = rep_flash.get(), nxt_flash.get(), noi_flash.get()
                    assert rep[2] == 0 and noi[0] == 0 and nxt[1] == 100, (
                        f"verify {label} T={temp} missed non-finite: rep={rep} nxt={nxt} noi={noi}"
                    )
            if only in (None, "markov") and label == "nan":
                cols = [2, 3, 0, 4, 5]  # bad_row=0 sits at markov row 2
                wide, pre = make_wide_pre(cols, False)
                wide_room.put(wide)
                pre_room.put(pre)
                meta = pack_meta(200, 5)
                meta_room.put(meta)
                noi_flash.put(np.array([42, DEAD_WORD, DEAD_WORD, DEAD_WORD, DEAD_WORD], dtype=np.int32))
                matrix_room.put(suite.markov_zero.matrix_bytes)
                for temp in (0.0, 0.7):
                    dice_room.put(pack_dice(KEYS[2], temp))
                    rep_flash.put(np.array([10, 20, 3, 1, 2, 3, -1, -1, -1, -1, -1, -1, -1, -1], dtype=np.int32))
                    draft.door(
                        "markov",
                        meta=meta_room, dice=dice_room, wide=wide_room, pre=pre_room,
                        noise=noi_flash, head=head_room, span=MARKOV_SPAN, matrix=matrix_room,
                        logits=logits_f32, report=rep_flash, confidence=conf_room,
                    )()
                    card.wait()
                    rep = rep_flash.get()
                    assert rep[2] == 0 and rep[9 + 2] == -1, f"markov {label} T={temp}: {rep}"
        finally:
            bad_head[bad_id, bad_row] = saved

    v_n = len(suite.verify_cases) if only in (None, "verify") else 0
    m_n = len(suite.markov_cases) if only in (None, "markov") else 0
    print(f"ok on {card.name} ({time.monotonic() - t0:.2f}s): {v_n} verify + {m_n} markov cases + non-finite guards")


def run_faults(work: Path, card_no: int) -> None:
    """Build each fault in flash_dice_faults.json with one_kind.sh and prove both verify and markov catch it."""
    t0 = time.monotonic()
    spec = json.loads(FAULTS_FILE.read_text())
    work = work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    one_kind = KERNELS / "test" / "one_kind.sh"
    draft_dir = KERNELS / "draft"

    # Build clean subset and both broken libraries in parallel so fault checks finish quickly.
    clean_so = work / "clean_subset.so"
    builds: list[tuple[str, Path, subprocess.Popen[str]]] = []
    builds.append((
        "clean",
        clean_so,
        subprocess.Popen([
            "bash", str(one_kind), "build", str(draft_dir), str(draft_dir / "flash.cu"), str(clean_so),
            "draft", "flash.cu", "spark_verify.cu", "spark_chain.cu",
        ]),
    ))
    fault_dirs: list[tuple[dict, Path, Path]] = []
    for fault in spec["faults"]:
        name = fault["name"]
        src_path = (HERE / fault["file"]).resolve()
        text = src_path.read_text()
        assert text.count(fault["old"]) == 1, f"{name}: bad patch target"
        patched_dir = work / name
        patched_dir.mkdir(parents=True, exist_ok=True)
        patched_src = patched_dir / src_path.name
        patched_src.write_text(text.replace(fault["old"], fault["new"], 1))
        broken_so = patched_dir / "libhoneypot_draft.so"
        builds.append((
            name,
            broken_so,
            subprocess.Popen([
                "bash", str(one_kind), "build", str(draft_dir), str(patched_src), str(broken_so),
                "draft", "flash.cu", "spark_verify.cu", "spark_chain.cu",
            ]),
        ))
        fault_dirs.append((fault, patched_dir, broken_so))
    for label, _, proc in builds:
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"one_kind.sh failed for {label} (rc={rc})")

    clean_ptx = subprocess.run(
        ["bash", str(one_kind), "code", str(clean_so)], check=True, capture_output=True, text=True
    ).stdout

    for fault, patched_dir, broken_so in fault_dirs:
        name = fault["name"]
        broken_ptx = subprocess.run(
            ["bash", str(one_kind), "code", str(broken_so)], check=True, capture_output=True, text=True
        ).stdout
        assert broken_ptx != clean_ptx, f"{name}: broken PTX is identical to clean PTX"

        for only in ("verify", "markov"):
            res = subprocess.run(
                [sys.executable, "-B", str(Path(__file__).resolve()), str(patched_dir),
                 "--card", str(card_no), "--only", only],
                capture_output=True, text=True,
            )
            caught = res.returncode != 0 and "\nAssertionError:" in res.stderr and "other doors" not in res.stderr
            if not caught:
                raise AssertionError(
                    f"MISSED fault {name} on {only} (rc={res.returncode}):\n"
                    f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
                )
            reason = res.stderr.split("\nAssertionError:", 1)[1].strip().splitlines()[0]
            print(f"caught {name} [{only}] ({fault['what']}): {reason[:120]}")

    print(f"all {len(spec['faults'])} faults caught by both verify and markov ({time.monotonic() - t0:.1f}s)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("libs", nargs="?", type=Path, help="folder with libhoneypot_draft.so")
    parser.add_argument("--card", type=int, default=0, help="GPU index (default 0)")
    parser.add_argument("--only", choices=("verify", "markov"), help="check only one door")
    parser.add_argument("--faults", type=Path, help="work folder for building and checking the intentional faults")
    parser.add_argument("--selftest", action="store_true", help="CPU-only self-check (no GPU)")
    args = parser.parse_args()

    if args.selftest:
        selftest()
        return
    if args.libs is None:
        parser.error("supply LIBS (or --selftest)")
    run_card(args.libs, args.card, args.only)
    if args.faults is not None:
        run_faults(args.faults, args.card)


if __name__ == "__main__":
    main()
