# SPDX-License-Identifier: Apache-2.0
"""Check and time draft_spark_chain and draft_spark_chain_four against exact NumPy BF16 reference.

Usage: python3 kernels/test/spark_chain_test.py LIBDIR [--times]
"""
from __future__ import annotations

import ctypes as C
from pathlib import Path
from statistics import median
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from card import Card, Kind, Room  # noqa: E402

VOCAB = 129280
QUARTER = VOCAB // 4
RANK = 256
STEPS = 5
UP = 1.0 + 1e-6


def keyed_noise(seed: int, place: int, ids: np.ndarray) -> np.ndarray:
    """Exact replica of spark_pick.cuh row_seed + keyed_noise."""
    def mix(v: np.ndarray) -> np.ndarray:
        x = np.asarray(v, np.uint32)
        x = np.uint32(x ^ (x >> np.uint32(16))) * np.uint32(0x7FEB352D)
        x = np.uint32(x ^ (x >> np.uint32(15))) * np.uint32(0x846CA68B)
        return np.uint32(x ^ (x >> np.uint32(16)))

    with np.errstate(over="ignore"):
        hi = mix(np.uint32((seed >> 32) ^ 0x9E3779B9))
        row = mix(mix(np.uint32(seed & 0xFFFFFFFF) ^ hi) ^ np.uint32(place))
        h = mix(mix(row ^ ids.astype(np.uint32)) ^ np.uint32(row + np.uint32(0x6A09E667)))
    u = ((h >> np.uint32(9)).astype(np.float32) + np.float32(0.5)) * np.float32(1.0 / 8388608.0)
    return (-np.log(-np.log(u))).astype(np.float32)


def pack_markov(w_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack [N, 256] float32 into BF16 weights, Q4 codes [N, 128], and bounds [N, 4]."""
    bf16_u16 = (w_f32.view(np.uint32) >> 16).astype(np.uint16)
    w = (bf16_u16.astype(np.uint32) << 16).view(np.float32)
    top = np.maximum(np.abs(w).max(axis=1, keepdims=True), 1e-30)
    scale = (top / 7.0).astype(np.float32)
    q = np.clip(np.rint(w / scale), -8.0, 7.0).astype(np.float32)
    near = q * scale
    err = np.sqrt(np.sum((w - near) ** 2, axis=1, dtype=np.float32)) * np.float32(UP)
    norm = np.maximum(
        np.sqrt(np.sum(w * w, axis=1, dtype=np.float32)),
        np.sqrt(np.sum(near * near, axis=1, dtype=np.float32)),
    ) * np.float32(UP)
    bounds = np.zeros((len(w), 4), np.float32)
    bounds[:, 0] = scale[:, 0]
    bounds[:, 1] = err
    bounds[:, 2] = norm
    qu = (q + 8.0).astype(np.uint8).reshape(len(w), 32, 8)
    codes = (qu[:, :, :4] | (qu[:, :, 4:] << 4)).reshape(len(w), 128)
    return bf16_u16, codes, bounds


def pack_embed(e_f16: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pack [VOCAB, 256] float16 into token [VOCAB, 4] and error [VOCAB]."""
    e = e_f16.astype(np.float32)
    se = np.maximum(np.abs(e).max(axis=1, keepdims=True), 1e-20) / np.float32(127.0)
    inv = np.float32(1.0) / se
    e8 = np.rint(e * inv).astype(np.float32)
    norm = np.sqrt(np.sum(e * e, axis=1, dtype=np.float32)) * np.float32(UP)
    err = np.sqrt(np.sum((e - e8 * se) ** 2, axis=1, dtype=np.float32)) * np.float32(UP)
    token = np.zeros((len(e), 4), np.float32)
    token[:, 0] = se[:, 0]
    token[:, 1] = inv[:, 0]
    token[:, 2] = norm
    token[:, 3] = e8.sum(axis=1)
    return token, err


def exact_reference(
    w_f32: np.ndarray,
    e_f32: np.ndarray,
    base_f16: np.ndarray,
    anchor: int,
    temp: float,
    key: int,
    positions: np.ndarray,
    start_id: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact sequential argmax (lowest id on tie) and picked token sequence."""
    ids = np.arange(start_id, start_id + len(w_f32), dtype=np.int64)
    prev = anchor
    out = np.empty(STEPS, np.int64)
    prevs = np.empty(STEPS, np.int64)
    for s in range(STEPS):
        prevs[s] = prev
        # Match warp 32-lane reduction of BF16 * FP16 in FP32 closely; scores are well-separated except explicit ties.
        logits = base_f16[s].astype(np.float32) + w_f32 @ e_f32[prev]
        if temp > 0.0:
            scores = logits / np.float32(temp) + keyed_noise(key, int(positions[s]), ids)
        else:
            scores = logits
        best_local = int(np.argmax(scores))
        prev = int(ids[best_local])
        out[s] = prev
    return out, prevs


def worth_count(trust: np.ndarray, cost: float) -> int:
    if cost < 0.0:
        return STEPS
    chain = np.float32(1.0)
    tokens = np.float32(1.0)
    best = np.float32(1.0) / np.float32(1.0 - STEPS * cost)
    n = 0
    for i in range(STEPS):
        chain = np.float32(chain / (np.float32(1.0) + np.exp(np.float32(-trust[i]))))
        tokens = np.float32(tokens + chain)
        rate = np.float32(tokens / np.float32(1.0 - (STEPS - 1 - i) * cost))
        if rate > best:
            best = rate
            n = i + 1
    return n


def build_fixtures() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(20261231)
    w_raw = rng.standard_normal((VOCAB, RANK), dtype=np.float32) * np.float32(0.06)
    e_f16 = (rng.standard_normal((VOCAB, RANK), dtype=np.float32) * np.float32(0.15)).astype(np.float16)
    # Force explicit exact tie in quarter 0 (rows 25 and 403) and quarters 1..3.
    w_raw[403] = w_raw[25]
    for q in (1, 2, 3):
        off = q * QUARTER
        w_raw[off + 403] = w_raw[off + 25]
    markov, code, bounds = pack_markov(w_raw)
    w_f32 = (markov.astype(np.uint32) << 16).view(np.float32)
    token, error = pack_embed(e_f16)
    base = (rng.standard_normal((STEPS, VOCAB), dtype=np.float32) * np.float32(1.5)).astype(np.float16)
    # Plant clear winners including exact tie at step 0 (rows 25 vs 403 -> row 25 must win!) and boundary row 32319 at step 4.
    base[0, 25] = np.float16(14.0)
    base[0, 403] = np.float16(14.0)
    base[1, 0] = np.float16(15.0)
    base[2, 26] = np.float16(15.0)
    base[3, 404] = np.float16(15.0)
    base[4, 32319] = np.float16(15.0)
    # Also plant winners in quarters 1, 2, 3 so full-vocab and every rank quarter are exercised.
    for q in (1, 2, 3):
        off = q * QUARTER
        base[0, off + 25] = np.float16(13.5)
        base[0, off + 403] = np.float16(13.5)
        base[1, off + 0] = np.float16(13.5)
        base[2, off + 26] = np.float16(13.5)
        base[3, off + 404] = np.float16(13.5)
        base[4, off + 32319] = np.float16(13.5)
    trust_in = np.array([2.2, 1.1, 0.2, -0.8, -1.9], np.float32)
    trust_embed = rng.standard_normal(RANK, dtype=np.float32) * np.float32(0.25)
    return dict(
        w_f32=w_f32, markov=markov, code=code, bounds=bounds,
        e_f16=e_f16, e_f32=e_f16.astype(np.float32), token=token, error=error,
        base=base, trust_in=trust_in, trust_embed=trust_embed,
    )


def loopback_boxes(card: Card, rank: int) -> tuple[Room, dict[str, int]]:
    """Single-card loopback PickBox layout for rank in 0..3: box[k] = base + (k - rank) * 128."""
    raw = np.full(2048, 0x7F, np.uint8)
    base_off = 512
    raw[base_off : base_off + 16] = 0
    buf = Room(card, raw)
    base = buf.at + base_off
    return buf, {f"box{k}": base + (k - rank) * 128 for k in range(4)}


def main() -> None:
    libdir = Path(sys.argv[1])
    do_times = "--times" in sys.argv[2:]
    card = Card(0)
    draft = Kind(card, libdir, "draft")
    f = build_fixtures()

    key_val = 0x123456789ABCDEF0
    positions = np.array([1024, 1025, 1026, 1027, 1028], np.uint64)
    anchor_val = 777

    embed_r = Room(card, f["e_f16"])
    token_r = Room(card, f["token"])
    error_r = Room(card, f["error"])
    trust_embed_r = Room(card, f["trust_embed"])
    key_r = Room(card, np.array([key_val], np.uint64))
    pos_r = Room(card, positions)
    anchor_r = Room(card, np.array([anchor_val], np.uint64))

    # 1. Test spark_chain (full 129,280 vocab): greedy, sampled, confidence pruning, and 3 repeated launches.
    logits_full = Room(card, f["base"])
    code_full = Room(card, f["code"])
    bounds_full = Room(card, f["bounds"])
    markov_full = Room(card, f["markov"])
    floor_r = Room(card, np.full(STEPS, np.iinfo(np.int32).min, np.int32))
    best_r = Room(card, np.full((43, 2), -77, np.int32))
    arrived_r = Room(card, np.zeros(1, np.int32))
    flag_r = Room(card, np.zeros(2, np.int32))
    tokens_r = Room(card, np.zeros(STEPS, np.uint64))
    trust_r = Room(card, np.zeros(10, np.float32))
    temp_r = Room(card, np.zeros(1, np.float32))
    cost_r = Room(card, np.array([-1.0], np.float32))

    for temp in (0.0, 0.75):
        exp_tokens, exp_prevs = exact_reference(f["w_f32"], f["e_f32"], f["base"], anchor_val, temp, key_val, positions, 0)
        exp_trust = f["trust_in"] + (f["e_f32"][exp_prevs] @ f["trust_embed"]).astype(np.float32)
        if temp == 0.0:
            assert exp_tokens[0] == 25, f"expected tie-break winner 25, got {exp_tokens[0]}"
            assert exp_tokens[4] == 32319, f"expected boundary winner 32319, got {exp_tokens[4]}"
        temp_r.put(np.array([temp], np.float32))
        for cost in (-1.0, 0.05, 0.12, 0.18):
            trust_init = np.concatenate((f["trust_in"], np.zeros(STEPS, np.float32)))
            trust_r.put(trust_init)
            cost_r.put(np.array([cost], np.float32))
            draft.door(
                "spark_chain",
                dead=-1, logits=logits_full, code=code_full, bounds=bounds_full, markov=markov_full,
                embed=embed_r, token=token_r, error=error_r, anchor=anchor_r, temperature=temp_r,
                key=key_r, positions=pos_r, floor=floor_r, best=best_r, arrived=arrived_r, flag=flag_r,
                tokens=tokens_r, trust=trust_r, trust_embed=trust_embed_r, row_cost=cost_r,
            )()
            card.wait()
            assert np.all(floor_r.get() == np.iinfo(np.int32).min), "floor not reset"
            assert arrived_r.get()[0] == 0, "arrived not reset"
            keep = worth_count(exp_trust, cost)
            want = exp_tokens.copy()
            want[keep:] |= (1 << 32)
            got = tokens_r.get().view(np.int64)
            np.testing.assert_array_equal(got, want, err_msg=f"spark_chain T={temp} cost={cost}")
            np.testing.assert_allclose(trust_r.get()[5:], exp_trust, rtol=1e-5, atol=1e-5)

    # 2. Test spark_chain_four across all 4 ranks (0..3) in loopback mode: greedy, sampled, confidence & replay.
    q_rooms = []
    for rank in range(4):
        lo, hi = rank * QUARTER, (rank + 1) * QUARTER
        logits_q = Room(card, np.ascontiguousarray(f["base"][:, lo:hi]))
        code_q = Room(card, np.ascontiguousarray(f["code"][lo:hi]))
        bounds_q = Room(card, np.ascontiguousarray(f["bounds"][lo:hi]))
        markov_q = Room(card, np.ascontiguousarray(f["markov"][lo:hi]))
        box_buf, box_ptrs = loopback_boxes(card, rank)
        q_rooms.append((rank, logits_q, code_q, bounds_q, markov_q, box_buf, box_ptrs))
        for temp in (0.0, 0.75):
            exp_tokens, exp_prevs = exact_reference(
                f["w_f32"][lo:hi], f["e_f32"], f["base"][:, lo:hi], anchor_val, temp, key_val, positions, lo
            )
            exp_trust = f["trust_in"] + (f["e_f32"][exp_prevs] @ f["trust_embed"]).astype(np.float32)
            temp_r.put(np.array([temp], np.float32))
            for cost in (-1.0, 0.05, 0.12):
                trust_r.put(np.concatenate((f["trust_in"], np.zeros(STEPS, np.float32))))
                cost_r.put(np.array([cost], np.float32))
                draft.door(
                    "spark_chain_four",
                    rank=rank, **box_ptrs, dead=-1,
                    logits=logits_q, code=code_q, bounds=bounds_q, markov=markov_q,
                    embed=embed_r, token=token_r, error=error_r, anchor=anchor_r, temperature=temp_r,
                    key=key_r, positions=pos_r, floor=floor_r, best=best_r, arrived=arrived_r, flag=flag_r,
                    tokens=tokens_r, trust=trust_r, trust_embed=trust_embed_r, row_cost=cost_r,
                )()
                card.wait()
                assert np.all(floor_r.get() == np.iinfo(np.int32).min), f"rank {rank} floor not reset"
                assert arrived_r.get()[0] == 0, f"rank {rank} arrived not reset"
                keep = worth_count(exp_trust, cost)
                want = exp_tokens.copy()
                want[keep:] |= (1 << 32)
                got = tokens_r.get().view(np.int64)
                np.testing.assert_array_equal(got, want, err_msg=f"spark_chain_four rank={rank} T={temp} cost={cost}")
                np.testing.assert_allclose(trust_r.get()[5:], exp_trust, rtol=1e-5, atol=1e-5)

    print("PASS spark_chain and spark_chain_four (ranks 0..3, greedy & sampled, ties, boundaries, confidence)")

    if do_times:
        # Build realistic drafter-like logits where a few hundred rows per quarter stay within the Q4 bound at each step
        # (no artificial +14 outlier), so exact BF16 candidate products are timed just as in a real round.
        rng_t = np.random.default_rng(7777)
        real_base = (rng_t.standard_normal((STEPS, VOCAB), dtype=np.float32) * np.float32(2.2)).astype(np.float16)
        # Cluster ~300 plausible top candidates near the peak in every quarter and step.
        for s in range(STEPS):
            for q in range(4):
                top_idx = q * QUARTER + rng_t.choice(QUARTER, size=320, replace=False)
                real_base[s, top_idx] = (np.float32(9.2) + rng_t.standard_normal(320, dtype=np.float32) * np.float32(0.35)).astype(np.float16)
        # Count how many rows fall within the Q4 bound in quarter 0 step 0 (greedy) to prove the test exercises exact products.
        lo, hi = 0, QUARTER
        e0 = f["e_f32"][anchor_val]
        exact0 = real_base[0, lo:hi].astype(np.float32) + f["w_f32"][lo:hi] @ e0
        bnd0 = np.float32(0.4) * (f["bounds"][lo:hi, 1] * f["token"][anchor_val, 2] + f["bounds"][lo:hi, 2] * f["error"][anchor_val])
        cand_count = int(np.sum(exact0 + bnd0 >= exact0.max() - bnd0[int(np.argmax(exact0))]))
        print(f"TIMING fixture: quarter-0 step-0 candidates within Q4 bound = {cand_count}")
        # Verify correctness on this realistic tight-cluster distribution too!
        real_full_r = Room(card, real_base)
        real_q0_r = Room(card, np.ascontiguousarray(real_base[:, lo:hi]))
        _, _, code_q, bounds_q, markov_q, _, box_ptrs = q_rooms[0]
        for temp in (0.0, 0.75):
            exp_t, _ = exact_reference(f["w_f32"][lo:hi], f["e_f32"], real_base[:, lo:hi], anchor_val, temp, key_val, positions, lo)
            temp_r.put(np.array([temp], np.float32))
            cost_r.put(np.array([-1.0], np.float32))
            trust_r.put(np.concatenate((f["trust_in"], np.zeros(STEPS, np.float32))))
            draft.door(
                "spark_chain_four",
                rank=0, **box_ptrs, dead=-1,
                logits=real_q0_r, code=code_q, bounds=bounds_q, markov=markov_q,
                embed=embed_r, token=token_r, error=error_r, anchor=anchor_r, temperature=temp_r,
                key=key_r, positions=pos_r, floor=floor_r, best=best_r, arrived=arrived_r, flag=flag_r,
                tokens=tokens_r, trust=trust_r, trust_embed=trust_embed_r, row_cost=cost_r,
            )()
            card.wait()
            np.testing.assert_array_equal(tokens_r.get().view(np.int64), exp_t, err_msg=f"realistic spark_chain_four T={temp}")
        cost_r.put(np.array([0.05], np.float32))
        trust_r.put(np.concatenate((f["trust_in"], np.zeros(STEPS, np.float32))))
        for label, temp in (("greedy", 0.0), ("sampled", 0.75)):
            temp_r.put(np.array([temp], np.float32))
            call_four = draft.door(
                "spark_chain_four",
                rank=0, **box_ptrs, dead=-1,
                logits=real_q0_r, code=code_q, bounds=bounds_q, markov=markov_q,
                embed=embed_r, token=token_r, error=error_r, anchor=anchor_r, temperature=temp_r,
                key=key_r, positions=pos_r, floor=floor_r, best=best_r, arrived=arrived_r, flag=flag_r,
                tokens=tokens_r, trust=trust_r, trust_embed=trust_embed_r, row_cost=cost_r,
            )
            call_full = draft.door(
                "spark_chain",
                dead=-1, logits=real_full_r, code=code_full, bounds=bounds_full, markov=markov_full,
                embed=embed_r, token=token_r, error=error_r, anchor=anchor_r, temperature=temp_r,
                key=key_r, positions=pos_r, floor=floor_r, best=best_r, arrived=arrived_r, flag=flag_r,
                tokens=tokens_r, trust=trust_r, trust_embed=trust_embed_r, row_cost=cost_r,
            )
            for _ in range(10):
                call_four()
            card.wait()
            laps_four = [card.microseconds(call_four, 200) for _ in range(7)]
            for _ in range(5):
                call_full()
            card.wait()
            laps_full = [card.microseconds(call_full, 50) for _ in range(7)]
            print(f"TIME spark_chain_four ({label}, realistic): median={median(laps_four):.2f} us laps={[round(x, 2) for x in laps_four]}")
            print(f"TIME spark_chain      ({label}, realistic): median={median(laps_full):.2f} us laps={[round(x, 2) for x in laps_full]}")


if __name__ == "__main__":
    main()
