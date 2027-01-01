# SPDX-License-Identifier: Apache-2.0
"""qwen_moe_twelve.py LIBS DATA [--times]: check and time twelve-bit shared expert + mixer in Qwen4 MoE on one card.

Unit test (no card):
  python3 kernels/test/qwen_moe_twelve.py --unit
Check mode (3090):
  python3 kernels/test/qwen_moe_twelve.py build/NAME/ptx data
Time mode (V100):
  python3 kernels/test/qwen_moe_twelve.py build/NAME/sm --times data

Verifies:
1. Bit-for-bit equality between experts_qwen_moe_one (FP16) and experts_qwen_moe_twelve_one (12-bit)
   for 1..16 rows, both with and without a mixer, when shared expert and mixer weights are exact in 12b.
2. Accuracy on raw tp1 layer 1 weights against FP16 and FP64.
3. Spoiled weight detection (1-bit flip in gate, up, down, mix_down, mix_up) and invalid scale refusal.
4. --times: alternating FP16 vs 12-bit laps across 8 distinct MoE layers at 1x1, 1x4, 1x8, 2x8,
   both with mixer (shared + mixer = 14.68 -> 11.01 MB dense, -3.67 MB/L) and without mixer (shared only = -1.57 MB/L).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

KERNELS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(KERNELS / p) for p in ("test", "links/tests", "experts/test", "round/test")]
import qwen_delta_twelve as d12  # noqa: E402
import qwen_layers_one as l1  # noqa: E402
import qwen_moe as moe4  # noqa: E402
from card import Card, Kind, Room  # noqa: E402
from qwen_letters import FLOAT, HALF, HIDDEN, MOST, ROWS, STREAMS, errors, mixed, rounded, same  # noqa: E402

TIME_LAYERS = (1, 2, 4, 5, 6, 8, 9, 10)
SEAT_LINE = np.array([(l & 3) + (l >> 4) * 4 for l in range(32)], dtype=np.int64)
SEAT_GROUP = np.array([(l >> 2) & 3 for l in range(32)], dtype=np.int64)


def pack_eights(pat: np.ndarray) -> np.ndarray:
    """Pack [..., 8] uint16 single-rounded 12-bit patterns into [..., 3] uint32."""
    p = pat.astype(np.uint32).reshape(*pat.shape[:-1], 4, 2)
    pairs = p[..., 0] | (p[..., 1] << np.uint32(16))
    turn = lambda v, up: ((v << np.uint32(up)) | (v >> np.uint32(32 - up))) & np.uint32(0xFFFFFFFF)  # noqa: E731
    a, b, c, d = (pairs[..., k] for k in range(4))
    w0 = (a & np.uint32(d12.FRONT_MOST)) | turn(b & np.uint32(d12.BACK_MOST), 8)
    w1 = (c & np.uint32(d12.FRONT_MOST)) | turn(d & np.uint32(d12.BACK_MOST), 8)
    w2 = (a & np.uint32(d12.FRONT_REST)) | (b & np.uint32(d12.BACK_REST)) | turn(c & np.uint32(d12.FRONT_REST), 30) | turn(d & np.uint32(d12.BACK_REST), 1)
    return np.stack([w0, w1, w2], axis=-1)


def unpack_eights(words: np.ndarray, by: int) -> np.ndarray:
    """Unpack [..., 3] uint32 back into [..., 8] FP16 scaled by 2^(by-3)."""
    turn = lambda v, up: ((v << np.uint32(up)) | (v >> np.uint32(32 - up))) & np.uint32(0xFFFFFFFF)  # noqa: E731
    first, second, both = words[..., 0], words[..., 1], words[..., 2]
    r0 = (first & np.uint32(d12.FRONT_MOST)) | (both & np.uint32(d12.FRONT_REST))
    r1 = (turn(first, 24) & np.uint32(d12.BACK_MOST)) | (both & np.uint32(d12.BACK_REST))
    r2 = (second & np.uint32(d12.FRONT_MOST)) | (turn(both, 2) & np.uint32(d12.FRONT_REST))
    r3 = (turn(second, 24) & np.uint32(d12.BACK_MOST)) | (turn(both, 31) & np.uint32(d12.BACK_REST))
    pairs = np.stack([r0, r1, r2, r3], axis=-1)
    halves = np.empty((*pairs.shape, 2), dtype=np.uint16)
    halves[..., 0] = (pairs & np.uint32(0xFFFF)).astype(np.uint16)
    halves[..., 1] = (pairs >> np.uint32(16)).astype(np.uint16)
    pat = halves.reshape(*words.shape[:-1], 8)
    return (pat.view(np.float16).astype(np.float32) * np.float32(2.0 ** (by - 3))).astype(np.float16)


def encode_shared_up(mat: np.ndarray) -> tuple[np.ndarray, int]:
    """Encode shared expert gate/up [512, 2048] into [64, 4, 4, 3, 32, 4] uint32 (1,572,864 B)."""
    assert mat.shape == (512, HIDDEN) and mat.dtype == HALF
    by = d12.exponent(mat)
    pat = d12.patterns_single(mat, by)
    # [column(64), line(8), warp4(4), group(4), u(4), j(4), k8(8)]
    a = pat.reshape(64, 8, 4, 4, 4, 4, 8).transpose(0, 2, 4, 1, 3, 5, 6)
    per_lane = a[:, :, :, SEAT_LINE, SEAT_GROUP, :, :]  # [64, 4, 4, 32, 4, 8]
    words = pack_eights(per_lane).reshape(64, 4, 4, 32, 12)
    packed = np.ascontiguousarray(words.reshape(64, 4, 4, 32, 3, 4).transpose(0, 1, 2, 4, 3, 5))
    assert packed.nbytes == 64 * 4 * 4 * 1536
    return packed, by


def encode_shared_down(mat: np.ndarray) -> tuple[np.ndarray, int]:
    """Encode shared expert down [2048, 512] into [64, 16, 3, 32, 4] uint32 (1,572,864 B)."""
    assert mat.shape == (HIDDEN, 512) and mat.dtype == HALF
    by = d12.exponent(mat)
    pat = d12.patterns_single(mat, by)
    # Row: [panel(64), group(4), line(8)]; Col: [s(4), warp(16), k8(8)]
    a = pat.reshape(64, 4, 8, 4, 16, 8).transpose(0, 4, 2, 1, 3, 5)  # [panel, warp, line, group, s, k8]
    per_lane = a[:, :, SEAT_LINE, SEAT_GROUP, :, :]  # [64, 16, 32, 4, 8]
    words = pack_eights(per_lane).reshape(64, 16, 32, 12)
    packed = np.ascontiguousarray(words.reshape(64, 16, 32, 3, 4).transpose(0, 1, 3, 2, 4))
    assert packed.nbytes == 64 * 16 * 1536
    return packed, by


def decode_shared_up(packed: np.ndarray, by: int) -> np.ndarray:
    words = packed.transpose(0, 1, 2, 4, 3, 5).reshape(64, 4, 4, 32, 4, 3)
    vals = unpack_eights(words, by)
    out = np.empty((64, 8, 4, 4, 4, 4, 8), dtype=HALF)
    for l in range(32):
        out[:, SEAT_LINE[l], :, SEAT_GROUP[l], :, :, :] = vals[:, :, :, l, :, :]
    return out.reshape(512, HIDDEN)


def decode_shared_down(packed: np.ndarray, by: int) -> np.ndarray:
    words = packed.transpose(0, 1, 3, 2, 4).reshape(64, 16, 32, 4, 3)
    vals = unpack_eights(words, by)
    out = np.empty((64, 4, 8, 4, 16, 8), dtype=HALF)
    for l in range(32):
        out[:, SEAT_GROUP[l], SEAT_LINE[l], :, :, :] = vals[:, :, l, :, :].transpose(0, 2, 1, 3)
    return out.reshape(HIDDEN, 512)


def unit_test() -> None:
    rng = np.random.default_rng(123)
    for name, shape, enc, dec in (
        ("shared_up", (512, HIDDEN), encode_shared_up, decode_shared_up),
        ("shared_down", (HIDDEN, 512), encode_shared_down, decode_shared_down),
    ):
        raw = (rng.standard_normal(shape).astype(np.float32) * 0.2).astype(HALF)
        want, by0 = d12.settled_single(raw)
        packed, by1 = enc(raw)
        got = dec(packed, by1)
        assert by0 == by1, (name, by0, by1)
        assert same(got, want), f"{name} encode/decode mismatch"
    print("unit test: shared_up and shared_down 12-bit pack/unpack exact", flush=True)


def run_moe_one(card: Card, experts: Kind, door_name: str, rows: int,
                w_rooms: dict[str, Room], mix_rooms: dict[str, Room] | None,
                x: np.ndarray, wide: np.ndarray, gains: np.ndarray,
                scale: tuple[float, float, float, float, float] | None = None) -> dict[str, np.ndarray]:
    r_state = Room(card, np.zeros(256, np.uint8))
    r_post = Room(card, np.zeros(l1.POST1.itemsize, np.uint8))
    r_hidden = Room(card, np.ascontiguousarray(x[:rows]))
    r_wide = Room(card, np.ascontiguousarray(wide[:rows]))
    r_gains = Room(card, np.ascontiguousarray(gains[:rows]))
    r_mixed = Room(card, np.full((rows, HIDDEN), 7, HALF))
    r_mix_work = Room(card, np.zeros(l1.WORK1.itemsize // 4, FLOAT))
    r_work = Room(card, np.zeros(352, np.uint32))
    r_scores = Room(card, np.zeros((MOST, 3, 32, 4), FLOAT))
    r_middle = Room(card, np.zeros((129, 16, 64, 8), HALF))
    m_fields = {
        "mix_norm": mix_rooms["norm"] if mix_rooms else 0,
        "mix_down": mix_rooms["down"] if mix_rooms else 0,
        "mix_up": mix_rooms["up"] if mix_rooms else 0,
        "mix_block": mix_rooms["block"] if (mix_rooms and mix_rooms.get("block") is not None) else 0,
    }
    fields: dict[str, object] = dict(
        rows=rows, state=r_state, post=r_post, hidden=r_hidden, wide=r_wide, mixed=r_mixed, gains=r_gains,
        mix_work=r_mix_work, work=r_work, scores=r_scores, middle=r_middle, **w_rooms, **m_fields,
    )
    if scale is not None:
        fields["scale"] = scale
    try:
        experts.door(door_name, **fields)()
        card.wait()
        assert not r_state.get().any(), f"{door_name} fault {r_state.get().view(np.uint32)[0]}"
        assert not r_work.get().any(), f"{door_name} left work non-zero"
        assert not r_scores.get().view(np.uint8).any(), f"{door_name} left scores non-zero"
        assert not r_middle.get().view(np.uint8).any(), f"{door_name} left middle non-zero"
        out = {"mixed": r_mixed.get().copy(), "wide": r_wide.get().copy(), "gains": r_gains.get().copy()}
        if not mix_rooms:
            # Without a mixer, result lies in post page 0 sums
            post_arr = r_post.get().view(l1.POST1)[0]
            sums = post_arr["pages"][0, 0]["sums"][:, :rows, :]  # [64, rows, 32]
            out["sums"] = sums.transpose(1, 0, 2).reshape(rows, HIDDEN).copy()
        return out
    finally:
        for rm in (r_state, r_post, r_hidden, r_wide, r_gains, r_mixed, r_mix_work, r_work, r_scores, r_middle):
            rm.free()


def check(card: Card, libs: Path, data: Path) -> None:
    experts = Kind(card, libs, "experts")
    pack = moe4.Pack(data / "tp1/rank0.hpk")
    capture = data / "capture-129"
    x_all = np.fromfile(capture / "experts_route.hidden.in", HALF).reshape(-1, HIDDEN)[-MOST:]
    wide_all = np.fromfile(capture / "state_inject.wide.in", FLOAT).reshape(-1, STREAMS, HIDDEN)[-MOST:]
    gains_all = np.fromfile(capture / "state_inject.gains.in", FLOAT).reshape(-1, STREAMS)[-MOST:]

    base = "layers.1.mlp."
    raw_gate = pack.half(base + "shared_expert.gate_proj.weight")
    raw_up = pack.half(base + "shared_expert.up_proj.weight")
    raw_down = pack.half(base + "shared_expert.down_proj.weight")
    mix_raw = moe4.mixer(pack, "layers.2.attn_hyper_connection")

    g_ex, bg = d12.settled_single(raw_gate)
    u_ex, bu = d12.settled_single(raw_up)
    d_ex, bd = d12.settled_single(raw_down)
    md_ex, bmd = d12.settled_single(mix_raw["down"])
    mu_ex, bmu = d12.settled_single(mix_raw["up"])
    g_c, bg2 = encode_shared_up(raw_gate)
    u_c, bu2 = encode_shared_up(raw_up)
    d_c, bd2 = encode_shared_down(raw_down)
    md_c, bmd2 = d12.encode_qwen(mix_raw["down"])
    mu_c, bmu2 = d12.encode_qwen(mix_raw["up"])
    assert (bg, bu, bd, bmd, bmu) == (bg2, bu2, bd2, bmd2, bmu2)
    scales = tuple(float(2.0 ** (b - 3)) for b in (bg, bu, bd, bmd, bmu))

    w_raw_rooms = l1.moe_weights_one(card, pack, 1)
    w_common = {k: w_raw_rooms[k] for k in ("router", "bypass", "w13", "s13", "g13", "w2", "s2", "g2")}
    w_ex = w_common | {"gate": Room(card, np.ascontiguousarray(g_ex)), "up": Room(card, np.ascontiguousarray(u_ex)), "down": Room(card, np.ascontiguousarray(d_ex))}
    w_12 = w_common | {"gate": Room(card, g_c), "up": Room(card, u_c), "down": Room(card, d_c)}

    r_mnorm, r_mblk = Room(card, np.ascontiguousarray(mix_raw["norm"])), Room(card, np.ascontiguousarray(mix_raw["block"]))
    mix_ex = {"norm": r_mnorm, "block": r_mblk, "down": Room(card, np.ascontiguousarray(md_ex)), "up": Room(card, np.ascontiguousarray(mu_ex))}
    mix_12 = {"norm": r_mnorm, "block": r_mblk, "down": Room(card, md_c), "up": Room(card, mu_c)}
    mix_raw_r = {"norm": r_mnorm, "block": r_mblk, "down": Room(card, np.ascontiguousarray(mix_raw["down"])), "up": Room(card, np.ascontiguousarray(mix_raw["up"]))}

    # 1. Bit-for-bit equality across 1..16 rows (with mixer and without mixer).
    for rows in range(1, MOST + 1):
        a = run_moe_one(card, experts, "qwen_moe_one", rows, w_ex, mix_ex, x_all, wide_all, gains_all)
        b = run_moe_one(card, experts, "qwen_moe_twelve_one", rows, w_12, mix_12, x_all, wide_all, gains_all, scale=scales)
        for k in ("mixed", "wide", "gains"):
            assert same(b[k], a[k]), f"exact moe 12b != FP16 rows={rows} field={k}"
    for rows in (1, 8, 16):
        a = run_moe_one(card, experts, "qwen_moe_one", rows, w_ex, None, x_all, wide_all, gains_all)
        b = run_moe_one(card, experts, "qwen_moe_twelve_one", rows, w_12, None, x_all, wide_all, gains_all, scale=scales)
        assert same(b["sums"], a["sums"]), f"exact moe no-mixer 12b != FP16 rows={rows}"
    print("exact weights: 1..16 rows (with mixer and standalone) bit-for-bit identical to FP16", flush=True)

    # 2. Raw tp1 weights vs FP16 and FP64 reference.
    r16 = run_moe_one(card, experts, "qwen_moe_one", 8, w_raw_rooms, mix_raw_r, x_all, wide_all, gains_all)
    r12 = run_moe_one(card, experts, "qwen_moe_twelve_one", 8, w_12, mix_12, x_all, wide_all, gains_all, scale=scales)
    want = mixed(wide_all[:8], gains_all[:8], l1.moe_expected_one(pack, 1, x_all[:8]), mix_raw)
    e16, e12 = errors(r16["mixed"], want["hidden"]), errors(r12["mixed"], want["hidden"])
    print(f"raw tp1 1x8: mixed err vs FP64: fp16={e16[0]:.3e} 12b={e12[0]:.3e}", flush=True)
    assert e12[0] <= max(e16[0] * 1.02, 1e-6) and e12[0] <= rounded(want["hidden"])

    # 3. Spoiled weight detection in gate, up, down, mix_down, mix_up.
    for which, src, is_mix in (("gate", g_c, False), ("up", u_c, False), ("down", d_c, False), ("down", md_c, True), ("up", mu_c, True)):
        bad = src.copy()
        bad.reshape(-1)[0] ^= np.uint32(1 << 13)
        r_bad = Room(card, bad)
        try:
            bw, bm = dict(w_12), dict(mix_12)
            if is_mix:
                bm[which] = r_bad
            else:
                bw[which] = r_bad
            got_bad = run_moe_one(card, experts, "qwen_moe_twelve_one", 8, bw, bm, x_all, wide_all, gains_all, scale=scales)
            changed = any(not same(got_bad[k], r12[k]) for k in ("mixed", "wide", "gains"))
            assert changed, f"spoiled {'mix_' if is_mix else ''}{which} was NOT caught!"
        finally:
            r_bad.free()
    print("spoiled weights: 1-bit corruption in gate, up, down, mix_down, mix_up all caught", flush=True)

    # 4. Invalid scale refusal.
    for idx in range(5):
        bad_s = list(scales)
        bad_s[idx] = 0.0
        try:
            run_moe_one(card, experts, "qwen_moe_twelve_one", 1, w_12, mix_12, x_all, wide_all, gains_all, scale=tuple(bad_s))
            raise AssertionError(f"invalid scale {bad_s} accepted")
        except RuntimeError:
            pass
    print("invalid scale refusal: passed", flush=True)

    for rm in (*w_raw_rooms.values(), w_ex["gate"], w_ex["up"], w_ex["down"], w_12["gate"], w_12["up"], w_12["down"],
               r_mnorm, r_mblk, mix_ex["down"], mix_ex["up"], mix_12["down"], mix_12["up"], mix_raw_r["down"], mix_raw_r["up"]):
        rm.free()


def bench(card: Card, libs: Path, data: Path) -> None:
    experts = Kind(card, libs, "experts")
    pack = moe4.Pack(data / "tp1/rank0.hpk")
    capture = data / "capture-129"
    x0 = np.fromfile(capture / "experts_route.hidden.in", HALF).reshape(-1, HIDDEN)[-MOST:]
    wide0 = np.fromfile(capture / "state_inject.wide.in", FLOAT).reshape(-1, STREAMS, HIDDEN)[-MOST:]
    gains0 = np.fromfile(capture / "state_inject.gains.in", FLOAT).reshape(-1, STREAMS)[-MOST:]

    w16, w12, m16, m12, scales = [], [], [], [], []
    for layer in TIME_LAYERS:
        wr = l1.moe_weights_one(card, pack, layer, router_of=1)
        base = f"layers.{layer}.mlp."
        gc, bg = encode_shared_up(pack.half(base + "shared_expert.gate_proj.weight"))
        uc, bu = encode_shared_up(pack.half(base + "shared_expert.up_proj.weight"))
        dc, bd = encode_shared_down(pack.half(base + "shared_expert.down_proj.weight"))
        w16.append(wr)
        w12.append({k: wr[k] for k in ("router", "bypass", "w13", "s13", "g13", "w2", "s2", "g2")} |
                   {"gate": Room(card, gc), "up": Room(card, uc), "down": Room(card, dc)})
        mr = moe4.mixer(pack, f"layers.{layer + 1}.attn_hyper_connection")
        mdc, bmd = d12.encode_qwen(mr["down"])
        muc, bmu = d12.encode_qwen(mr["up"])
        rn, rb = Room(card, np.ascontiguousarray(mr["norm"])), Room(card, np.ascontiguousarray(mr["block"]))
        m16.append({"mix_norm": rn, "mix_block": rb, "mix_down": Room(card, np.ascontiguousarray(mr["down"])), "mix_up": Room(card, np.ascontiguousarray(mr["up"]))})
        m12.append({"mix_norm": rn, "mix_block": rb, "mix_down": Room(card, mdc), "mix_up": Room(card, muc)})
        scales.append(tuple(float(2.0 ** (b - 3)) for b in (bg, bu, bd, bmd, bmu)))

    r_state = Room(card, np.zeros(256, np.uint8))
    r_post = Room(card, np.zeros(l1.POST1.itemsize, np.uint8))
    r_hidden = Room(card, np.ascontiguousarray(x0))
    r_wide = Room(card, np.ascontiguousarray(wide0))
    r_gains = Room(card, np.ascontiguousarray(gains0))
    r_mixed = Room(card, np.zeros((MOST, HIDDEN), HALF))
    r_mix_work = Room(card, np.zeros(l1.WORK1.itemsize // 4, FLOAT))
    r_work = Room(card, np.zeros(352, np.uint32))
    r_scores = Room(card, np.zeros((MOST, 3, 32, 4), FLOAT))
    r_middle = Room(card, np.zeros((129, 16, 64, 8), HALF))
    no_mix = {"mix_norm": 0, "mix_down": 0, "mix_up": 0, "mix_block": 0}

    def build(use_twelve: bool, with_mix: bool, rows: int):
        calls = []
        for i in range(len(TIME_LAYERS)):
            common = dict(rows=rows, state=r_state, post=r_post, hidden=r_hidden, wide=r_wide, mixed=r_mixed, gains=r_gains,
                          mix_work=r_mix_work, work=r_work, scores=r_scores, middle=r_middle)
            if use_twelve:
                calls.append(experts.door("qwen_moe_twelve_one", scale=scales[i], **common, **w12[i], **(m12[i] if with_mix else no_mix)))
            else:
                calls.append(experts.door("qwen_moe_one", **common, **w16[i], **(m16[i] if with_mix else no_mix)))
        return moe4.record(card, calls)

    for label, with_mix in (("Cold MoE + Mixer (8 distinct layers)", True), ("Cold MoE without Mixer (shared only, 8 distinct layers)", False)):
        print(f"=== {label} ===", flush=True)
        for rows in (1, 4, 8, 16):
            g16, g12 = build(False, with_mix, rows), build(True, with_mix, rows)
            laps = []
            for lap in range(17):
                row = [0.0, 0.0]
                for idx in ((0, 1) if lap % 2 == 0 else (1, 0)):
                    r_hidden.put(x0)
                    r_wide.put(wide0)
                    r_gains.put(gains0)
                    card.wait()
                    time.sleep(0.008)
                    row[idx] = card.microseconds((g16, g12)[idx], 1) / len(TIME_LAYERS)
                laps.append(row)
            laps = np.array(laps[1:])
            diff = laps[:, 1] - laps[:, 0]
            med16, med12 = float(np.median(laps[:, 0])), float(np.median(laps[:, 1]))
            wins = int((diff < 0).sum())
            print(f"{'moe+mix' if with_mix else 'moe    '} {rows:2d}r: fp16={med16:6.2f} us/L  12b={med12:6.2f} us/L  "
                  f"diff={float(np.median(diff)):+6.2f} us/L ({100*(med12-med16)/med16:+5.1f}%, laps {diff.min():+.2f}..{diff.max():+.2f}, {wins}/16)", flush=True)
            assert not r_state.get().any(), f"fault in moe bench with_mix={with_mix} rows={rows}"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("libs", nargs="?", type=Path)
    p.add_argument("data", nargs="?", type=Path)
    p.add_argument("--unit", action="store_true")
    p.add_argument("--times", action="store_true")
    args = p.parse_args()
    if args.unit:
        unit_test()
        return
    assert args.libs is not None and args.data is not None
    card = Card(0)
    print(card.name, flush=True)
    if args.times:
        bench(card, args.libs, args.data)
    else:
        check(card, args.libs, args.data)
        print("PASS")


if __name__ == "__main__":
    main()
