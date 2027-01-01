# SPDX-License-Identifier: Apache-2.0
"""qwen_mixer_twelve.py LIBS DATA [--times]: check and time twelve-bit Qwen4 mixer on one card.

Check mode (3090):
  python3 kernels/test/qwen_mixer_twelve.py build/NAME/ptx data
Time mode (V100):
  python3 kernels/test/qwen_mixer_twelve.py build/NAME/sm --times data

Verifies:
1. Bit-for-bit equality between state_qwen_mixer_one (FP16) and state_qwen_mixer_twelve_one (12-bit)
   for 1..16 rows, both standalone (incoming=0) and with `out` matrix (incoming=1), with and without `block`,
   when weights are held exactly in twelve bits.
2. Accuracy on raw tp1 weights against FP16 and FP64.
3. Spoiled weight detection (1-bit flip in down, up, and optional matrix) and invalid scale refusal.
4. --times: alternating FP16 vs 12-bit laps across 16 cold mixers from tp1 (>134 MB FP16 >> 6 MB L2)
   at 1x1, 1x4, 1x8, and 2x8, both standalone and with `out`.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

KERNELS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(KERNELS / p) for p in ("test", "links/tests", "experts/test", "state")]
import qwen_delta_twelve as d12  # noqa: E402
import qwen_moe as moe4  # noqa: E402
from card import Card, Kind, Room  # noqa: E402
from qwen_letters import FLOAT, HALF, HIDDEN, MOST, STREAMS, errors, mixed, rounded, same  # noqa: E402

TIME_MIXERS = [
    *(f"layers.{i}.attn_hyper_connection" for i in range(8)),
    *(f"layers.{i}.mlp_hyper_connection" for i in range(8)),
]
TIME_OUTS = [f"layers.{i}.linear_attn.out_proj.weight" for i in (0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18, 20)]


def run_mixer_one(card: Card, state: Kind, door_name: str, rows: int, incoming: int,
                  mix_rooms: dict[str, Room], wide: np.ndarray, gains: np.ndarray,
                  seen_room: Room | None = None, matrix_room: Room | None = None,
                  scale: tuple[float, float, float] | None = None) -> dict[str, np.ndarray]:
    r_state = Room(card, np.zeros(256, np.uint8))
    r_post = Room(card, np.zeros(d12.POST1.itemsize, np.uint8))
    r_wide = Room(card, np.ascontiguousarray(wide[:rows]))
    r_gains = Room(card, np.ascontiguousarray(gains[:rows]))
    r_hidden = Room(card, np.full((rows, HIDDEN), 7, HALF))
    r_work = Room(card, np.zeros(d12.WORK1.itemsize // 4, FLOAT))
    fields: dict[str, object] = dict(
        rows=rows, incoming=incoming,
        seen=seen_room if seen_room is not None else 0,
        matrix=matrix_room if matrix_room is not None else 0,
        state=r_state, post=r_post, wide=r_wide, hidden=r_hidden, gains=r_gains, work=r_work,
        norm=mix_rooms["norm"], down=mix_rooms["down"], up=mix_rooms["up"],
        block=mix_rooms["block"] if mix_rooms.get("block") is not None else 0,
    )
    if scale is not None:
        fields["scale"] = scale
    try:
        state.door(door_name, **fields)()
        card.wait()
        assert not r_state.get().any(), f"{door_name} fault {r_state.get().view(np.uint32)[0]}"
        return {"hidden": r_hidden.get().copy(), "wide": r_wide.get().copy(), "gains": r_gains.get().copy()}
    finally:
        for rm in (r_state, r_post, r_wide, r_gains, r_hidden, r_work):
            rm.free()


def check(card: Card, libs: Path, data: Path) -> None:
    state = Kind(card, libs, "state")
    pack = moe4.Pack(data / "tp1/rank0.hpk")
    capture = data / "capture-129"
    wide_all = np.fromfile(capture / "state_inject.wide.in", FLOAT).reshape(-1, STREAMS, HIDDEN)[-MOST:]
    gains_all = np.fromfile(capture / "state_inject.gains.in", FLOAT).reshape(-1, STREAMS)[-MOST:]
    rng = np.random.default_rng(17)
    seen_all = (rng.standard_normal((MOST, 4096)).astype(np.float32) * 0.1).astype(HALF)

    mix_raw = moe4.mixer(pack, "layers.1.mlp_hyper_connection")
    out_raw = pack.half("layers.1.linear_attn.out_proj.weight")

    dn_ex, by_d = d12.settled_single(mix_raw["down"])
    up_ex, by_u = d12.settled_single(mix_raw["up"])
    om_ex, by_o = d12.settled_single(out_raw)
    dn_c, by_d2 = d12.encode_qwen(mix_raw["down"])
    up_c, by_u2 = d12.encode_qwen(mix_raw["up"])
    om_c, by_o2 = d12.encode_qwen(out_raw)
    assert (by_d, by_u, by_o) == (by_d2, by_u2, by_o2)
    scales = (float(2.0 ** (by_d - 3)), float(2.0 ** (by_u - 3)), float(2.0 ** (by_o - 3)))

    r_norm = Room(card, np.ascontiguousarray(mix_raw["norm"]))
    r_block = Room(card, np.ascontiguousarray(mix_raw["block"]))
    r_dn_ex, r_up_ex = Room(card, np.ascontiguousarray(dn_ex)), Room(card, np.ascontiguousarray(up_ex))
    r_dn_c, r_up_c = Room(card, dn_c), Room(card, up_c)
    r_om_ex, r_om_c = Room(card, np.ascontiguousarray(om_ex)), Room(card, om_c)
    r_seen = Room(card, np.ascontiguousarray(seen_all))

    fp16_ex = {"norm": r_norm, "down": r_dn_ex, "up": r_up_ex, "block": r_block}
    twelve_m = {"norm": r_norm, "down": r_dn_c, "up": r_up_c, "block": r_block}

    # 1. Bit-for-bit exactness across 1..16 rows: standalone (incoming=0), with out (incoming=1), and without block (final mixer).
    for rows in range(1, MOST + 1):
        for with_out in (False, True):
            a = run_mixer_one(card, state, "qwen_mixer_one", rows, int(with_out), fp16_ex, wide_all, gains_all,
                              r_seen if with_out else None, r_om_ex if with_out else None)
            b = run_mixer_one(card, state, "qwen_mixer_twelve_one", rows, int(with_out), twelve_m, wide_all, gains_all,
                              r_seen if with_out else None, r_om_c if with_out else None, scale=scales)
            for k in ("hidden", "wide", "gains"):
                assert same(b[k], a[k]), f"exact mixer 12b != FP16 rows={rows} with_out={with_out} field={k}"
    for rows in (1, 8, 16):
        a = run_mixer_one(card, state, "qwen_mixer_one", rows, 0, fp16_ex | {"block": None}, wide_all, gains_all)
        b = run_mixer_one(card, state, "qwen_mixer_twelve_one", rows, 0, twelve_m | {"block": None}, wide_all, gains_all, scale=scales)
        for k in ("hidden", "wide", "gains"):
            assert same(b[k], a[k]), f"exact final mixer 12b != FP16 rows={rows} field={k}"
    print("exact weights: 1..16 rows (standalone, with out, final no-block) bit-for-bit identical to FP16", flush=True)

    # 2. Raw tp1 weights vs FP16 and FP64 reference.
    r_dn_raw, r_up_raw = Room(card, np.ascontiguousarray(mix_raw["down"])), Room(card, np.ascontiguousarray(mix_raw["up"]))
    r_om_raw = Room(card, np.ascontiguousarray(out_raw))
    raw_fp16 = run_mixer_one(card, state, "qwen_mixer_one", 8, 1,
                             {"norm": r_norm, "down": r_dn_raw, "up": r_up_raw, "block": r_block},
                             wide_all, gains_all, r_seen, r_om_raw)
    raw_12 = run_mixer_one(card, state, "qwen_mixer_twelve_one", 8, 1, twelve_m, wide_all, gains_all, r_seen, r_om_c, scale=scales)
    want_sum = seen_all[:8].astype(np.float64) @ out_raw.astype(np.float64).T
    want = mixed(wide_all[:8], gains_all[:8], want_sum, mix_raw)
    e16, e12 = errors(raw_fp16["hidden"], want["hidden"]), errors(raw_12["hidden"], want["hidden"])
    print(f"raw tp1 1x8 + out: hidden err vs FP64: fp16={e16[0]:.3e} 12b={e12[0]:.3e}", flush=True)
    assert e12[0] <= max(e16[0] * 1.02, 1e-6) and e12[0] <= rounded(want["hidden"])

    # 3. Spoiled weight detection in down, up, and matrix.
    for which, src in (("down", dn_c), ("up", up_c), ("matrix", om_c)):
        bad = src.copy()
        bad[0, 0, 0, 0, 0] ^= np.uint32(1 << 13)
        r_bad = Room(card, bad)
        try:
            m = dict(twelve_m)
            mat = r_om_c
            if which == "matrix":
                mat = r_bad
            else:
                m[which] = r_bad
            got_bad = run_mixer_one(card, state, "qwen_mixer_twelve_one", 8, 1, m, wide_all, gains_all, r_seen, mat, scale=scales)
            changed = any(not same(got_bad[k], raw_12[k]) for k in ("hidden", "wide", "gains"))
            assert changed, f"spoiled {which} was NOT caught!"
        finally:
            r_bad.free()
    print("spoiled weights: 1-bit corruption in down, up, and matrix all caught", flush=True)

    # 4. Invalid scale refusal.
    for bad_s in ((0.0, scales[1], scales[2]), (scales[0], -1.0, scales[2]), (scales[0], scales[1], 0.0)):
        try:
            run_mixer_one(card, state, "qwen_mixer_twelve_one", 1, 1, twelve_m, wide_all, gains_all, r_seen, r_om_c, scale=bad_s)
            raise AssertionError(f"invalid scale {bad_s} accepted")
        except RuntimeError:
            pass
    print("invalid scale refusal: passed", flush=True)

    for rm in (r_norm, r_block, r_dn_ex, r_up_ex, r_dn_c, r_up_c, r_om_ex, r_om_c, r_seen, r_dn_raw, r_up_raw, r_om_raw):
        rm.free()


def bench(card: Card, libs: Path, data: Path) -> None:
    state = Kind(card, libs, "state")
    pack = moe4.Pack(data / "tp1/rank0.hpk")
    capture = data / "capture-129"
    wide0 = np.fromfile(capture / "state_inject.wide.in", FLOAT).reshape(-1, STREAMS, HIDDEN)[-MOST:]
    gains0 = np.fromfile(capture / "state_inject.gains.in", FLOAT).reshape(-1, STREAMS)[-MOST:]
    rng = np.random.default_rng(17)
    seen0 = (rng.standard_normal((MOST, 4096)).astype(np.float32) * 0.1).astype(HALF)

    fp16_m, twelve_m, fp16_o, twelve_o, scales = [], [], [], [], []
    for mname, oname in zip(TIME_MIXERS, TIME_OUTS):
        m = moe4.mixer(pack, mname)
        o = pack.half(oname)
        dc, bd = d12.encode_qwen(m["down"])
        uc, bu = d12.encode_qwen(m["up"])
        oc, bo = d12.encode_qwen(o)
        r_norm, r_blk = Room(card, np.ascontiguousarray(m["norm"])), Room(card, np.ascontiguousarray(m["block"]))
        fp16_m.append({"norm": r_norm, "block": r_blk, "down": Room(card, np.ascontiguousarray(m["down"])), "up": Room(card, np.ascontiguousarray(m["up"]))})
        twelve_m.append({"norm": r_norm, "block": r_blk, "down": Room(card, dc), "up": Room(card, uc)})
        fp16_o.append(Room(card, np.ascontiguousarray(o)))
        twelve_o.append(Room(card, oc))
        scales.append((float(2.0 ** (bd - 3)), float(2.0 ** (bu - 3)), float(2.0 ** (bo - 3))))

    r_wide = Room(card, np.ascontiguousarray(wide0))
    r_gains = Room(card, np.ascontiguousarray(gains0))
    r_hidden = Room(card, np.zeros((MOST, HIDDEN), HALF))
    r_seen = Room(card, np.ascontiguousarray(seen0))
    r_state = Room(card, np.zeros(256, np.uint8))
    r_post = Room(card, np.zeros(d12.POST1.itemsize, np.uint8))
    r_work = Room(card, np.zeros(d12.WORK1.itemsize // 4, FLOAT))

    def build(use_twelve: bool, with_out: bool, rows: int):
        calls = []
        for i in range(len(TIME_MIXERS)):
            common = dict(rows=rows, incoming=int(with_out), seen=r_seen if with_out else 0,
                          state=r_state, post=r_post, wide=r_wide, hidden=r_hidden, gains=r_gains, work=r_work)
            if use_twelve:
                calls.append(state.door("qwen_mixer_twelve_one", scale=scales[i],
                                        matrix=twelve_o[i] if with_out else 0, **common, **twelve_m[i]))
            else:
                calls.append(state.door("qwen_mixer_one",
                                        matrix=fp16_o[i] if with_out else 0, **common, **fp16_m[i]))
        return moe4.record(card, calls)

    for label, with_out in (("Cold Mixers alone (16 distinct mixers)", False), ("Cold Out + Mixers (16 distinct)", True)):
        print(f"=== {label} ===", flush=True)
        for rows in (1, 4, 8, 16):
            g16, g12 = build(False, with_out, rows), build(True, with_out, rows)
            laps = []
            for lap in range(17):
                row = [0.0, 0.0]
                for idx in ((0, 1) if lap % 2 == 0 else (1, 0)):
                    r_wide.put(wide0)
                    r_gains.put(gains0)
                    card.wait()
                    time.sleep(0.008)
                    row[idx] = card.microseconds((g16, g12)[idx], 1) / len(TIME_MIXERS)
                laps.append(row)
            laps = np.array(laps[1:])
            diff = laps[:, 1] - laps[:, 0]
            m16, m12 = float(np.median(laps[:, 0])), float(np.median(laps[:, 1]))
            wins = int((diff < 0).sum())
            print(f"{'out+mix' if with_out else 'mixer  '} {rows:2d}r: fp16={m16:6.2f} us  12b={m12:6.2f} us  "
                  f"diff={float(np.median(diff)):+6.2f} us ({100*(m12-m16)/m16:+5.1f}%, laps {diff.min():+.2f}..{diff.max():+.2f}, {wins}/16)", flush=True)
            assert not r_state.get().any(), f"fault in mixer bench rows={rows}"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("libs", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("--times", action="store_true")
    args = p.parse_args()
    card = Card(0)
    print(card.name, flush=True)
    if args.times:
        bench(card, args.libs, args.data)
    else:
        check(card, args.libs, args.data)
        print("PASS")


if __name__ == "__main__":
    main()
