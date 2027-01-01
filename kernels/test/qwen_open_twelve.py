# SPDX-License-Identifier: Apache-2.0
"""qwen_open_twelve.py LIBS DATA [--times]: check and time state_qwen_open_twelve on one card.

Check mode (3090):
  python3 kernels/test/qwen_open_twelve.py build/NAME/ptx data
Time mode (V100):
  python3 kernels/test/qwen_open_twelve.py build/NAME/sm --times data

Verifies:
1. Bit-for-bit equality of state_qwen_open_twelve against settled_single(w) for ALL 4,096 12-bit code
   patterns across by = 0..18 (proving HMUL2 scale_eight is exact even for subnormals).
2. Bit-for-bit equality against settled_single(w) on all 3 layouts (Standard, SharedUp, SharedDown) using
   real tp1 matrices (delta.{in,out}, indexed.{in,o}, mixer.{down,up}, shared.{gate,up,down}).
3. Prompt-pass distance from FP64 beside FP16 on real capture-129 rows (129 rows) through open_twelve +
   multiply_half_rows (delta.in, delta.out, indexed.in, indexed.o), state_add_mix, and experts_qwen_shared_one.
4. Spoiled weight detection and invalid argument refusal.
5. --times: V100 expand latency across cold matrices of every Qwen4 shape and total per-prompt expand cost.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

KERNELS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(KERNELS / p) for p in ("test", "links/tests", "experts/test", "state", "round/test")]
import qwen_delta_test as delta4  # noqa: E402
import qwen_delta_twelve as d12  # noqa: E402
import qwen_moe as moe4  # noqa: E402
import qwen_moe_twelve as m12  # noqa: E402
from card import Card, Kind, Room  # noqa: E402
from qwen_letters import FLOAT, HALF, HIDDEN, STREAMS, errors, mixed, rounded, same  # noqa: E402


def open_on_card(card: Card, state: Kind, codes: np.ndarray, rows: int, cols: int, layout: int, by: int) -> np.ndarray:
    r_in = Room(card, np.ascontiguousarray(codes))
    r_out = Room(card, np.full((rows, cols), 7, HALF))
    try:
        state.door("qwen_open_twelve", rows=rows, cols=cols, layout=layout, scale=float(2.0 ** (by - 3)), codes=r_in, output=r_out)()
        card.wait()
        return r_out.get().copy()
    finally:
        r_in.free()
        r_out.free()


def check(card: Card, libs: Path, data: Path) -> None:
    state = Kind(card, libs, "state")
    mul = Kind(card, libs, "multiply")
    experts = Kind(card, libs, "experts")
    pack = moe4.Pack(data / "tp1/rank0.hpk")
    capture = data / "capture-129"

    # 1. Exhaustive check: all 4,096 12-bit code patterns across by = 0..18 (Standard layout 256x256).
    all_pat = np.array([((s << 15) | (u << 3)) for s in range(2) for u in range(2048)], dtype=np.uint16)
    assert len(all_pat) == 4096
    tile_pat = np.tile(all_pat, 16).reshape(256, 256)
    for by in range(0, 19):
        # Pack directly from patterns at this `by` by constructing settled FP16 values for valid patterns (< FP16 max).
        vals_f32 = tile_pat.view(HALF).astype(np.float32) * np.float32(2.0 ** (by - 3))
        if not np.isfinite(vals_f32).all() or float(np.abs(vals_f32).max()) > 65504.0:
            # Clamp entries that exceed FP16 finite max (only happens for by=18 at top exponent).
            mask = np.abs(vals_f32) <= 65504.0
            vals_h = np.where(mask, vals_f32, 0.0).astype(HALF)
        else:
            vals_h = vals_f32.astype(HALF)
        # Pack using d12.encode_qwen at forced `by`
        pat = d12.patterns_single(vals_h, by).astype(np.uint32)
        x = pat.reshape(256 // 8, 8, 256 // 128, 4, 4, 4, 2)
        pairs = x[..., 0] | (x[..., 1] << np.uint32(16))
        turn = lambda v, up: ((v << np.uint32(up)) | (v >> np.uint32(32 - up))) & np.uint32(0xFFFFFFFF)  # noqa: E731
        a, b, c, d = (pairs[..., k] for k in range(4))
        w0 = (a & np.uint32(d12.FRONT_MOST)) | turn(b & np.uint32(d12.BACK_MOST), 8)
        w1 = (c & np.uint32(d12.FRONT_MOST)) | turn(d & np.uint32(d12.BACK_MOST), 8)
        w2 = (a & np.uint32(d12.FRONT_REST)) | (b & np.uint32(d12.BACK_REST)) | turn(c & np.uint32(d12.FRONT_REST), 30) | turn(d & np.uint32(d12.BACK_REST), 1)
        words = np.stack([w0, w1, w2], axis=-1).transpose(0, 2, 4, 1, 3, 5).reshape(32, 2, 4, 8, 12)
        lane = np.arange(32)
        by_lane = words[:, :, (lane >> 2) & 3, (lane & 3) + (lane >> 4) * 4, :]
        packed = np.ascontiguousarray(by_lane.reshape(32, 2, 32, 3, 4).transpose(0, 1, 3, 2, 4), dtype=np.uint32)
        want = (pat.astype(np.uint16).view(HALF).astype(np.float32) * np.float32(2.0 ** (by - 3))).astype(HALF)
        got = open_on_card(card, state, packed, 256, 256, 0, by)
        assert same(got, want), f"exhaustive pattern mismatch at by={by}"
    print("exhaustive 12-bit patterns (all 4096 x by=0..18): bit-for-bit exact", flush=True)

    # 2. All 3 layouts on real tp1 matrices: bit-for-bit match to settled_single(w).
    dw1 = delta4.weights(pack, 1)
    of3 = "layers.3.self_attn."
    idx_in = pack.run([of3 + n for n in ("q_proj.weight", "k_proj.weight", "v_proj.weight", "indexer.index_qk_proj.weight")]).view(HALF).reshape(-1, HIDDEN)
    idx_out = pack.half(of3 + "o_proj.weight")
    mix1 = moe4.mixer(pack, "layers.1.mlp_hyper_connection")
    sh_g = pack.half("layers.1.mlp.shared_expert.gate_proj.weight")
    sh_u = pack.half("layers.1.mlp.shared_expert.up_proj.weight")
    sh_d = pack.half("layers.1.mlp.shared_expert.down_proj.weight")

    real_mats = [
        ("delta.in", dw1["matrix"], 0, d12.encode_qwen),
        ("delta.out", dw1["last"], 0, d12.encode_qwen),
        ("indexed.in", idx_in, 0, d12.encode_qwen),
        ("indexed.out", idx_out, 0, d12.encode_qwen),
        ("mixer.down", mix1["down"], 0, d12.encode_qwen),
        ("mixer.up", mix1["up"], 0, d12.encode_qwen),
        ("shared.gate", sh_g, 1, m12.encode_shared_up),
        ("shared.up", sh_u, 1, m12.encode_shared_up),
        ("shared.down", sh_d, 2, m12.encode_shared_down),
    ]
    opened: dict[str, np.ndarray] = {}
    for name, raw, layout, enc in real_mats:
        want, by0 = d12.settled_single(raw)
        packed, by1 = enc(raw)
        assert by0 == by1
        got = open_on_card(card, state, packed, raw.shape[0], raw.shape[1], layout, by1)
        assert same(got, want), f"real matrix {name} (layout {layout}) open_twelve != settled_single"
        exact_frac = float((got.view(np.uint16) == raw.view(np.uint16)).mean())
        opened[name] = got
        print(f"  {name:12s} {raw.shape[0]:5d}x{raw.shape[1]:<4d} layout={layout} by={by1}: open==settled bit-exact ({100*exact_frac:.3f}% == raw FP16)", flush=True)

    # 3. Prompt-pass distance from FP64 beside FP16 on 129 captured rows (projections, mixer, shared expert).
    x129 = np.fromfile(capture / "multiply_half_rows.input.in", HALF).reshape(-1, HIDDEN)
    seen129 = np.fromfile(capture / "state_delta.output.out", HALF).reshape(-1, 4096)
    wide129 = np.fromfile(capture / "state_inject.wide.in", FLOAT).reshape(-1, STREAMS, HIDDEN)
    gains129 = np.fromfile(capture / "state_inject.gains.in", FLOAT).reshape(-1, STREAMS)
    n = len(x129)
    assert n == 129

    def gemm(x: np.ndarray, w: np.ndarray) -> np.ndarray:
        rx, rw = Room(card, np.ascontiguousarray(x)), Room(card, np.ascontiguousarray(w))
        ro = Room(card, np.zeros((x.shape[0], w.shape[0]), HALF))
        try:
            mul.door("half_rows", rows=x.shape[0], width=x.shape[1], columns=w.shape[0], input=rx, matrix=rw, output=ro)()
            card.wait()
            return ro.get().copy()
        finally:
            rx.free(); rw.free(); ro.free()

    print("=== Prompt pass (129 rows) distance from FP64: FP16 vs 12-bit expanded ===", flush=True)
    for name, x_in, w_raw in (
        ("delta.in", x129, dw1["matrix"]),
        ("delta.out", seen129, dw1["last"]),
        ("indexed.in", x129, idx_in),
        ("indexed.out", seen129, idx_out),
    ):
        ref64 = x_in.astype(np.float64) @ w_raw.astype(np.float64).T
        y16 = gemm(x_in, w_raw)
        y12 = gemm(x_in, opened[name])
        e16, e12 = errors(y16, ref64), errors(y12, ref64)
        ediff = errors(y12, y16.astype(np.float64))
        print(f"  {name:12s}: fp16={e16[0]:.3e} (max {e16[1]:.3e})  12b={e12[0]:.3e} (max {e12[1]:.3e})  12b_vs_fp16={ediff[0]:.3e}", flush=True)
        assert e12[0] <= max(e16[0] * 1.02, 1e-6) and e12[0] <= rounded(ref64)

    # Mixer prompt pass (state_add_mix on 129 rows)
    res129 = gemm(seen129, dw1["last"])
    def run_add_mix(dn: np.ndarray, up: np.ndarray) -> np.ndarray:
        r_res, r_w, r_g = Room(card, np.ascontiguousarray(res129)), Room(card, np.ascontiguousarray(wide129)), Room(card, np.ascontiguousarray(gains129))
        r_n, r_d, r_u, r_b = (Room(card, np.ascontiguousarray(v)) for v in (mix1["norm"], dn, up, mix1["block"]))
        r_h, r_s = Room(card, np.zeros((n, HIDDEN), HALF)), Room(card, np.zeros((n, 8192 + 256), FLOAT))
        try:
            state.door("add_mix", rows=n, result=r_res, wide=r_w, gains=r_g, norm=r_n, down=r_d, up=r_u, block=r_b, hidden=r_h, scratch=r_s)()
            card.wait()
            return r_h.get().copy()
        finally:
            for rm in (r_res, r_w, r_g, r_n, r_d, r_u, r_b, r_h, r_s):
                rm.free()
    want_mix = mixed(wide129, gains129, res129.astype(np.float64), mix1)["hidden"]
    m16, m12_h = run_add_mix(mix1["down"], mix1["up"]), run_add_mix(opened["mixer.down"], opened["mixer.up"])
    em16, em12 = errors(m16, want_mix), errors(m12_h, want_mix)
    emdiff = errors(m12_h, m16.astype(np.float64))
    print(f"  {'add_mix':12s}: fp16={em16[0]:.3e} (max {em16[1]:.3e})  12b={em12[0]:.3e} (max {em12[1]:.3e})  12b_vs_fp16={emdiff[0]:.3e}", flush=True)
    assert em12[0] <= max(em16[0] * 1.02, rounded(want_mix))

    # Shared expert prompt pass (experts_qwen_shared_one on 129 rows)
    bypass = pack.half("layers.1.mlp.shared_expert_gate.weight")
    def run_shared(g: np.ndarray, u: np.ndarray, d: np.ndarray) -> np.ndarray:
        rx, rp = Room(card, np.ascontiguousarray(x129)), Room(card, np.zeros((n, 8, HIDDEN), HALF))
        rg, ru, rd, rb = (Room(card, np.ascontiguousarray(v)) for v in (g, u, d, bypass))
        rmid, rres = Room(card, np.zeros((8 * n, 512), HALF)), Room(card, np.zeros((n, HIDDEN), HALF))
        try:
            experts.door("qwen_shared_one", rows=n, hidden=rx, parts=rp, gate=rg, up=ru, down=rd, bypass=rb, middle=rmid, result=rres)()
            card.wait()
            return rres.get().copy()
        finally:
            for rm in (rx, rp, rg, ru, rd, rb, rmid, rres):
                rm.free()
    x64 = x129.astype(np.float64)
    gain64 = 1.0 / (1.0 + np.exp(-x64 @ bypass.astype(np.float64)[0]))
    want_sh = gain64[:, None] * ((moe4.silu(x64 @ sh_g.astype(np.float64).T) * (x64 @ sh_u.astype(np.float64).T)) @ sh_d.astype(np.float64).T)
    s16, s12 = run_shared(sh_g, sh_u, sh_d), run_shared(opened["shared.gate"], opened["shared.up"], opened["shared.down"])
    es16, es12 = errors(s16, want_sh), errors(s12, want_sh)
    esdiff = errors(s12, s16.astype(np.float64))
    print(f"  {'shared_one':12s}: fp16={es16[0]:.3e} (max {es16[1]:.3e})  12b={es12[0]:.3e} (max {es12[1]:.3e})  12b_vs_fp16={esdiff[0]:.3e}", flush=True)
    assert es12[0] <= max(es16[0] * 1.02, rounded(want_sh))

    # 4. Spoiled weight & invalid argument refusal.
    packed_d, by_d = d12.encode_qwen(mix1["down"])
    bad_d = packed_d.copy()
    bad_d.reshape(-1)[0] ^= np.uint32(1 << 13)
    got_bad = open_on_card(card, state, bad_d, 256, 8192, 0, by_d)
    assert not same(got_bad, opened["mixer.down"]), "spoiled code not caught"
    r_c = Room(card, packed_d)
    r_o = Room(card, np.zeros((256, 8192), HALF))
    for kwargs in (
        dict(rows=256, cols=8192, layout=0, scale=0.0, codes=r_c, output=r_o),
        dict(rows=256, cols=8192, layout=1, scale=1.0, codes=r_c, output=r_o),
        dict(rows=256, cols=8192, layout=2, scale=1.0, codes=r_c, output=r_o),
    ):
        try:
            state.door("qwen_open_twelve", **kwargs)()
            raise AssertionError(f"invalid args accepted: {kwargs}")
        except RuntimeError:
            pass
    r_c.free(); r_o.free()
    print("spoiled weight and invalid args refusal: passed", flush=True)


def bench(card: Card, libs: Path, data: Path) -> None:
    state = Kind(card, libs, "state")
    shapes = [
        ("delta.in", 12352, 2048, 0, 30),
        ("delta.out", 2048, 4096, 0, 30),
        ("indexed.in", 9856, 2048, 0, 10),
        ("indexed.out", 2048, 4096, 0, 10),
        ("mixer.down", 256, 8192, 0, 80),
        ("mixer.up", 8192, 256, 0, 80),
        ("shared.up", 512, 2048, 1, 80),
        ("shared.down", 2048, 512, 2, 40),
    ]
    r_out = Room(card, np.zeros((12352, 2048), HALF))
    total_proj_ms, total_all_ms = 0.0, 0.0
    print("=== Cold state_qwen_open_twelve timings (8 distinct copies per shape) ===", flush=True)
    for name, rows, cols, layout, count in shapes:
        # Allocate enough copies so total bytes > 32 MB >> 6 MB L2
        nbytes = rows * cols * 3 // 2
        copies = max(4, (40 << 20) // nbytes)
        rooms = [Room(card, np.zeros(nbytes // 4, np.uint32)) for _ in range(copies)]
        g = moe4.record(card, [state.door("qwen_open_twelve", rows=rows, cols=cols, layout=layout, scale=1.0, codes=r, output=r_out) for r in rooms])
        laps = []
        for _ in range(17):
            card.wait(); time.sleep(0.005)
            laps.append(card.microseconds(g, 1) / copies)
        us = float(np.median(laps[1:]))
        gbps = (nbytes + rows * cols * 2) / (us * 1e3)
        ms_prompt = us * count / 1000.0
        total_all_ms += ms_prompt
        if name.startswith(("delta", "indexed")):
            total_proj_ms += ms_prompt
        print(f"  {name:12s} ({rows:5d}x{cols:<4d} L{layout} x{count:2d}): {us:6.2f} us ({gbps:5.1f} GB/s) -> {ms_prompt:5.2f} ms/prompt", flush=True)
        for r in rooms:
            r.free()
    r_out.free()
    print(f"TOTAL expand/prompt: 80 projections = {total_proj_ms:.2f} ms | all 360 matrices = {total_all_ms:.2f} ms", flush=True)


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
