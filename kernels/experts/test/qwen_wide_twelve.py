# SPDX-License-Identifier: Apache-2.0
"""qwen_wide_twelve.py LIBS DATA [--times]: verify and benchmark experts_qwen_wide_twelve_one.

Check mode (RTX 3090):
  python3 kernels/experts/test/qwen_wide_twelve.py build/NAME/ptx data
Time mode (V100):
  python3 kernels/experts/test/qwen_wide_twelve.py build/NAME/sm --times data

Verifies:
1. 100% bitwise equality between experts_qwen_wide_twelve_one and experts_qwen_moe_twelve_one
   across 1..64 rows (mixed capture-129 + hf.npz), reversed 64-row permutation, separate `mixed`
   output, final-layer mix_block=None, layer-0 without mixer, hot-expert stress (20, 36, 64
   identical rows), NaN isolation, and guard-band preservation.
2. 100% bitwise equality between experts_qwen_wide_twelve_one and experts_qwen_wide_one (FP16)
   using the opened twelve-bit weights (gate, up, down, mix_down, mix_up).
3. Raw tp1 layer-1 accuracy against FP64, 1-bit spoiled-weight sensitivity on all 5 matrices,
   and planted refusals (rows, partial mixer, invalid scales).
4. Buffer sizes verified against kernels/experts/doors.def, and every timing launch shape runs
   one check lap before timing.
"""
from __future__ import annotations

import ctypes as C
import re
import sys
import time
import traceback
from pathlib import Path

import numpy as np

KERNELS = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(KERNELS / p) for p in ("test", "links/tests", "experts/test", "round/test")]
import qwen_delta_twelve as d12  # noqa: E402
import qwen_layers_one as ql1  # noqa: E402
import qwen_moe as moe4  # noqa: E402
import qwen_moe_twelve as m12  # noqa: E402
import qwen_wide as qw  # noqa: E402
from card import Card, Kind, Room  # noqa: E402
from qwen_letters import FLOAT, HALF, HIDDEN, STREAMS, errors, mixed, rounded, same  # noqa: E402

TIME_LAYERS = (1, 2, 3, 4, 5, 6, 7, 8)
TIME_ROWS = (9, 12, 16, 24, 32, 48, 64)


def parse_door_sizes(door_name: str) -> dict[str, int]:
    """Read fixed u8 buffer byte sizes for `door_name` directly from kernels/experts/doors.def."""
    text = (KERNELS / "experts/doors.def").read_text()
    m = re.search(rf"^door {re.escape(door_name)}\b.*?(?=^door |\Z)", text, re.M | re.S)
    assert m is not None, f"door {door_name} not found in doors.def"
    out: dict[str, int] = {}
    for line in m.group(0).splitlines()[1:]:
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        mm = re.match(r"^(\w+)\s+(?:maybe\s+)?(?:in|out|inout|work)\s+u8\s+\[(\d+)\](?:\s+@\d+)?$", line)
        if mm:
            out[mm.group(1)] = int(mm.group(2))
    return out


DOOR_BYTES = parse_door_sizes("qwen_wide_twelve_one")
WIDE_WORK_BYTES = DOOR_BYTES["work"]


def encode_layer_twelve(
    card: Card,
    pack: moe4.Pack,
    layer: int,
    router_of: int | None = None,
    with_opened: bool = False,
) -> tuple[dict[str, Room], dict[str, Room], tuple[float, float, float, float, float], dict[str, Room] | None, dict[str, Room] | None]:
    """Encode layer's shared expert + next mixer into 12-bit device buffers; optionally also upload opened FP16."""
    w_fp = ql1.moe_weights_one(card, pack, layer, router_of=router_of)
    base = f"layers.{layer}.mlp.shared_expert"
    g_raw = pack.half(f"{base}.gate_proj.weight")
    u_raw = pack.half(f"{base}.up_proj.weight")
    d_raw = pack.half(f"{base}.down_proj.weight")

    g_p, g_by = m12.encode_shared_up(g_raw)
    u_p, u_by = m12.encode_shared_up(u_raw)
    d_p, d_by = m12.encode_shared_down(d_raw)
    assert g_p.nbytes == DOOR_BYTES["gate"]
    assert u_p.nbytes == DOOR_BYTES["up"]
    assert d_p.nbytes == DOOR_BYTES["down"]

    mix_np = moe4.mixer(pack, f"layers.{layer + 1}.attn_hyper_connection")
    md_p, md_by = d12.encode_qwen(mix_np["down"])
    mu_p, mu_by = d12.encode_qwen(mix_np["up"])
    assert md_p.nbytes == DOOR_BYTES["mix_down"]
    assert mu_p.nbytes == DOOR_BYTES["mix_up"]

    scales = (
        float(2.0 ** (g_by - 3)),
        float(2.0 ** (u_by - 3)),
        float(2.0 ** (d_by - 3)),
        float(2.0 ** (md_by - 3)),
        float(2.0 ** (mu_by - 3)),
    )

    # Reuse router, bypass, w13, s13, g13, w2, s2, g2 from w_fp; replace gate/up/down with 12-bit codes.
    w12 = dict(w_fp)
    w12["gate"] = Room(card, g_p)
    w12["up"] = Room(card, u_p)
    w12["down"] = Room(card, d_p)

    mix12 = {
        "norm": Room(card, mix_np["norm"]),
        "down": Room(card, md_p),
        "up": Room(card, mu_p),
        "block": Room(card, mix_np["block"]),
    }

    if not with_opened:
        for k in ("gate", "up", "down"):
            w_fp[k].free()
        return w12, mix12, scales, None, None

    w_open = dict(w_fp)
    w_open["gate"] = Room(card, m12.decode_shared_up(g_p, g_by))
    w_open["up"] = Room(card, m12.decode_shared_up(u_p, u_by))
    w_open["down"] = Room(card, m12.decode_shared_down(d_p, d_by))
    for k in ("gate", "up", "down"):
        w_fp[k].free()
    mix_open = {
        "norm": mix12["norm"],
        "down": Room(card, d12.settled_single(mix_np["down"])[0]),
        "up": Room(card, d12.settled_single(mix_np["up"])[0]),
        "block": mix12["block"],
    }
    return w12, mix12, scales, w_open, mix_open


class MoeTwelveRunner:
    """Runs experts_qwen_moe_twelve_one for 1..16 rows."""

    def __init__(self, card: Card, experts: Kind) -> None:
        self.card = card
        self.experts = experts
        self.state = Room(card, np.zeros(256, np.uint8))
        self.post = Room(card, np.zeros(ql1.POST1.itemsize, np.uint8))
        self.scores = Room(card, np.zeros((16, 3, 32, 4), FLOAT))
        self.middle = Room(card, np.zeros((129, 16, 64, 8), HALF))
        self.work = Room(card, np.zeros(352, np.uint32))
        self.mix_work = Room(card, np.zeros(ql1.WORK1.itemsize, np.uint8))

    def reset(self) -> None:
        self.state.put(np.zeros(256, np.uint8))
        self.post.put(np.zeros(ql1.POST1.itemsize, np.uint8))
        self.scores.put(np.zeros((16, 3, 32, 4), FLOAT))
        self.middle.put(np.zeros((129, 16, 64, 8), HALF))
        self.work.put(np.zeros(352, np.uint32))
        self.mix_work.put(np.zeros(ql1.WORK1.itemsize, np.uint8))

    def run(
        self,
        w: dict[str, Room],
        mix: dict[str, Room] | None,
        scale: tuple[float, float, float, float, float],
        x: np.ndarray,
        wide: np.ndarray,
        gains: np.ndarray,
        with_block: bool = True,
    ) -> dict[str, np.ndarray]:
        n = len(x)
        assert 1 <= n <= 16
        self.reset()
        r_h = Room(self.card, np.ascontiguousarray(x))
        r_w = Room(self.card, np.ascontiguousarray(wide))
        r_g = Room(self.card, np.ascontiguousarray(gains))
        mix_args = (
            {
                "mix_norm": mix["norm"],
                "mix_down": mix["down"],
                "mix_up": mix["up"],
                "mix_block": mix["block"] if with_block else 0,
            }
            if mix is not None
            else {"mix_norm": 0, "mix_down": 0, "mix_up": 0, "mix_block": 0}
        )
        self.experts.door(
            "qwen_moe_twelve_one",
            rows=n,
            scale=scale,
            state=self.state,
            post=self.post,
            hidden=r_h,
            scores=self.scores,
            middle=self.middle,
            work=self.work,
            wide=r_w,
            gains=r_g,
            mixed=0,
            mix_work=self.mix_work,
            **w,
            **mix_args,
        )()
        self.card.wait()
        assert not self.state.get().any(), "qwen_moe_twelve_one faulted"
        post_arr = self.post.get().view(ql1.POST1)[0]
        sums_raw = post_arr["pages"][0, 0]["sums"][:, :n, :].transpose(1, 0, 2).reshape(n, HIDDEN).copy()
        out = {
            "hidden": r_h.get().copy(),
            "wide": r_w.get().copy(),
            "gains": r_g.get().copy(),
            "sums_post_raw": post_arr["pages"][0, 0]["sums"][:, :n, :].copy(),
            "sums": sums_raw,
        }
        r_h.free()
        r_w.free()
        r_g.free()
        return out

    def free(self) -> None:
        for r in (self.state, self.post, self.scores, self.middle, self.work, self.mix_work):
            r.free()


class WideTwelveRunner:
    """Runs experts_qwen_wide_twelve_one (1..64 rows)."""

    def __init__(self, card: Card, experts: Kind) -> None:
        self.card = card
        self.experts = experts
        self.work = Room(card, np.full(WIDE_WORK_BYTES, 0xA5, np.uint8))

    def run(
        self,
        w: dict[str, Room],
        mix: dict[str, Room] | None,
        scale: tuple[float, float, float, float, float],
        x: np.ndarray,
        wide: np.ndarray,
        gains: np.ndarray,
        with_block: bool = True,
        out_mixed: bool = False,
        guard: bool = True,
    ) -> dict[str, np.ndarray]:
        n = len(x)
        pad = 2 if guard else 0
        sentinel_h = np.full((pad, HIDDEN), -3.25, HALF)
        sentinel_w = np.full((pad, STREAMS, HIDDEN), -7.5, FLOAT)
        sentinel_g = np.full((pad, STREAMS), -11.25, FLOAT)
        r_h = Room(self.card, np.ascontiguousarray(np.concatenate([x, sentinel_h], axis=0)))
        r_w = Room(self.card, np.ascontiguousarray(np.concatenate([wide, sentinel_w], axis=0)))
        r_g = Room(self.card, np.ascontiguousarray(np.concatenate([gains, sentinel_g], axis=0)))
        r_m = Room(self.card, np.full((n + pad, HIDDEN), -5.5, HALF)) if out_mixed else None

        mix_args = (
            {
                "mix_norm": mix["norm"],
                "mix_down": mix["down"],
                "mix_up": mix["up"],
                "mix_block": mix["block"] if with_block else 0,
            }
            if mix is not None
            else {"mix_norm": 0, "mix_down": 0, "mix_up": 0, "mix_block": 0}
        )
        self.experts.door(
            "qwen_wide_twelve_one",
            rows=n,
            scale=scale,
            hidden=r_h,
            work=self.work,
            wide=r_w,
            gains=r_g,
            mixed=r_m if r_m is not None else 0,
            **w,
            **mix_args,
        )()
        self.card.wait()
        h_all, w_all, g_all = r_h.get(), r_w.get(), r_g.get()
        if guard:
            assert same(h_all[n:], sentinel_h), "hidden guard overwritten"
            assert same(w_all[n:], sentinel_w), "wide guard overwritten"
            assert same(g_all[n:], sentinel_g), "gains guard overwritten"
        out = {"hidden": h_all[:n].copy(), "wide": w_all[:n].copy(), "gains": g_all[:n].copy()}
        if r_m is not None:
            m_all = r_m.get()
            if guard:
                assert same(m_all[n:], np.full((pad, HIDDEN), -5.5, HALF)), "mixed guard overwritten"
            out["mixed"] = m_all[:n].copy()
            r_m.free()
        r_h.free()
        r_w.free()
        r_g.free()
        return out

    def free(self) -> None:
        self.work.free()


def ref_64(
    moe12: MoeTwelveRunner,
    w: dict[str, Room],
    mix: dict[str, Room] | None,
    scale: tuple[float, float, float, float, float],
    x: np.ndarray,
    wide: np.ndarray,
    gains: np.ndarray,
    with_block: bool = True,
) -> dict[str, np.ndarray]:
    parts = [moe12.run(w, mix, scale, x[i : i + 16], wide[i : i + 16], gains[i : i + 16], with_block) for i in range(0, len(x), 16)]
    return {k: np.concatenate([p[k] for p in parts], axis=0) for k in ("hidden", "wide", "gains", "sums")}


def check(card: Card, libs_dir: Path, data: Path) -> None:
    print(f"check qwen_wide_twelve on {card.name} (doors.def sizes={DOOR_BYTES})", flush=True)
    experts = Kind(card, libs_dir, "experts")
    print("  loaded experts library", flush=True)
    pack = moe4.Pack(data / "tp1/rank0.hpk")
    x64, w64, g64 = qw.load_mixed_inputs(data, pack)
    w12, mix12, scales, w_open, mix_open = encode_layer_twelve(card, pack, 1, with_opened=True)
    assert w_open is not None and mix_open is not None
    print(f"  encoded layer 1 12-bit (scales={scales})", flush=True)

    moe12 = MoeTwelveRunner(card, experts)
    wide12 = WideTwelveRunner(card, experts)
    wide_fp = qw.WideOneRunner(card, experts)

    # 1. Bit-exact vs experts_qwen_moe_twelve_one across 1..64 rows (with mixer + block_inject).
    ref_mix = ref_64(moe12, w12, mix12, scales, x64, w64, g64, with_block=True)
    print("  ref_64 (qwen_moe_twelve_one) done", flush=True)
    for n in (1, 8, 9, 12, 16, 24, 32, 48, 64):
        got = wide12.run(w12, mix12, scales, x64[:n], w64[:n], g64[:n], with_block=True)
        for k in ("hidden", "wide", "gains"):
            if not same(got[k], ref_mix[k][:n]):
                diff = np.abs(got[k].astype(np.float32) - ref_mix[k][:n].astype(np.float32))
                print(f"  MISMATCH rows={n} field={k} max_abs={float(diff.max()):.3e} nonzero={int((diff > 0).sum())}/{diff.size}", flush=True)
                raise AssertionError(f"wide12 vs moe12 mismatch at rows={n} in {k}")
        e_cnt, tiles, max_c = qw.count_experts(pack, 1, x64[:n])
        print(f"  rows={n:2d} (E={e_cnt:3d}, tiles={tiles:3d}, max={max_c:2d}): bit-exact == qwen_moe_twelve_one", flush=True)

    # 2. Bit-exact vs experts_qwen_wide_one (FP16) with opened 12-bit weights!
    for n in (16, 64):
        got12 = wide12.run(w12, mix12, scales, x64[:n], w64[:n], g64[:n], with_block=True)
        gotfp = wide_fp.run(w_open, mix_open, x64[:n], w64[:n], g64[:n], with_block=True)
        for k in ("hidden", "wide", "gains"):
            assert same(got12[k], gotfp[k]), f"wide12 vs wide_fp(opened) mismatch at rows={n} in {k}"
    print("  rows=16, 64: bit-exact == qwen_wide_one(opened 12-bit weights)", flush=True)

    # 3. Separate `mixed` destination, mix_block=None, and layer-0 no-mixer + qwen_post_one.
    got_sep = wide12.run(w12, mix12, scales, x64[:24], w64[:24], g64[:24], with_block=True, out_mixed=True)
    assert same(got_sep["mixed"], ref_mix["hidden"][:24]), "out_mixed mismatch"
    assert same(got_sep["hidden"], x64[:24]), "hidden modified when mixed was provided"

    ref_nob = ref_64(moe12, w12, mix12, scales, x64[:32], w64[:32], g64[:32], with_block=False)
    got_nob = wide12.run(w12, mix12, scales, x64[:32], w64[:32], g64[:32], with_block=False)
    got_nob_fp = wide_fp.run(w_open, mix_open, x64[:32], w64[:32], g64[:32], with_block=False)
    for k in ("hidden", "wide", "gains"):
        assert same(got_nob[k], ref_nob[k]), f"no-block mismatch vs moe12 in {k}"
        assert same(got_nob[k], got_nob_fp[k]), f"no-block mismatch vs wide_fp(opened) in {k}"
    print("  final-layer (mix_block=None, 32 rows): bit-exact == moe12 & wide_fp(opened)", flush=True)

    ref_nomix = moe12.run(w12, None, scales, x64[:16], w64[:16], g64[:16])
    got_nomix = wide12.run(w12, None, scales, x64[:32], w64[:32], g64[:32], out_mixed=True)
    got_nomix_fp = wide_fp.run(w_open, None, x64[:32], w64[:32], g64[:32], out_mixed=True)
    assert same(got_nomix["mixed"], got_nomix_fp["mixed"]), "no-mixer mismatch vs wide_fp(opened)"
    r_sums16 = Room(card, np.ascontiguousarray(got_nomix["mixed"][:16]))
    r_post = Room(card, np.zeros(ql1.POST1.itemsize, np.uint8))
    experts.door("qwen_post_one", rows=16, sums=r_sums16, post=r_post)()
    card.wait()
    post_got = r_post.get().view(ql1.POST1)[0]["pages"][0, 0]["sums"][:, :16, :]
    assert same(post_got, ref_nomix["sums_post_raw"]), "qwen_post_one PostT<1> mismatch vs moe12"
    r_sums16.free()
    r_post.free()
    print("  layer-0 (no mixer + qwen_post_one, 16/32 rows): bit-exact == moe12 & wide_fp(opened)", flush=True)

    # 4. Reversed 64-row permutation + hot-expert stress (20, 36, 64 identical rows).
    perm = np.arange(63, -1, -1)
    got_rev = wide12.run(w12, mix12, scales, x64[perm], w64[perm], g64[perm], with_block=True)
    for k in ("hidden", "wide", "gains"):
        assert same(got_rev[k], ref_mix[k][perm]), f"permutation mismatch in {k}"
    ref_one = moe12.run(w12, mix12, scales, x64[:1], w64[:1], g64[:1], with_block=True)
    for hot_n in (20, 36, 64):
        got_h = wide12.run(
            w12,
            mix12,
            scales,
            np.repeat(x64[:1], hot_n, axis=0),
            np.repeat(w64[:1], hot_n, axis=0),
            np.repeat(g64[:1], hot_n, axis=0),
            with_block=True,
        )
        for k in ("hidden", "wide", "gains"):
            assert same(got_h[k], np.repeat(ref_one[k], hot_n, axis=0)), f"hot_n={hot_n} mismatch in {k}"
    print("  permutation (64r) + hot-expert stress (20, 36, 64 identical rows): bit-exact", flush=True)

    # 5. NaN isolation.
    x_nan = x64[:24].copy()
    x_nan[17, 42] = np.float16(np.nan)
    got_nan = wide12.run(w12, mix12, scales, x_nan, w64[:24], g64[:24], with_block=True)
    assert not np.isfinite(got_nan["hidden"][17]).all(), "NaN row should be non-finite"
    for r in range(24):
        if r != 17:
            for k in ("hidden", "wide", "gains"):
                assert same(got_nan[k][r], ref_mix[k][r]), f"NaN corrupted row {r} ({k})"
    print("  NaN isolation (row 17): other 23 rows bit-exact", flush=True)

    # 6. FP64 accuracy check on raw tp1 layer-1 weights.
    mix_np = moe4.mixer(pack, "layers.2.attn_hyper_connection")
    exact_sum = ql1.moe_expected_one(pack, 1, x64[:16])
    want_fp64 = mixed(w64[:16], g64[:16], exact_sum, mix_np)
    err_h = errors(ref_mix["hidden"][:16], want_fp64["hidden"])
    assert err_h[0] <= rounded(want_fp64["hidden"]) * 4.0, f"FP64 error too large: {err_h}"
    print(f"  FP64 check (16 mixed rows, raw tp1 12b): hidden rel_err={err_h[0]:.3e} (max={err_h[1]:.3e})", flush=True)

    # 7. Spoiled 1-bit flip in each of gate, up, down, mix_down, mix_up must change output.
    base16 = wide12.run(w12, mix12, scales, x64[:16], w64[:16], g64[:16], with_block=True)
    for label, target in (
        ("gate", w12["gate"]),
        ("up", w12["up"]),
        ("down", w12["down"]),
        ("mix_down", mix12["down"]),
        ("mix_up", mix12["up"]),
    ):
        orig = target.get().copy()
        spoiled = orig.copy()
        spoiled.view(np.uint8).ravel()[12345] ^= np.uint8(0x80)
        target.put(spoiled)
        got_s = wide12.run(w12, mix12, scales, x64[:16], w64[:16], g64[:16], with_block=True)
        target.put(orig)
        assert not same(got_s["hidden"], base16["hidden"]), f"1-bit flip in {label} did not change hidden!"
    print("  spoiled 1-bit sensitivity (gate, up, down, mix_down, mix_up): all detected", flush=True)

    # 8. Planted refusals: rows, partial mixer, invalid scales (with & without mixer).
    def call_raw(patch: dict[str, object]) -> int:
        base_d = dict(
            rows=16,
            scale=scales,
            hidden=w12["router"],
            work=wide12.work,
            wide=w12["router"],
            gains=w12["router"],
            mixed=0,
            mix_norm=mix12["norm"],
            mix_down=mix12["down"],
            mix_up=mix12["up"],
            mix_block=mix12["block"],
            **w12,
        )
        base_d.update(patch)
        form = experts.forms["experts_qwen_wide_twelve_one"]()
        for f, _ in form._fields_:
            v = base_d[f]
            if f == "scale":
                for idx_s in range(5):
                    form.scale[idx_s] = float(v[idx_s])
            else:
                setattr(form, f, v.at if isinstance(v, Room) else v)
        fn = experts.lib.experts_qwen_wide_twelve_one
        fn.argtypes = [C.c_void_p, C.c_void_p]
        return int(fn(C.byref(form), card.queue))

    for bad_name, patch in (
        ("rows=0", {"rows": 0}),
        ("rows=65", {"rows": 65}),
        ("partial_mixer", {"mix_up": 0}),
        ("scale0=0", {"scale": (0.0, 1.0, 1.0, 1.0, 1.0)}),
        ("scale2=-1", {"scale": (1.0, 1.0, -1.0, 1.0, 1.0)}),
        ("scale4=nan", {"scale": (1.0, 1.0, 1.0, 1.0, float("nan"))}),
        ("scale3=inf", {"scale": (1.0, 1.0, 1.0, float("inf"), 1.0)}),
        ("nomix_scale1=0", {"mix_norm": 0, "mix_down": 0, "mix_up": 0, "mix_block": 0, "scale": (1.0, 0.0, 1.0, 1.0, 1.0)}),
    ):
        assert call_raw(patch) != 0, f"expected refusal for {bad_name}"
    print("  planted refusals (rows, partial_mixer, invalid scales): all rejected", flush=True)

    # 9. One check lap of the exact timing launch wiring (rows=16 and rows=64 with separate r_x_in/r_h_out).
    r_x_in = Room(card, np.ascontiguousarray(x64))
    r_h_out = Room(card, np.zeros_like(x64))
    r_w_out = Room(card, np.ascontiguousarray(w64))
    r_g_out = Room(card, np.ascontiguousarray(g64))
    for n in (16, 64):
        r_w_out.put(w64)
        r_g_out.put(g64)
        r_h_out.put(np.zeros_like(x64))
        experts.door(
            "qwen_wide_twelve_one",
            rows=n,
            scale=scales,
            hidden=r_x_in,
            work=wide12.work,
            wide=r_w_out,
            gains=r_g_out,
            mixed=r_h_out,
            mix_norm=mix12["norm"],
            mix_down=mix12["down"],
            mix_up=mix12["up"],
            mix_block=mix12["block"],
            **w12,
        )()
        card.wait()
        assert same(r_h_out.get()[:n], ref_mix["hidden"][:n]), f"timing-launch check lap mismatch at rows={n}"
        assert same(r_w_out.get()[:n], ref_mix["wide"][:n]), f"timing-launch wide mismatch at rows={n}"
        assert same(r_g_out.get()[:n], ref_mix["gains"][:n]), f"timing-launch gains mismatch at rows={n}"
    for r in (r_x_in, r_h_out, r_w_out, r_g_out):
        r.free()
    print("  timing-launch wiring check lap (rows=16, 64): bit-exact", flush=True)

    moe12.free()
    wide12.free()
    wide_fp.free()
    for d_rooms in (w12, mix12):
        for r in d_rooms.values():
            r.free()
    for k in ("gate", "up", "down"):
        w_open[k].free()
    for k in ("down", "up"):
        mix_open[k].free()
    # Run one check lap of the entire timing half (all 7 row counts + uniform 64r + nomix 16/64r) on 3090 before V100!
    bench(card, libs_dir, data, check_only=True)
    print("PASS qwen_wide_twelve check", flush=True)


def bench(card: Card, libs_dir: Path, data: Path, check_only: bool = False) -> None:
    if not check_only:
        print(f"time qwen_wide_twelve on {card.name} ({len(TIME_LAYERS)} cold layers, router_of=1, mixed capture-129 + hf.npz)", flush=True)
    else:
        print(f"  check-lap of timing half ({len(TIME_LAYERS)} layers, all row counts + unif64 + nomix)...", flush=True)
    experts = Kind(card, libs_dir, "experts")
    pack = moe4.Pack(data / "tp1/rank0.hpk")
    x64, w64, g64 = qw.load_mixed_inputs(data, pack)

    layer_w12, layer_m12, layer_sc = [], [], []
    for l in TIME_LAYERS:
        w12, m12_r, sc, _, _ = encode_layer_twelve(card, pack, l, router_of=1, with_opened=False)
        layer_w12.append(w12)
        layer_m12.append(m12_r)
        layer_sc.append(sc)
    n_layers = len(TIME_LAYERS)

    state = Room(card, np.zeros(256, np.uint8))
    post = Room(card, np.zeros(ql1.POST1.itemsize, np.uint8))
    scores = Room(card, np.zeros((16, 3, 32, 4), FLOAT))
    middle = Room(card, np.zeros((129, 16, 64, 8), HALF))
    m_work = Room(card, np.zeros(352, np.uint32))
    mix_work = Room(card, np.zeros(ql1.WORK1.itemsize, np.uint8))
    w_work = Room(card, np.zeros(WIDE_WORK_BYTES, np.uint8))

    r_x_in = Room(card, np.ascontiguousarray(x64))
    r_h_out = Room(card, np.zeros_like(x64))
    r_w_out = Room(card, np.zeros_like(w64))
    r_g_out = Room(card, np.zeros_like(g64))

    graphs: list[tuple[int, int, int, int, object, object]] = []
    for n in TIME_ROWS:
        e_cnt, tiles, max_c = qw.count_experts(pack, 1, x64[:n])
        old_steps = []
        new_steps = []
        for lw, lm, sc in zip(layer_w12, layer_m12, layer_sc):
            for off in range(0, n, 16):
                cn = min(16, n - off)
                old_steps.append(
                    experts.door(
                        "qwen_moe_twelve_one",
                        rows=cn,
                        scale=sc,
                        state=state,
                        post=post,
                        hidden=r_x_in.at + off * HIDDEN * 2,
                        scores=scores,
                        middle=middle,
                        work=m_work,
                        wide=r_w_out.at + off * STREAMS * HIDDEN * 4,
                        gains=r_g_out.at + off * STREAMS * 4,
                        mixed=r_h_out.at + off * HIDDEN * 2,
                        mix_norm=lm["norm"],
                        mix_down=lm["down"],
                        mix_up=lm["up"],
                        mix_block=lm["block"],
                        mix_work=mix_work,
                        **lw,
                    )
                )
            new_steps.append(
                experts.door(
                    "qwen_wide_twelve_one",
                    rows=n,
                    scale=sc,
                    hidden=r_x_in,
                    work=w_work,
                    wide=r_w_out,
                    gains=r_g_out,
                    mixed=r_h_out,
                    mix_norm=lm["norm"],
                    mix_down=lm["down"],
                    mix_up=lm["up"],
                    mix_block=lm["block"],
                    **lw,
                )
            )
        # Check-mode lap: verify old_steps and new_steps produce bit-identical outputs on layer 0..7!
        go_old = moe4.record(card, old_steps)
        go_new = moe4.record(card, new_steps)
        r_w_out.put(w64); r_g_out.put(g64); r_h_out.put(np.zeros_like(x64)); card.wait()
        go_old(); card.wait()
        assert not state.get().any(), f"qwen_moe_twelve_one faulted in check lap at rows={n}"
        h_old, w_old, g_old = r_h_out.get()[:n].copy(), r_w_out.get()[:n].copy(), r_g_out.get()[:n].copy()
        r_w_out.put(w64); r_g_out.put(g64); r_h_out.put(np.zeros_like(x64)); card.wait()
        go_new(); card.wait()
        assert same(r_h_out.get()[:n], h_old), f"check lap hidden mismatch at rows={n}"
        assert same(r_w_out.get()[:n], w_old), f"check lap wide mismatch at rows={n}"
        assert same(r_g_out.get()[:n], g_old), f"check lap gains mismatch at rows={n}"
        graphs.append((n, e_cnt, tiles, max_c, go_old, go_new))
    print("  check lap: all 7 row counts bit-exact across 8 layers", flush=True)

    laps = 13
    old_t = np.zeros((laps, len(graphs)))
    new_t = np.zeros((laps, len(graphs)))
    if not check_only:
        for lap in range(laps):
            for idx, (_, _, _, _, go_old, go_new) in enumerate(graphs):
                order = ((0, go_old, old_t), (1, go_new, new_t)) if lap % 2 == 0 else ((1, go_new, new_t), (0, go_old, old_t))
                for _, go, dst in order:
                    r_w_out.put(w64)
                    r_g_out.put(g64)
                    card.wait()
                    time.sleep(0.005)
                    dst[lap, idx] = card.microseconds(go, 1) / n_layers

        assert not state.get().any(), "qwen_moe_twelve_one faulted during timing"

        # Dense bytes per layer with 12-bit shared + mixer:
        # router 1.049 + bypass 0.004 + shared(gate+up+down 12b) 4.719 + mix_norm 0.016 + mix_block 0.066 + mix_down+up(12b) 6.291 = 12.145 MB
        print(f"\n{'rows':>4} {'E':>3} {'tiles':>5} {'max':>3} | {'old12 us/L':>10} {'wide12 us/L':>11} {'diff':>9} {'speedup':>8} | {'40L old':>8} {'40L wide':>8} | {'floor868':>8} {'wins':>5}")
        print("-" * 112)
        for idx, (n, e_cnt, tiles, max_c, _, _) in enumerate(graphs):
            o = old_t[1:, idx]
            w_ = new_t[1:, idx]
            om, wm = float(np.median(o)), float(np.median(w_))
            diffs = w_ - o
            wins = int((w_ < o).sum())
            mb = e_cnt * 1.769472 + 12.145 + 0.065536 * n
            fl868 = mb / 0.868
            print(
                f"{n:4d} {e_cnt:3d} {tiles:5d} {max_c:3d} | {om:10.2f} {wm:11.2f} {wm - om:+9.2f} {om / wm:7.2f}x | "
                f"{om * 40 / 1000:7.2f}m {wm * 40 / 1000:7.2f}m | {fl868:7.1f}u {wins:2d}/12"
                f"  (lap diff {diffs.min():+.1f}..{diffs.max():+.1f})",
                flush=True,
            )

    # Uniform 64-row test (high E ~ 177).
    rng = np.random.default_rng(123)
    x_unif = rng.standard_normal((64, HIDDEN)).astype(HALF)
    e_u, t_u, mc_u = qw.count_experts(pack, 1, x_unif)
    r_xu = Room(card, np.ascontiguousarray(x_unif))
    old_u, new_u = [], []
    for lw, lm, sc in zip(layer_w12, layer_m12, layer_sc):
        for off in range(0, 64, 16):
            old_u.append(
                experts.door(
                    "qwen_moe_twelve_one",
                    rows=16,
                    scale=sc,
                    state=state,
                    post=post,
                    hidden=r_xu.at + off * HIDDEN * 2,
                    scores=scores,
                    middle=middle,
                    work=m_work,
                    wide=r_w_out.at + off * STREAMS * HIDDEN * 4,
                    gains=r_g_out.at + off * STREAMS * 4,
                    mixed=r_h_out.at + off * HIDDEN * 2,
                    mix_norm=lm["norm"],
                    mix_down=lm["down"],
                    mix_up=lm["up"],
                    mix_block=lm["block"],
                    mix_work=mix_work,
                    **lw,
                )
            )
        new_u.append(
            experts.door(
                "qwen_wide_twelve_one",
                rows=64,
                scale=sc,
                hidden=r_xu,
                work=w_work,
                wide=r_w_out,
                gains=r_g_out,
                mixed=r_h_out,
                mix_norm=lm["norm"],
                mix_down=lm["down"],
                mix_up=lm["up"],
                mix_block=lm["block"],
                **lw,
            )
        )
    go_ou, go_nu = moe4.record(card, old_u), moe4.record(card, new_u)
    # Check lap on uniform 64 rows too.
    r_w_out.put(w64); r_g_out.put(g64); r_h_out.put(np.zeros_like(x64)); card.wait(); go_ou(); card.wait()
    hu_old = r_h_out.get().copy()
    r_w_out.put(w64); r_g_out.put(g64); r_h_out.put(np.zeros_like(x64)); card.wait(); go_nu(); card.wait()
    assert same(r_h_out.get(), hu_old), "uniform 64r check lap mismatch"

    if not check_only:
        ou_t, nu_t = [], []
        for lap in range(laps):
            r_w_out.put(w64); r_g_out.put(g64); card.wait(); time.sleep(0.005)
            t0 = card.microseconds(go_ou, 1) / n_layers
            r_w_out.put(w64); r_g_out.put(g64); card.wait(); time.sleep(0.005)
            t1 = card.microseconds(go_nu, 1) / n_layers
            if lap > 0:
                ou_t.append(t0); nu_t.append(t1)
        om, wm = float(np.median(ou_t)), float(np.median(nu_t))
        fl868 = (e_u * 1.769472 + 12.145 + 0.065536 * 64) / 0.868
        print(f"unif E={e_u:3d} tiles={t_u:3d} max={mc_u:2d} | {om:10.2f} {wm:11.2f} {wm - om:+9.2f} {om / wm:7.2f}x | {om*40/1000:7.2f}m {wm*40/1000:7.2f}m | {fl868:7.1f}u", flush=True)

    # Breakdown: experts-only vs wide+mix at rows=16 and rows=64.
    for n in (16, 64):
        nomix_steps = [
            experts.door(
                "qwen_wide_twelve_one",
                rows=n,
                scale=sc,
                hidden=r_x_in,
                work=w_work,
                wide=r_w_out,
                gains=r_g_out,
                mixed=r_h_out,
                mix_norm=0,
                mix_down=0,
                mix_up=0,
                mix_block=0,
                **lw,
            )
            for lw, sc in zip(layer_w12, layer_sc)
        ]
        go_nm = moe4.record(card, nomix_steps)
        go_nm(); card.wait()
        if not check_only:
            nm_t = []
            for lap in range(9):
                card.wait(); time.sleep(0.005)
                t0 = card.microseconds(go_nm, 1) / n_layers
                if lap > 0:
                    nm_t.append(t0)
            nm_med = float(np.median(nm_t))
            full_med = float(np.median(new_t[1:, TIME_ROWS.index(n)]))
            print(f"  breakdown rows={n:2d}: experts12-only={nm_med:7.2f} us/L, wide12+mix={full_med:7.2f} us/L, mixer12={full_med - nm_med:+6.2f} us/L", flush=True)
    if check_only:
        print("  check lap: unif64 and nomix 16/64r passed", flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    do_time = "--times" in args
    pos = [a for a in args if a != "--times"]
    libs_dir, data_dir = Path(pos[0]), Path(pos[1])
    card = Card(0)
    try:
        if do_time:
            bench(card, libs_dir, data_dir)
        else:
            check(card, libs_dir, data_dir)
    except BaseException as exc:
        print(f"EXCEPTION {type(exc).__name__}: {exc}", flush=True)
        traceback.print_exc(file=sys.stdout)
        sys.stdout.flush()
        sys.exit(1)
