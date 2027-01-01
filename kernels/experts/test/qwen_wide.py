# SPDX-License-Identifier: Apache-2.0
"""qwen_wide.py LIBS DATA [--times]: verify and benchmark experts_qwen_wide_one & experts_qwen_post_one.

Check mode (RTX 3090):
  python3 kernels/experts/test/qwen_wide.py build/NAME/ptx data
Time mode (V100):
  python3 kernels/experts/test/qwen_wide.py build/NAME/sm --times data

Verifies 100% bitwise equality of experts_qwen_wide_one against experts_qwen_moe_one across
1..64 rows of mixed real texts (capture-129 + hf.npz), extreme hot-expert cases (36 and 64
identical rows), permuted row orders, layer-0 no-mixer + experts_qwen_post_one, final-layer
no-block-inject mixer, NaN propagation, FP64 accuracy bounds, guard-band isolation, and
refused invalid arguments.
--times compares experts_qwen_wide_one against ceil(rows/16) launches of experts_qwen_moe_one
by alternating laps over 8 cold layers of tp1 at 9, 12, 16, 24, 32, 48, and 64 rows."""
from __future__ import annotations

import ctypes as C
import sys
import time
from pathlib import Path

import numpy as np

KERNELS = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(KERNELS / p) for p in ("test", "links/tests", "experts/test", "round/test")]
import qwen_layers_one as ql1  # noqa: E402
import qwen_moe as moe4  # noqa: E402
from card import Card, Kind, Room  # noqa: E402
from qwen_letters import FLOAT, HALF, HIDDEN, STREAMS, errors, mixed, rounded, same  # noqa: E402

WIDE_WORK_BYTES = 5015552
TIME_LAYERS = (1, 2, 3, 4, 5, 6, 7, 8)
TIME_ROWS = (9, 12, 16, 24, 32, 48, 64)


def mix_wide_cpu(pack: moe4.Pack, wide: np.ndarray, prefix: str) -> np.ndarray:
    """Compute hidden states from 4-stream wide states via layer's hyper-connection mixer."""
    w = wide.astype(np.float32).reshape(-1, 4, HIDDEN)
    norm = pack.half(f"{prefix}.hc_norm.weight").reshape(4, HIDDEN).astype(np.float32)
    down = pack.half(f"{prefix}.input_mix_weight_down.weight").astype(np.float32)
    up = pack.half(f"{prefix}.input_mix_weight_up.weight").astype(np.float32)
    rms = 1.0 / np.sqrt(np.mean(w * w, axis=2, keepdims=True) + 1e-6)
    wn = (w * rms * (1.0 + norm[None, :, :])).reshape(-1, 4 * HIDDEN)
    inner = 0.25 * (wn @ down.T)
    inner = inner / (1.0 + np.exp(-inner))
    gate = 1.0 / (1.0 + np.exp(-(inner @ up.T)))
    out = 0.25 * (wn * gate).reshape(-1, 4, HIDDEN).sum(axis=1)
    return out.astype(HALF)


def load_mixed_inputs(data: Path, pack: moe4.Pack) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build 64 rows from two different captured texts (capture-129 and hf.npz) side by side."""
    cap_x = np.fromfile(data / "capture-129/experts_route.hidden.in", HALF).reshape(-1, HIDDEN)
    cap_w = np.fromfile(data / "capture-129/state_inject.wide.in", FLOAT).reshape(-1, STREAMS, HIDDEN)
    cap_g = np.fromfile(data / "capture-129/state_inject.gains.in", FLOAT).reshape(-1, STREAMS)

    hf = np.load(data / "hf.npz")["rows"]  # (6, 162, 8192)
    hf_w = hf[1].astype(FLOAT).reshape(-1, STREAMS, HIDDEN)
    hf_x = mix_wide_cpu(pack, hf[1], "layers.1.mlp_hyper_connection")
    # Distinct gains for hf rows derived from cap_g patterns
    hf_g = np.tile(cap_g[:16], (11, 1))[: len(hf_x)].copy()

    # Interleave 8 chats of 8 rows: 4 from capture-129 (spread) and 4 from hf.npz (spread).
    cap_starts = (0, 32, 64, 96)
    hf_starts = (0, 40, 80, 120)
    xs, ws, gs = [], [], []
    for cs, hs in zip(cap_starts, hf_starts):
        xs.append(cap_x[cs : cs + 8])
        ws.append(cap_w[cs : cs + 8])
        gs.append(cap_g[cs : cs + 8])
        xs.append(hf_x[hs : hs + 8])
        ws.append(hf_w[hs : hs + 8])
        gs.append(hf_g[hs : hs + 8])
    return (
        np.ascontiguousarray(np.concatenate(xs, axis=0)),
        np.ascontiguousarray(np.concatenate(ws, axis=0)),
        np.ascontiguousarray(np.concatenate(gs, axis=0)),
    )


def count_experts(pack: moe4.Pack, layer: int, x: np.ndarray) -> tuple[int, int, int]:
    r = pack.half(f"layers.{layer}.mlp.gate.weight").astype(np.float32)
    s = x.astype(np.float32) @ r.T
    ids = np.argsort(-s, axis=1, kind="stable")[:, :8]
    _, cnts = np.unique(ids, return_counts=True)
    return len(cnts), int(((cnts + 7) // 8).sum()), int(cnts.max())


class MoeOneRunner:
    """Runs experts_qwen_moe_one for 1..16 rows."""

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
            "qwen_moe_one",
            rows=n,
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
        assert not self.state.get().any(), "qwen_moe_one faulted"
        post_arr = self.post.get().view(ql1.POST1)[0]
        # Extract sums from page 0 (when mix is None, page is not turned)
        sums_raw = post_arr["pages"][0, 0]["sums"][:, :n, :]  # (64, n, 32)
        sums_raw = sums_raw.transpose(1, 0, 2).reshape(n, HIDDEN).copy()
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


class WideOneRunner:
    """Runs experts_qwen_wide_one (1..64 rows) and experts_qwen_post_one (1..16 rows)."""

    def __init__(self, card: Card, experts: Kind) -> None:
        self.card = card
        self.experts = experts
        # Fill scratch with nonzero pattern to prove zero dependency on initial scratch contents.
        self.work = Room(card, np.full(WIDE_WORK_BYTES, 0xA5, np.uint8))

    def run(
        self,
        w: dict[str, Room],
        mix: dict[str, Room] | None,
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
            "qwen_wide_one",
            rows=n,
            hidden=r_h,
            work=self.work,
            wide=r_w,
            gains=r_g,
            mixed=r_m if r_m is not None else 0,
            **w,
            **mix_args,
        )()
        self.card.wait()
        h_all = r_h.get()
        w_all = r_w.get()
        g_all = r_g.get()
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


def ref_64(moe_one: MoeOneRunner, w: dict[str, Room], mix: dict[str, Room] | None, x: np.ndarray, wide: np.ndarray, gains: np.ndarray, with_block: bool = True) -> dict[str, np.ndarray]:
    """Reference for any row count by chunking into 16-row experts_qwen_moe_one calls."""
    parts = [moe_one.run(w, mix, x[i : i + 16], wide[i : i + 16], gains[i : i + 16], with_block) for i in range(0, len(x), 16)]
    return {k: np.concatenate([p[k] for p in parts], axis=0) for k in ("hidden", "wide", "gains", "sums")}


def check(card: Card, libs_dir: Path, data: Path) -> None:
    print(f"check on {card.name}", flush=True)
    experts = Kind(card, libs_dir, "experts")
    pack = moe4.Pack(data / "tp1/rank0.hpk")
    x64, w64, g64 = load_mixed_inputs(data, pack)
    w = ql1.moe_weights_one(card, pack, 1)
    mix_np = moe4.mixer(pack, "layers.2.attn_hyper_connection")
    mix = {k: Room(card, v) for k, v in mix_np.items()}

    moe_one = MoeOneRunner(card, experts)
    wide_one = WideOneRunner(card, experts)

    # 1. Exact bitwise match vs experts_qwen_moe_one (with mixer + block_inject) across 1..64 rows.
    ref_mix = ref_64(moe_one, w, mix, x64, w64, g64, with_block=True)
    for n in (1, 8, 9, 12, 16, 24, 32, 48, 64):
        got = wide_one.run(w, mix, x64[:n], w64[:n], g64[:n], with_block=True)
        for k in ("hidden", "wide", "gains"):
            assert same(got[k], ref_mix[k][:n]), f"with-mixer mismatch at rows={n} in {k}"
        e_cnt, tiles, max_c = count_experts(pack, 1, x64[:n])
        print(f"  rows={n:2d} (E={e_cnt:3d}, tiles={tiles:3d}, max={max_c:2d}): bit-exact == qwen_moe_one (hidden, wide, gains)", flush=True)

    # 2. Check separate `mixed` output destination (hidden must stay unmodified when mixed != None).
    got_sep = wide_one.run(w, mix, x64[:24], w64[:24], g64[:24], with_block=True, out_mixed=True)
    assert same(got_sep["mixed"], ref_mix["hidden"][:24]), "out_mixed mismatch"
    assert same(got_sep["hidden"], x64[:24]), "hidden modified when mixed was provided"

    # 3. Final layer (mix_block = None) bit-exact check.
    ref_nob = ref_64(moe_one, w, mix, x64[:32], w64[:32], g64[:32], with_block=False)
    got_nob = wide_one.run(w, mix, x64[:32], w64[:32], g64[:32], with_block=False)
    for k in ("hidden", "wide", "gains"):
        assert same(got_nob[k], ref_nob[k]), f"no-block-inject mismatch in {k}"
    print("  final-layer (mix_block=None, 32 rows): bit-exact == qwen_moe_one", flush=True)

    # 4. Layer 0 (no mixer: mix_down = None) + experts_qwen_post_one bit-exact check.
    ref_nomix = moe_one.run(w, None, x64[:16], w64[:16], g64[:16])
    got_nomix = wide_one.run(w, None, x64[:32], w64[:32], g64[:32], out_mixed=True)
    # Test experts_qwen_post_one on first 16 rows -> PostT<1> must match qwen_moe_one's PostT<1> bit-for-bit!
    r_sums16 = Room(card, np.ascontiguousarray(got_nomix["mixed"][:16]))
    r_post = Room(card, np.zeros(ql1.POST1.itemsize, np.uint8))
    experts.door("qwen_post_one", rows=16, sums=r_sums16, post=r_post)()
    card.wait()
    post_got = r_post.get().view(ql1.POST1)[0]["pages"][0, 0]["sums"][:, :16, :]
    assert same(post_got, ref_nomix["sums_post_raw"]), "qwen_post_one PostT<1> sums mismatch vs qwen_moe_one"
    r_sums16.free()
    r_post.free()
    print("  layer-0 (no mixer + qwen_post_one, 16/32 rows): bit-exact == qwen_moe_one", flush=True)

    # 5. Row permutation invariance (reversed 64 rows must produce exact same per-row bits).
    perm = np.arange(63, -1, -1)
    got_rev = wide_one.run(w, mix, x64[perm], w64[perm], g64[perm], with_block=True)
    for k in ("hidden", "wide", "gains"):
        assert same(got_rev[k], ref_mix[k][perm]), f"permutation invariance failed in {k}"
    print("  reversed 64-row permutation: bit-exact", flush=True)

    # 6. Extreme multi-tile stress tests: 20, 36, and 64 IDENTICAL rows (all 8 experts get 20/36/64 rows -> 3/5/8 tiles!).
    ref_one = moe_one.run(w, mix, x64[:1], w64[:1], g64[:1], with_block=True)
    for hot_n in (20, 36, 64):
        xh = np.repeat(x64[:1], hot_n, axis=0)
        wh = np.repeat(w64[:1], hot_n, axis=0)
        gh = np.repeat(g64[:1], hot_n, axis=0)
        got_h = wide_one.run(w, mix, xh, wh, gh, with_block=True)
        for k in ("hidden", "wide", "gains"):
            want_h = np.repeat(ref_one[k], hot_n, axis=0)
            assert same(got_h[k], want_h), f"hot-expert identical rows={hot_n} failed in {k}"
    print("  hot-expert stress (20, 36, 64 identical rows -> 3, 5, 8 tiles/expert): bit-exact", flush=True)

    # 7. NaN propagation check (row 17 has NaN -> row 17 matches qwen_moe_one, other rows untouched!).
    x_nan = x64[:24].copy()
    x_nan[17, 42] = np.float16(np.nan)
    ref_nan17 = moe_one.run(w, mix, x_nan[17:18], w64[17:18], g64[17:18], with_block=True)
    got_nan = wide_one.run(w, mix, x_nan, w64[:24], g64[:24], with_block=True)
    for r in range(24):
        if r == 17:
            assert not np.isfinite(got_nan["hidden"][r]).all(), "NaN row should produce non-finite output"
            assert not np.isfinite(ref_nan17["hidden"][0]).all(), "reference NaN check"
        else:
            for k in ("hidden", "wide", "gains"):
                assert same(got_nan[k][r], ref_mix[k][r]), f"NaN in row 17 corrupted row {r} ({k})"
    print("  NaN isolation (row 17 NaN): other 23 rows bit-exact, row 17 non-finite", flush=True)

    # 8. External FP64 accuracy check on 16 mixed rows.
    exact_sum = ql1.moe_expected_one(pack, 1, x64[:16])
    want_fp64 = mixed(w64[:16], g64[:16], exact_sum, mix_np)
    err_h = errors(ref_mix["hidden"][:16], want_fp64["hidden"])
    assert err_h[0] <= rounded(want_fp64["hidden"]), f"FP64 error too large: {err_h}"
    print(f"  FP64 check (16 mixed rows): hidden rel_err={err_h[0]:.3e} (max={err_h[1]:.3e})", flush=True)

    # 9. Planted fault / refusal checks.
    bad_args = dict(rows=0, hidden=w["router"], work=wide_one.work, wide=w["router"], gains=w["router"], mixed=0,
                    mix_norm=0, mix_down=0, mix_up=0, mix_block=0, **w)
    for bad_name, patch in (("rows=0", {"rows": 0}), ("rows=65", {"rows": 65}), ("partial_mixer", {"rows": 16, "mix_norm": mix["norm"]})):
        d = {**bad_args, **patch}
        form = experts.forms["experts_qwen_wide_one"]()
        for f, _ in form._fields_:
            v = d[f]
            setattr(form, f, v.at if isinstance(v, Room) else v)
        fn = experts.lib.experts_qwen_wide_one
        fn.argtypes = [C.c_void_p, C.c_void_p]
        rc = fn(C.byref(form), card.queue)
        assert rc != 0, f"expected refusal for {bad_name}"
    print("  planted refusals (rows=0, rows=65, partial_mixer): all rejected", flush=True)

    moe_one.free()
    wide_one.free()
    for d_rooms in (w, mix):
        for r in d_rooms.values():
            r.free()
    print("PASS qwen_wide check", flush=True)


def bench(card: Card, libs_dir: Path, data: Path) -> None:
    print(f"time on {card.name} ({len(TIME_LAYERS)} cold layers, router_of=1, mixed capture-129 + hf.npz)", flush=True)
    experts = Kind(card, libs_dir, "experts")
    pack = moe4.Pack(data / "tp1/rank0.hpk")
    x64, w64, g64 = load_mixed_inputs(data, pack)

    layer_w = [ql1.moe_weights_one(card, pack, l, router_of=1) for l in TIME_LAYERS]
    layer_m = [{k: Room(card, v) for k, v in moe4.mixer(pack, f"layers.{l + 1}.attn_hyper_connection").items()} for l in TIME_LAYERS]
    n_layers = len(TIME_LAYERS)

    # Persistent buffers for timed graphs.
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

    # Build recorded graphs for old (ceil(M/16) x qwen_moe_one) and new (1 x qwen_wide_one) at each M.
    # Use r_x_in as read-only input (`mixed=r_h_out`) so every cold layer sees the exact same mixed-text rows!
    graphs: list[tuple[int, int, int, int, object, object]] = []
    for n in TIME_ROWS:
        e_cnt, tiles, max_c = count_experts(pack, 1, x64[:n])
        old_steps = []
        new_steps = []
        for lw, lm in zip(layer_w, layer_m):
            for off in range(0, n, 16):
                cn = min(16, n - off)
                old_steps.append(
                    experts.door(
                        "qwen_moe_one",
                        rows=cn,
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
                    "qwen_wide_one",
                    rows=n,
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
        graphs.append((n, e_cnt, tiles, max_c, moe4.record(card, old_steps), moe4.record(card, new_steps)))

    laps = 13  # 1 warmup + 12 measured alternating laps
    old_t = np.zeros((laps, len(graphs)))
    new_t = np.zeros((laps, len(graphs)))

    for lap in range(laps):
        for idx, (n, e_cnt, tiles, max_c, go_old, go_new) in enumerate(graphs):
            order = ((0, go_old, old_t), (1, go_new, new_t)) if lap % 2 == 0 else ((1, go_new, new_t), (0, go_old, old_t))
            for _, go, dst in order:
                r_w_out.put(w64)
                r_g_out.put(g64)
                card.wait()
                time.sleep(0.005)
                dst[lap, idx] = card.microseconds(go, 1) / n_layers

    assert not state.get().any(), "qwen_moe_one faulted during timing"

    print(f"\n{'rows':>4} {'E':>3} {'tiles':>5} {'max':>3} | {'old us/L':>9} {'wide us/L':>9} {'diff':>9} {'speedup':>8} | {'40L old':>8} {'40L wide':>8} | {'floor868':>8} {'wins':>5}")
    print("-" * 108)
    for idx, (n, e_cnt, tiles, max_c, _, _) in enumerate(graphs):
        o = old_t[1:, idx]
        w_ = new_t[1:, idx]
        om, wm = float(np.median(o)), float(np.median(w_))
        diffs = w_ - o
        wins = int((w_ < o).sum())
        mb = e_cnt * 1.769472 + 15.815 + 0.065536 * n
        fl868 = mb / 0.868
        print(
            f"{n:4d} {e_cnt:3d} {tiles:5d} {max_c:3d} | {om:9.2f} {wm:9.2f} {wm - om:+9.2f} {om / wm:7.2f}x | "
            f"{om * 40 / 1000:7.2f}m {wm * 40 / 1000:7.2f}m | {fl868:7.1f}u {wins:2d}/12"
            f"  (lap diff {diffs.min():+.1f}..{diffs.max():+.1f})",
            flush=True,
        )

    # Also time a high-E case at 64 rows using each layer's OWN router (different routing per layer)
    # and a uniform-like random hidden input at 64 rows (E ~ 222).
    rng = np.random.default_rng(123)
    x_unif = rng.standard_normal((64, HIDDEN)).astype(HALF)
    e_u, t_u, mc_u = count_experts(pack, 1, x_unif)
    r_xu = Room(card, np.ascontiguousarray(x_unif))
    old_u = []
    new_u = []
    for lw, lm in zip(layer_w, layer_m):
        for off in range(0, 64, 16):
            old_u.append(
                experts.door(
                    "qwen_moe_one",
                    rows=16,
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
                "qwen_wide_one",
                rows=64,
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
    ou_t, nu_t = [], []
    for lap in range(laps):
        r_w_out.put(w64); r_g_out.put(g64); card.wait(); time.sleep(0.005)
        t0 = card.microseconds(go_ou, 1) / n_layers
        r_w_out.put(w64); r_g_out.put(g64); card.wait(); time.sleep(0.005)
        t1 = card.microseconds(go_nu, 1) / n_layers
        if lap > 0:
            ou_t.append(t0); nu_t.append(t1)
    om, wm = float(np.median(ou_t)), float(np.median(nu_t))
    fl868 = (e_u * 1.769472 + 15.815 + 0.065536 * 64) / 0.868
    print(f"unif E={e_u:3d} tiles={t_u:3d} max={mc_u:2d} | {om:9.2f} {wm:9.2f} {wm - om:+9.2f} {om / wm:7.2f}x | {om*40/1000:7.2f}m {wm*40/1000:7.2f}m | {fl868:7.1f}u", flush=True)

    # Measure wide without mixer at rows=16 and rows=64 to isolate mixer cost.
    for n in (16, 64):
        nomix_steps = [
            experts.door(
                "qwen_wide_one",
                rows=n,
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
            for lw in layer_w
        ]
        go_nm = moe4.record(card, nomix_steps)
        nm_t = []
        for lap in range(9):
            card.wait(); time.sleep(0.005)
            t0 = card.microseconds(go_nm, 1) / n_layers
            if lap > 0:
                nm_t.append(t0)
        nm_med = float(np.median(nm_t))
        idx_n = TIME_ROWS.index(n)
        full_med = float(np.median(new_t[1:, idx_n]))
        print(f"  breakdown rows={n:2d}: experts-only={nm_med:7.2f} us/L, wide+mix={full_med:7.2f} us/L, mixer={full_med - nm_med:+6.2f} us/L", flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    do_time = "--times" in args
    pos = [a for a in args if a != "--times"]
    libs_dir, data_dir = Path(pos[0]), Path(pos[1])
    card = Card(0)
    if do_time:
        bench(card, libs_dir, data_dir)
    else:
        check(card, libs_dir, data_dir)
