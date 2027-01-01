# SPDX-License-Identifier: Apache-2.0
"""qwen_delta_wide_twelve.py LIBS DATA [--times]: check and time state_qwen_delta_wide_twelve_one.

Check mode (3090):
  python3 kernels/test/qwen_delta_wide_twelve.py build/NAME/ptx data
Time mode (V100):
  python3 kernels/test/qwen_delta_wide_twelve.py build/NAME/sm --times data

Verifies:
1. Bit-for-bit equality against narrow state_qwen_delta_twelve_one across 9..64 rows, 1..8 chats,
   odd/even row counts, mixed=None (in-place into hidden), and mix_block=None.
2. Multi-round state & tape interop: 5 consecutive rounds alternating wide <-> narrow on the same
   chats with varying pending kept rows (0..8), verifying hidden/mixed, wide, gains, states, and tapes
   match narrow bit-for-bit at every round, and untouched slots / trailing tape guard bytes stay intact.
3. Spoiled weight detection (1-bit flip in matrix, last, mix_down, mix_up) and invalid argument refusal.
4. One full timing lap in check mode before V100 timing.
5. --times: 12-pair ABAB timing across 8 cold Delta layers at 16, 24, 32, 48, and 64 rows (plus 64r pending=4).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

KERNELS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(KERNELS / p) for p in ("test", "links/tests", "experts/test", "state")]
import qwen_delta_test as delta4  # noqa: E402
import qwen_delta_twelve as dt12  # noqa: E402
import qwen_moe as moe4  # noqa: E402
from card import Card, Kind, Room  # noqa: E402
from qwen_letters import FLOAT, HALF, HIDDEN, ROWS, STREAMS, errors, mixed, rounded, same  # noqa: E402

WIDE_MOST = 64
WIDE_WORK_BYTES = 4734976  # doors.def: state_qwen_delta_wide_twelve_one work [4734976]
CHATS, SLOTS, FRESH = dt12.CHATS, dt12.SLOTS, dt12.FRESH
HEADS, WIDE, PAST, MIXED = dt12.HEADS, dt12.WIDE, dt12.PAST, dt12.MIXED
PLACES = dt12.PLACES
STRIDE1 = dt12.STRIDE1
TAPE1 = dt12.TAPE1
TIME_LAYERS = dt12.TIME_LAYERS


def group_companies(parts: list[tuple[int, int, int, int]]) -> list[list[tuple[int, int, int, int]]]:
    """Split chat parts into <=16-row companies exactly like crates/qwen4/src/mesh.rs::companies."""
    out: list[list[tuple[int, int, int, int]]] = []
    cur: list[tuple[int, int, int, int]] = []
    cur_rows = 0
    for p in parts:
        n = p[2]
        if cur and cur_rows + n > 16:
            out.append(cur)
            cur, cur_rows = [], 0
        cur.append(p)
        cur_rows += n
    if cur:
        out.append(cur)
    return out


def run_narrow_seq(card: Card, state: Kind, w_rooms: dict[str, Room], mix_rooms: dict[str, Room],
                   chats_x: list[np.ndarray], chats_wide: list[np.ndarray], chats_gains: list[np.ndarray],
                   begin_states: np.ndarray, begin_tails: np.ndarray,
                   parts: list[tuple[int, int, int, int]], scale: tuple[float, float, float, float],
                   tapes_init: np.ndarray, in_place: bool = False, use_block: bool = True) -> dict[str, np.ndarray]:
    """Run narrow state_qwen_delta_twelve_one across <=16-row companies to cover any 1..64 row batch."""
    cur_states = begin_states.copy()
    cur_tapes = tapes_init.copy()
    mixed_out, wide_out, gains_out = [], [], []
    mix_use = dict(mix_rooms)
    if not use_block:
        mix_use["mix_block"] = None

    for comp in group_companies(parts):
        slots = [PLACES[c] for c, *_ in comp]
        rows = sum(n for _, _, n, _ in comp)
        x = np.concatenate([chats_x[c][first : first + n] for c, first, n, _ in comp], axis=0)
        wide = np.concatenate([chats_wide[c][first : first + n] for c, first, n, _ in comp], axis=0)
        gains = np.concatenate([chats_gains[c][first : first + n] for c, first, n, _ in comp], axis=0)
        words = np.full((SLOTS, 4), 15, np.uint32)
        words[slots, 0] = [word for *_, word in comp]
        full = lambda a: tuple(a) + (0,) * (CHATS - len(a))  # noqa: E731

        r_state = Room(card, np.zeros(256, np.uint8))
        r_post = Room(card, np.zeros(dt12.POST1.itemsize, np.uint8))
        r_hidden = Room(card, np.ascontiguousarray(x))
        r_pending = Room(card, words)
        r_before = Room(card, np.ascontiguousarray(cur_states))
        r_tail = Room(card, np.ascontiguousarray(begin_tails))
        r_tapes = Room(card, np.ascontiguousarray(cur_tapes))
        r_wide = Room(card, np.ascontiguousarray(wide))
        r_mixed = None if in_place else Room(card, np.full((rows, HIDDEN), 7, HALF))
        r_gains = Room(card, np.ascontiguousarray(gains))
        r_mix_work = Room(card, np.zeros(dt12.WORK1.itemsize // 4, FLOAT))
        r_work = Room(card, np.zeros(dt12.DWORK1.itemsize // 4, np.uint32))
        try:
            state.door(
                "qwen_delta_twelve_one",
                rows=rows, slots=SLOTS, which=full(slots), counts=full([n for _, _, n, _ in comp]),
                stride=STRIDE1, scale=scale, state=r_state, post=r_post, hidden=r_hidden,
                pending=r_pending, before=r_before, tail=r_tail, tapes=r_tapes, wide=r_wide,
                mixed=r_mixed, gains=r_gains, mix_work=r_mix_work, work=r_work,
                **w_rooms, **mix_use,
            )()
            card.wait()
            assert not r_state.get().any(), f"narrow fault {r_state.get().view(np.uint32)[0]}"
            mixed_out.append((r_hidden if in_place else r_mixed).get().copy())
            wide_out.append(r_wide.get().copy())
            gains_out.append(r_gains.get().copy())
            cur_states = r_before.get().copy()
            cur_tapes = r_tapes.get().copy()
        finally:
            for rm in (r_state, r_post, r_hidden, r_pending, r_before, r_tail, r_tapes, r_wide, r_gains, r_mix_work, r_work):
                rm.free()
            if r_mixed is not None:
                r_mixed.free()

    return {
        "mixed": np.concatenate(mixed_out, axis=0),
        "wide": np.concatenate(wide_out, axis=0),
        "gains": np.concatenate(gains_out, axis=0),
        "before": cur_states,
        "tapes": cur_tapes,
    }


def run_wide_one(card: Card, state: Kind, w_rooms: dict[str, Room], mix_rooms: dict[str, Room],
                 chats_x: list[np.ndarray], chats_wide: list[np.ndarray], chats_gains: list[np.ndarray],
                 begin_states: np.ndarray, begin_tails: np.ndarray,
                 parts: list[tuple[int, int, int, int]], scale: tuple[float, float, float, float],
                 tapes_init: np.ndarray, in_place: bool = False, use_block: bool = True,
                 poison_work: bool = True) -> dict[str, np.ndarray]:
    """Run state_qwen_delta_wide_twelve_one on a 9..64 row batch."""
    slots = [PLACES[c] for c, *_ in parts]
    rows = sum(n for _, _, n, _ in parts)
    x = np.concatenate([chats_x[c][first : first + n] for c, first, n, _ in parts], axis=0)
    wide = np.concatenate([chats_wide[c][first : first + n] for c, first, n, _ in parts], axis=0)
    gains = np.concatenate([chats_gains[c][first : first + n] for c, first, n, _ in parts], axis=0)
    words = np.full((SLOTS, 4), 15, np.uint32)
    words[slots, 0] = [word for *_, word in parts]
    full = lambda a: tuple(a) + (0,) * (CHATS - len(a))  # noqa: E731

    mix_use = dict(mix_rooms)
    if not use_block:
        mix_use["mix_block"] = None

    r_hidden = Room(card, np.ascontiguousarray(x))
    r_pending = Room(card, words)
    r_before = Room(card, np.ascontiguousarray(begin_states))
    r_tail = Room(card, np.ascontiguousarray(begin_tails))
    r_tapes = Room(card, np.ascontiguousarray(tapes_init))
    r_wide = Room(card, np.ascontiguousarray(wide))
    r_mixed = None if in_place else Room(card, np.full((rows, HIDDEN), 7, HALF))
    r_gains = Room(card, np.ascontiguousarray(gains))
    # Fill work with non-zero garbage to catch any uninitialized reads!
    work_init = np.full(WIDE_WORK_BYTES, 0xA5, np.uint8) if poison_work else np.zeros(WIDE_WORK_BYTES, np.uint8)
    r_work = Room(card, work_init)
    try:
        state.door(
            "qwen_delta_wide_twelve_one",
            rows=rows, slots=SLOTS, which=full(slots), counts=full([n for _, _, n, _ in parts]),
            stride=STRIDE1, scale=scale, hidden=r_hidden, pending=r_pending, before=r_before,
            tail=r_tail, tapes=r_tapes, wide=r_wide, mixed=r_mixed, gains=r_gains, work=r_work,
            **w_rooms, **mix_use,
        )()
        card.wait()
        tapes_out = r_tapes.get()
        before_out = r_before.get()
        away = [s for s in range(SLOTS) if s not in slots]
        assert same(before_out[away], begin_states[away]), "untouched slot state modified"
        assert same(tapes_out[away], tapes_init[away]), "untouched slot tape modified"
        assert (tapes_out[:, 2 * TAPE1.itemsize :] == 77).all(), "bytes behind tapes modified"
        return {
            "mixed": (r_hidden if in_place else r_mixed).get().copy(),
            "wide": r_wide.get().copy(),
            "gains": r_gains.get().copy(),
            "before": before_out.copy(),
            "tapes": tapes_out.copy(),
        }
    finally:
        for rm in (r_hidden, r_pending, r_before, r_tail, r_tapes, r_wide, r_gains, r_work):
            rm.free()
        if r_mixed is not None:
            r_mixed.free()


def run_timing(card: Card, libs: Path, data: Path, n_laps: int) -> None:
    """Run alternating narrow vs wide timing across 8 cold Delta layers for 16, 24, 32, 48, 64 rows."""
    state = Kind(card, libs, "state")
    pack = moe4.Pack(data / "tp1/rank0.hpk")
    capture = data / "capture-129"
    text = np.fromfile(capture / "multiply_half_rows.input.in", HALF).reshape(-1, HIDDEN)[-WIDE_MOST:]
    wide0 = np.fromfile(capture / "state_inject.wide.in", FLOAT).reshape(-1, STREAMS, HIDDEN)[-WIDE_MOST:]
    gains0 = np.fromfile(capture / "state_inject.gains.in", FLOAT).reshape(-1, STREAMS)[-WIDE_MOST:]

    twelve_layers, mix12_layers, layer_scales = [], [], []
    for layer in TIME_LAYERS:
        w = delta4.weights(pack, layer)
        mc, by_m = dt12.encode_qwen(w["matrix"])
        lc, by_l = dt12.encode_qwen(w["last"])
        mix_d = moe4.mixer(pack, f"layers.{layer}.mlp_hyper_connection")
        mdc, by_md = dt12.encode_qwen(mix_d["down"])
        muc, by_mu = dt12.encode_qwen(mix_d["up"])
        layer_scales.append(tuple(float(2.0 ** (b - 3)) for b in (by_m, by_l, by_md, by_mu)))
        common = {k: Room(card, np.ascontiguousarray(w[k])) for k in ("conv", "decay", "bias", "norm")}
        twelve_layers.append(common | {"matrix": Room(card, mc), "last": Room(card, lc)})
        mix12_layers.append({
            "mix_norm": Room(card, np.ascontiguousarray(mix_d["norm"])),
            "mix_block": Room(card, np.ascontiguousarray(mix_d["block"])),
            "mix_down": Room(card, mdc),
            "mix_up": Room(card, muc),
        })

    states = [Room(card, np.zeros((SLOTS, HEADS, WIDE, WIDE), FLOAT)) for _ in TIME_LAYERS]
    tails = [Room(card, np.zeros((SLOTS, PAST, MIXED), HALF)) for _ in TIME_LAYERS]
    tapes = [Room(card, np.zeros((SLOTS, STRIDE1), np.uint8)) for _ in TIME_LAYERS]
    r_hidden = Room(card, np.ascontiguousarray(text))
    r_mixed = Room(card, np.zeros((WIDE_MOST, HIDDEN), HALF))
    r_wide = Room(card, np.ascontiguousarray(wide0))
    r_gains = Room(card, np.ascontiguousarray(gains0))
    r_state = Room(card, np.zeros(256, np.uint8))
    r_post = Room(card, np.zeros(dt12.POST1.itemsize, np.uint8))
    r_mix_work = Room(card, np.zeros(dt12.WORK1.itemsize // 4, FLOAT))
    r_dwork = Room(card, np.zeros(dt12.DWORK1.itemsize // 4, np.uint32))
    r_wide_work = Room(card, np.zeros(WIDE_WORK_BYTES, np.uint8))
    r_pending_fresh = Room(card, np.tile(np.array([FRESH, 0, 0, 0], np.uint32), (SLOTS, 1)))
    r_pending_stay4 = Room(card, np.tile(np.array([4, 0, 0, 0], np.uint32), (SLOTS, 1)))

    def sub_ptr(base: Room, off_bytes: int) -> int:
        return base.at + off_bytes

    def build_graphs(chat_counts: tuple[int, ...], r_pending: Room):
        chats = len(chat_counts)
        rows = sum(chat_counts)
        which_all = tuple(range(chats)) + (0,) * (CHATS - chats)
        counts_all = chat_counts + (0,) * (CHATS - chats)
        # Narrow: pack chats greedily into companies of <=16 rows (matching mesh::companies).
        narrow_calls, wide_calls = [], []
        for i in range(len(TIME_LAYERS)):
            wide_calls.append(state.door(
                "qwen_delta_wide_twelve_one",
                rows=rows, slots=SLOTS, which=which_all, counts=counts_all, stride=STRIDE1,
                scale=layer_scales[i], hidden=sub_ptr(r_hidden, 0),
                pending=r_pending, before=states[i], tail=tails[i], tapes=tapes[i],
                wide=sub_ptr(r_wide, 0),
                mixed=sub_ptr(r_mixed, 0),
                gains=sub_ptr(r_gains, 0),
                work=r_wide_work, **twelve_layers[i], **mix12_layers[i],
            ))
            c0, r0 = 0, 0
            while c0 < chats:
                c1, c_rows = c0, 0
                while c1 < chats and c_rows + chat_counts[c1] <= 16:
                    c_rows += chat_counts[c1]
                    c1 += 1
                take_c = c1 - c0
                w_sub = tuple(range(c0, c1)) + (0,) * (CHATS - take_c)
                cnt_sub = chat_counts[c0:c1] + (0,) * (CHATS - take_c)
                narrow_calls.append(state.door(
                    "qwen_delta_twelve_one",
                    rows=c_rows, slots=SLOTS, which=w_sub, counts=cnt_sub, stride=STRIDE1,
                    scale=layer_scales[i], state=r_state, post=r_post,
                    hidden=sub_ptr(r_hidden, r0 * HIDDEN * 2),
                    pending=r_pending, before=states[i], tail=tails[i], tapes=tapes[i],
                    wide=sub_ptr(r_wide, r0 * STREAMS * HIDDEN * 4),
                    mixed=sub_ptr(r_mixed, r0 * HIDDEN * 2),
                    gains=sub_ptr(r_gains, r0 * STREAMS * 4),
                    mix_work=r_mix_work, work=r_dwork, **twelve_layers[i], **mix12_layers[i],
                ))
                c0, r0 = c1, r0 + c_rows
        return moe4.record(card, narrow_calls), moe4.record(card, wide_calls)

    shapes = [
        ("fresh 2x8  (16r)", (8, 8), r_pending_fresh),
        ("fresh 8+8+1(17r)", (8, 8, 1), r_pending_fresh),
        ("fresh 3x8  (24r)", (8, 8, 8), r_pending_fresh),
        ("fresh 4x8  (32r)", (8, 8, 8, 8), r_pending_fresh),
        ("fresh 6x8  (48r)", (8,) * 6, r_pending_fresh),
        ("fresh 8x8  (64r)", (8,) * 8, r_pending_fresh),
        ("stay4 8x8  (64r)", (8,) * 8, r_pending_stay4),
    ]
    print(f"=== Cold Delta 12-bit: narrow vs wide (8 distinct layers, {n_laps} timed laps) ===", flush=True)
    for label, chat_counts, r_pend in shapes:
        g_narrow, g_wide = build_graphs(chat_counts, r_pend)
        laps = []
        total_laps = 1 + n_laps
        for lap in range(total_laps):
            row = [0.0, 0.0]
            for idx in ((0, 1) if lap % 2 == 0 else (1, 0)):
                r_hidden.put(text)
                r_wide.put(wide0)
                r_gains.put(gains0)
                card.wait()
                time.sleep(0.008)
                row[idx] = card.microseconds((g_narrow, g_wide)[idx], 1) / len(TIME_LAYERS)
            laps.append(row)
        arr = np.array(laps[1:] if n_laps > 0 else laps)
        diff = arr[:, 1] - arr[:, 0]
        mn, mw = float(np.median(arr[:, 0])), float(np.median(arr[:, 1]))
        wins = int((diff < 0).sum())
        saved_30 = 30.0 * (mn - mw) / 1000.0
        print(
            f"{label}: narrow={mn:7.2f} us/L  wide={mw:7.2f} us/L  "
            f"diff={float(np.median(diff)):+7.2f} us/L ({100*(mw-mn)/mn:+5.1f}%, {wins}/{len(diff)} wins, "
            f"30L={saved_30:+6.2f} ms, laps {diff.min():+.2f}..{diff.max():+.2f})",
            flush=True,
        )
        assert not r_state.get().any(), f"narrow fault in timing {label}"

    for d in (*twelve_layers, *mix12_layers):
        for rm in d.values():
            rm.free()
    for rm in (*states, *tails, *tapes, r_hidden, r_mixed, r_wide, r_gains, r_state, r_post,
               r_mix_work, r_dwork, r_wide_work, r_pending_fresh, r_pending_stay4):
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

    # 8 distinct chat streams of 16 rows each from capture-129 (128 rows total).
    per_chat = 16
    starts = [len(text) - per_chat * (c + 1) for c in range(CHATS)]
    ref_full = delta4.whole(
        text, take("state_delta.past.in", HALF, PAST, 8192),
        take("state_delta.before.in", FLOAT, 32, WIDE, WIDE), w_raw,
        range(starts[-1], starts[0] + 1, per_chat),
    )
    chats_x = [text[s : s + per_chat] for s in starts]
    chats_wide = [wide_all[s : s + per_chat] for s in starts]
    chats_gains = [gains_all[s : s + per_chat] for s in starts]
    begin_states = np.full((SLOTS, HEADS, WIDE, WIDE), 5, FLOAT)
    begin_tails = np.full((SLOTS, PAST, MIXED), 3, HALF)
    for c, slot in enumerate(PLACES):
        begin_states[slot] = ref_full["states"][starts[c]].astype(FLOAT)
        begin_tails[slot] = ref_full["window"][starts[c] : starts[c] + PAST].astype(HALF)

    mat_codes, by_m = dt12.encode_qwen(w_raw["matrix"])
    last_codes, by_l = dt12.encode_qwen(w_raw["last"])
    md_codes, by_md = dt12.encode_qwen(mix_raw["down"])
    mu_codes, by_mu = dt12.encode_qwen(mix_raw["up"])
    scales = tuple(float(2.0 ** (b - 3)) for b in (by_m, by_l, by_md, by_mu))

    w_rooms = {k: Room(card, np.ascontiguousarray(w_raw[k])) for k in ("conv", "decay", "bias", "norm")} | {
        "matrix": Room(card, mat_codes),
        "last": Room(card, last_codes),
    }
    mix_rooms = {
        "mix_norm": Room(card, np.ascontiguousarray(mix_raw["norm"])),
        "mix_block": Room(card, np.ascontiguousarray(mix_raw["block"])),
        "mix_down": Room(card, md_codes),
        "mix_up": Room(card, mu_codes),
    }

    tapes0 = np.full((SLOTS, STRIDE1), 77, np.uint8)

    # 1. Exact bit-for-bit check against narrow (64r) + FP64 reference comparison.
    fp64_mixed, fp64_wide, fp64_gains = [], [], []
    for c in range(CHATS):
        want_c = delta4.whole(chats_x[c][:ROWS], begin_tails[PLACES[c]], begin_states[PLACES[c]], w_raw)
        want_m = mixed(chats_wide[c][:ROWS], chats_gains[c][:ROWS], want_c["output"] @ w_raw["last"].astype(np.float64).T, mix_raw)
        fp64_mixed.append(want_m["hidden"])
        fp64_wide.append(want_m["wide"])
        fp64_gains.append(2.0 / (1.0 + np.exp(-0.25 * want_m["gain"])))

    parts_64 = [(c, 0, 8, FRESH) for c in range(8)]
    ref_64 = run_narrow_seq(card, state, w_rooms, mix_rooms, chats_x, chats_wide, chats_gains,
                            begin_states, begin_tails, parts_64, scales, tapes0)
    got_64 = run_wide_one(card, state, w_rooms, mix_rooms, chats_x, chats_wide, chats_gains,
                          begin_states, begin_tails, parts_64, scales, tapes0)
    want_mix_64 = np.concatenate(fp64_mixed, axis=0)
    want_wide_64 = np.concatenate(fp64_wide, axis=0)
    want_gains_64 = np.concatenate(fp64_gains, axis=0)
    for name, ref_arr, got_arr, fp64_arr in (
        ("mixed", ref_64["mixed"], got_64["mixed"], want_mix_64),
        ("wide", ref_64["wide"], got_64["wide"], want_wide_64),
        ("gains", ref_64["gains"], got_64["gains"], want_gains_64),
    ):
        en, ew = errors(ref_arr, fp64_arr), errors(got_arr, fp64_arr)
        ev = errors(got_arr, ref_arr.astype(np.float64))
        exact = same(got_arr, ref_arr)
        print(
            f"bit-exact 64r {name:5s}: exact={exact} narrow_fp64_rel={en[0]:.3e} wide_fp64_rel={ew[0]:.3e} "
            f"(wide_vs_narrow_max={ev[1]:.3e})",
            flush=True,
        )
        assert exact, f"64r {name} NOT bit-exact with narrow (rel={ev[0]:.3e}, max={ev[1]:.3e})"
    assert same(got_64["before"], ref_64["before"]), "64r before state NOT bit-exact with narrow"
    for c in range(8):
        slot = PLACES[c]
        g_t = got_64["tapes"][slot, TAPE1.itemsize : 2 * TAPE1.itemsize].view(TAPE1)[0]
        r_t = ref_64["tapes"][slot, TAPE1.itemsize : 2 * TAPE1.itemsize].view(TAPE1)[0]
        for field in ("window", "keys", "rises", "stays"):
            assert same(g_t[field], r_t[field]), f"64r tape.{field} chat {c} NOT bit-exact with narrow"

    # 2. Bit-for-bit equality against narrow across all 17 shapes (9..64 rows, 2..8 chats, odd/even, reversed order, in-place, no-block):
    # every chat's rows & tape MUST match narrow bit-for-bit (same bits alone or in any company)!
    single_cases: list[tuple[str, list[tuple[int, int, int, int]], bool, bool]] = [
        ("9r (8+1)", [(0, 0, 8, FRESH), (1, 0, 1, FRESH)], False, True),
        ("9r (5+4)", [(0, 0, 5, FRESH), (1, 0, 4, FRESH)], False, True),
        ("10r (6+4) in-place", [(0, 0, 6, FRESH), (1, 0, 4, FRESH)], True, True),
        ("15r (8+4+3)", [(0, 0, 8, FRESH), (1, 0, 4, FRESH), (2, 0, 3, FRESH)], False, True),
        ("16r (2x8)", [(0, 0, 8, FRESH), (1, 0, 8, FRESH)], False, True),
        ("16r (8x2)", [(c, 0, 2, FRESH) for c in range(8)], False, True),
        ("17r (8+8+1)", [(0, 0, 8, FRESH), (1, 0, 8, FRESH), (2, 0, 1, FRESH)], False, True),
        ("24r (3x8)", [(c, 0, 8, FRESH) for c in range(3)], False, True),
        ("24r (3x8 rev)", [(7, 0, 8, FRESH), (3, 0, 8, FRESH), (0, 0, 8, FRESH)], False, True),
        ("24r (6x4) no-block", [(c, 0, 4, FRESH) for c in range(6)], False, False),
        ("31r (8+8+8+7)", [(0, 0, 8, FRESH), (1, 0, 8, FRESH), (2, 0, 8, FRESH), (3, 0, 7, FRESH)], False, True),
        ("32r (4x8)", [(c, 0, 8, FRESH) for c in range(4)], False, True),
        ("33r (4x8+1)", [(c, 0, 8, FRESH) for c in range(4)] + [(4, 0, 1, FRESH)], False, True),
        ("48r (6x8) in-place", [(c, 0, 8, FRESH) for c in range(6)], True, True),
        ("49r (6x8+1)", [(c, 0, 8, FRESH) for c in range(6)] + [(6, 0, 1, FRESH)], False, True),
        ("63r (7x8+7)", [(c, 0, 8, FRESH) for c in range(7)] + [(7, 0, 7, FRESH)], False, True),
        ("64r (8x8) no-block", [(c, 0, 8, FRESH) for c in range(8)], False, False),
    ]
    for label, parts, in_place, use_block in single_cases:
        got = run_wide_one(card, state, w_rooms, mix_rooms, chats_x, chats_wide, chats_gains,
                           begin_states, begin_tails, parts, scales, tapes0, in_place=in_place, use_block=use_block)
        if not use_block:
            assert (got["gains"] == 0.0).all(), f"{label}: non-zero gains when mix_block is None"
        row_off = 0
        for c, _first, n, _w in parts:
            assert same(got["mixed"][row_off : row_off + n], ref_64["mixed"][c * 8 : c * 8 + n]), f"bit-exact MISMATCH {label} mixed chat {c}"
            assert same(got["wide"][row_off : row_off + n], ref_64["wide"][c * 8 : c * 8 + n]), f"bit-exact MISMATCH {label} wide chat {c}"
            if use_block:
                assert same(got["gains"][row_off : row_off + n], ref_64["gains"][c * 8 : c * 8 + n]), f"bit-exact MISMATCH {label} gains chat {c}"
            slot = PLACES[c]
            g_t = got["tapes"][slot, TAPE1.itemsize : 2 * TAPE1.itemsize].view(TAPE1)[0]
            r_t = ref_64["tapes"][slot, TAPE1.itemsize : 2 * TAPE1.itemsize].view(TAPE1)[0]
            assert same(g_t["window"][: PAST + n], r_t["window"][: PAST + n]), f"bit-exact MISMATCH {label} tape.window chat {c}"
            assert same(g_t["keys"][:n], r_t["keys"][:n]), f"bit-exact MISMATCH {label} tape.keys chat {c}"
            assert same(g_t["rises"][:n], r_t["rises"][:n]), f"bit-exact MISMATCH {label} tape.rises chat {c}"
            assert same(g_t["stays"][:n], r_t["stays"][:n]), f"bit-exact MISMATCH {label} tape.stays chat {c}"
            row_off += n
    print(f"bit-exact vs narrow: all {len(single_cases)} shapes (9..64r, BM=32/48/64, rev, in-place, no-block) PASS", flush=True)

    # 3. Multi-round wide<->narrow interop: 5 rounds alternating wide <-> narrow with varying pending (0..8) and 1..8 chats, bit-for-bit!
    ref_states, got_states = begin_states.copy(), begin_states.copy()
    ref_tapes, got_tapes = tapes0.copy(), tapes0.copy()
    cursor = [0] * CHATS
    tape_id = [0] * CHATS
    fresh = [True] * CHATS

    rounds = [
        (True,  [(0, 8, 5), (1, 6, 0), (2, 7, 7), (3, 4, 2), (4, 8, 8), (5, 3, 1), (6, 5, 3), (7, 8, 4)]),  # 49r wide
        (False, [(0, 4, 3), (2, 5, 4), (4, 3, 0), (7, 4, 2)]),                                               # 16r narrow
        (True,  [(0, 5, 2), (1, 7, 5), (3, 6, 4), (5, 8, 6), (6, 6, 3), (7, 4, 1)]),                         # 36r wide
        (False, [(1, 3, 1), (3, 2, 2), (5, 1, 0)]),                                                          # 6r narrow
        (True,  [(0, 2, 0), (1, 4, 0), (2, 3, 0), (3, 4, 0), (4, 5, 0), (5, 6, 0), (6, 3, 0), (7, 4, 0)]),  # 31r wide
    ]
    prev_kept = [0] * CHATS
    for r_idx, (use_wide, spec) in enumerate(rounds):
        parts = []
        for c, n, _ in spec:
            word = (FRESH if fresh[c] else 0) | (tape_id[c] << 4) | prev_kept[c]
            parts.append((c, cursor[c], n, word))
        ref = run_narrow_seq(card, state, w_rooms, mix_rooms, chats_x, chats_wide, chats_gains,
                             ref_states, begin_tails, parts, scales, ref_tapes)
        if use_wide:
            got = run_wide_one(card, state, w_rooms, mix_rooms, chats_x, chats_wide, chats_gains,
                               got_states, begin_tails, parts, scales, got_tapes)
        else:
            got = run_narrow_seq(card, state, w_rooms, mix_rooms, chats_x, chats_wide, chats_gains,
                                 got_states, begin_tails, parts, scales, got_tapes)
        assert same(got["mixed"], ref["mixed"]), f"round {r_idx} mixed NOT bit-exact with narrow"
        assert same(got["wide"], ref["wide"]), f"round {r_idx} wide NOT bit-exact with narrow"
        assert same(got["gains"], ref["gains"]), f"round {r_idx} gains NOT bit-exact with narrow"
        assert same(got["before"], ref["before"]), f"round {r_idx} before state NOT bit-exact with narrow"
        for c, n, _ in spec:
            slot = PLACES[c]
            t_out = 1 - tape_id[c]
            g_t = got["tapes"][slot, t_out * TAPE1.itemsize : (t_out + 1) * TAPE1.itemsize].view(TAPE1)[0]
            r_t = ref["tapes"][slot, t_out * TAPE1.itemsize : (t_out + 1) * TAPE1.itemsize].view(TAPE1)[0]
            assert same(g_t["window"][: PAST + n], r_t["window"][: PAST + n]), f"round {r_idx} chat {c} tape.window NOT bit-exact"
            assert same(g_t["keys"][:n], r_t["keys"][:n]), f"round {r_idx} chat {c} tape.keys NOT bit-exact"
            assert same(g_t["rises"][:n], r_t["rises"][:n]), f"round {r_idx} chat {c} tape.rises NOT bit-exact"
            assert same(g_t["stays"][:n], r_t["stays"][:n]), f"round {r_idx} chat {c} tape.stays NOT bit-exact"
        ref_states, ref_tapes = ref["before"], ref["tapes"]
        got_states, got_tapes = got["before"], got["tapes"]
        for c, _, keep_n in spec:
            cursor[c] += keep_n
            prev_kept[c] = keep_n
            tape_id[c] = 1 - tape_id[c]
            fresh[c] = False
    print("multi-round wide<->narrow interop: 5 rounds with varying pending (0..8) bit-exact PASS", flush=True)

    # 3. Spoiled weight detection: 1-bit flip in matrix, last, mix_down, mix_up MUST change output!
    probe_parts = [(c, 0, 8, FRESH) for c in range(4)]  # 32 rows
    base_wide = run_wide_one(card, state, w_rooms, mix_rooms, chats_x, chats_wide, chats_gains,
                             begin_states, begin_tails, probe_parts, scales, tapes0)
    for which_name, src_codes, is_mix in (("matrix", mat_codes, False), ("last", last_codes, False),
                                          ("mix_down", md_codes, True), ("mix_up", mu_codes, True)):
        bad = src_codes.copy()
        bad[0, 0, 0, 0, 0] ^= np.uint32(1 << 13)
        bad_room = Room(card, bad)
        bad_w, bad_m = dict(w_rooms), dict(mix_rooms)
        (bad_m if is_mix else bad_w)[which_name] = bad_room
        try:
            got_bad = run_wide_one(card, state, bad_w, bad_m, chats_x, chats_wide, chats_gains,
                                   begin_states, begin_tails, probe_parts, scales, tapes0)
            assert any(not same(got_bad[k], base_wide[k]) for k in ("mixed", "wide", "gains")), \
                f"spoiled {which_name} weight was NOT caught!"
        finally:
            bad_room.free()
    print("spoiled weights: 1-bit corruption in matrix, last, mix_down, mix_up all caught PASS", flush=True)

    # 4. Invalid argument refusal.
    for bad_scale in ((0.0, scales[1], scales[2], scales[3]),
                      (scales[0], -1.0, scales[2], scales[3]),
                      (scales[0], scales[1], float("nan"), scales[3])):
        try:
            run_wide_one(card, state, w_rooms, mix_rooms, chats_x, chats_wide, chats_gains,
                         begin_states, begin_tails, probe_parts, bad_scale, tapes0)
            raise AssertionError(f"invalid scale {bad_scale} was accepted")
        except RuntimeError:
            pass
    print("invalid scale refusal PASS", flush=True)

    for rm in (*w_rooms.values(), *mix_rooms.values()):
        rm.free()

    # 5. One full timing lap in check mode (verify every timing graph before V100).
    run_timing(card, libs, data, n_laps=0)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("libs", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("--times", action="store_true")
    args = p.parse_args()
    card = Card(0)
    print(card.name, flush=True)
    if args.times:
        run_timing(card, args.libs, args.data, n_laps=12)
    else:
        check(card, args.libs, args.data)
        print("PASS")


if __name__ == "__main__":
    main()
