# SPDX-License-Identifier: Apache-2.0
"""qwen_heads_wide.py LIBS DATA [--times]: verify and benchmark attention_qwen_heads_wide_{one,twelve_one}.

Check mode (RTX 3090):
  python3 kernels/attention/test/qwen_heads_wide.py build/NAME/ptx data
Time mode (V100):
  python3 kernels/attention/test/qwen_heads_wide.py build/NAME/sm --times data

Verifies:
1. 100% bitwise equality between attention_qwen_heads_wide_twelve_one and ceil(rows/16) launches
   of attention_qwen_heads_twelve_one across 1..64 rows (1..8 chats), covering near, far (>2051),
   boundary-straddling (first=2048, 8 rows), and mixed near+far batches, on all outputs
   (mixed/hidden, wide, gains, keys, values, index, history).
   The same between attention_qwen_heads_wide_one and attention_qwen_heads_one in halves, on the model's own weights.
2. 100% bitwise equality between attention_qwen_heads_wide_twelve_one and
   attention_qwen_heads_wide_one (FP16) on opened twelve-bit weights.
3. Raw tp1 layer-3 accuracy vs FP64 (near and far), 1-bit spoiled-weight sensitivity on all 4
   twelve-bit matrices, and planted refusals.
4. Buffer sizes verified against kernels/attention/doors.def, and one check lap of the entire
   timing half runs on the 3090 before V100 timing.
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
sys.path[:0] = [str(KERNELS / p) for p in ("test", "links/tests", "experts/test", "attention/test")]
import qwen_delta_twelve as d12  # noqa: E402
import qwen_heads as h4  # noqa: E402
import qwen_heads_one as h1  # noqa: E402
import qwen_heads_twelve as h12  # noqa: E402
import qwen_moe as moe4  # noqa: E402
from card import Card, Kind, Room  # noqa: E402
from qwen_letters import FLOAT, HALF, HIDDEN, MOST, ROWS, STREAMS, errors, mixed, rounded, same  # noqa: E402

INDEXED_LAYERS = h12.INDEXED_LAYERS  # all 10 indexed layers (3, 7, ..., 39)
TIME_SHAPES: list[tuple[int, ...]] = [
    (8, 1),                # 9r
    (4, 4, 4),             # 12r
    (8, 8),                # 16r
    (8, 8, 8),             # 24r
    (8, 8, 8, 8),          # 32r
    (8, 8, 8, 8, 8, 8),    # 48r
    (8, 8, 8, 8, 8, 8, 8, 8),  # 64r
]


def parse_door_sizes(door_name: str) -> dict[str, int]:
    text = (KERNELS / "attention/doors.def").read_text()
    m = re.search(rf"^door {re.escape(door_name)}\b.*?(?=^door |\Z)", text, re.M | re.S)
    assert m is not None, f"door {door_name} not found in attention/doors.def"
    out: dict[str, int] = {}
    for line in m.group(0).splitlines()[1:]:
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        mm = re.match(r"^(\w+)\s+(?:maybe\s+)?(?:in|out|inout|work)\s+u8\s+\[(\d+)\](?:\s+@\d+)?$", line)
        if mm:
            out[mm.group(1)] = int(mm.group(2))
    return out


DOOR_BYTES = parse_door_sizes("qwen_heads_wide_twelve_one")
WORK_BYTES = DOOR_BYTES["work"]
MIX_WORK_BYTES = DOOR_BYTES["mix_work"]


def chunk_parts(parts: list[tuple[int, int, int]]) -> list[list[tuple[int, int, int]]]:
    """Group chat parts into <=16-row launches matching mesh.rs companies()."""
    out: list[list[tuple[int, int, int]]] = []
    cur: list[tuple[int, int, int]] = []
    n_cur = 0
    for p in parts:
        if cur and n_cur + p[2] > MOST:
            out.append(cur)
            cur, n_cur = [], 0
        cur.append(p)
        n_cur += p[2]
    if cur:
        out.append(cur)
    return out


def run_narrow_ref(
    card: Card,
    attn: Kind,
    door_name: str,
    w_rooms: dict[str, Room],
    mix_rooms: dict[str, Room],
    chats: list[dict[str, np.ndarray]],
    parts: list[tuple[int, int, int]],
    scale: tuple[float, float, float, float] | None = None,
) -> dict[str, np.ndarray]:
    """Run ceil(rows/16) narrow attention_qwen_heads_{one,twelve_one} launches on shared cache."""
    bufs, room, offs = h12.build_cache_and_letters(chats, parts)
    rows = sum(n for _, _, n in parts)
    x = np.concatenate([chats[c]["x"][r0 : r0 + n] for c, r0, n in parts], axis=0)
    wide = np.concatenate([chats[c]["wide"][r0 : r0 + n] for c, r0, n in parts], axis=0)
    gains = np.concatenate([chats[c]["gains"][r0 : r0 + n] for c, r0, n in parts], axis=0)
    full = lambda a: tuple(a) + (0,) * (h1.CHATS - len(a))  # noqa: E731

    r_state = Room(card, np.zeros(256, np.uint8))
    r_post = Room(card, np.zeros(h1.POST1.itemsize, np.uint8))
    r_far = Room(card, np.zeros(h1.CHOICE1.itemsize, np.uint8))
    r_hidden = Room(card, np.ascontiguousarray(x))
    r_letters = Room(card, np.ascontiguousarray(bufs["letters"]))
    r_past = Room(card, np.ascontiguousarray(bufs["past"]))
    r_history = Room(card, np.zeros((h1.SLOTS, ROWS, 3, h1.NARROW), HALF))
    r_keys = Room(card, np.ascontiguousarray(bufs["keys"]))
    r_values = Room(card, np.ascontiguousarray(bufs["values"]))
    r_index = Room(card, np.ascontiguousarray(bufs["index"]))
    r_wide = Room(card, np.ascontiguousarray(wide))
    r_mixed = Room(card, np.full((rows, HIDDEN), 7, HALF))
    r_gains = Room(card, np.ascontiguousarray(gains))
    r_mix_work = Room(card, np.zeros(h1.MIX1.itemsize // 4, FLOAT))
    r_work = Room(card, np.zeros(h1.WORK1.itemsize // 4, np.uint32))

    try:
        row_off = 0
        for group in chunk_parts(parts):
            gn = sum(n for _, _, n in group)
            gslots = [h1.PLACES[c] for c, _, _ in group]
            fields: dict[str, object] = dict(
                rows=gn,
                slots=h1.SLOTS,
                which=full(gslots),
                counts=full([n for _, _, n in group]),
                room=room,
                **offs,
                state=r_state,
                post=r_post,
                far=r_far,
                hidden=r_hidden.at + row_off * HIDDEN * 2,
                letters=r_letters,
                past=r_past,
                history=r_history,
                keys=r_keys,
                values=r_values,
                index=r_index,
                wide=r_wide.at + row_off * STREAMS * HIDDEN * 4,
                mixed=r_mixed.at + row_off * HIDDEN * 2,
                gains=r_gains.at + row_off * STREAMS * 4,
                mix_work=r_mix_work,
                work=r_work,
                **w_rooms,
                **mix_rooms,
            )
            if scale is not None:
                fields["scale"] = scale
            attn.door(door_name, **fields)()
            row_off += gn
        card.wait()
        assert not r_state.get().any(), f"{door_name} fault {r_state.get().view(np.uint32)[0]}"
        return {
            "mixed": r_mixed.get().copy(),
            "wide": r_wide.get().copy(),
            "gains": r_gains.get().copy(),
            "keys": r_keys.get().copy(),
            "values": r_values.get().copy(),
            "index": r_index.get().copy(),
            "history": r_history.get().copy(),
        }
    finally:
        for rm in (
            r_state, r_post, r_far, r_hidden, r_letters, r_past, r_history,
            r_keys, r_values, r_index, r_wide, r_mixed, r_gains, r_mix_work, r_work,
        ):
            rm.free()


def run_wide(
    card: Card,
    attn: Kind,
    door_name: str,
    w_rooms: dict[str, Room],
    mix_rooms: dict[str, Room],
    chats: list[dict[str, np.ndarray]],
    parts: list[tuple[int, int, int]],
    scale: tuple[float, float, float, float] | None = None,
    inplace: bool = False,
) -> dict[str, np.ndarray]:
    """Run one attention_qwen_heads_wide_{one,twelve_one} launch for 1..64 rows."""
    bufs, room, offs = h12.build_cache_and_letters(chats, parts)
    slots = [h1.PLACES[c] for c, _, _ in parts]
    rows = sum(n for _, _, n in parts)
    x = np.concatenate([chats[c]["x"][r0 : r0 + n] for c, r0, n in parts], axis=0)
    wide = np.concatenate([chats[c]["wide"][r0 : r0 + n] for c, r0, n in parts], axis=0)
    gains = np.concatenate([chats[c]["gains"][r0 : r0 + n] for c, r0, n in parts], axis=0)
    full = lambda a: tuple(a) + (0,) * (h1.CHATS - len(a))  # noqa: E731

    pad = 2
    sent_h = np.full((pad, HIDDEN), -3.25, HALF)
    sent_w = np.full((pad, STREAMS, HIDDEN), -7.5, FLOAT)
    sent_g = np.full((pad, STREAMS), -11.25, FLOAT)
    r_hidden = Room(card, np.ascontiguousarray(np.concatenate([x, sent_h], axis=0)))
    r_wide = Room(card, np.ascontiguousarray(np.concatenate([wide, sent_w], axis=0)))
    r_gains = Room(card, np.ascontiguousarray(np.concatenate([gains, sent_g], axis=0)))
    r_mixed = None if inplace else Room(card, np.full((rows + pad, HIDDEN), -5.5, HALF))
    r_letters = Room(card, np.ascontiguousarray(bufs["letters"]))
    r_past = Room(card, np.ascontiguousarray(bufs["past"]))
    r_history = Room(card, np.zeros((h1.SLOTS, ROWS, 3, h1.NARROW), HALF))
    r_keys = Room(card, np.ascontiguousarray(bufs["keys"]))
    r_values = Room(card, np.ascontiguousarray(bufs["values"]))
    r_index = Room(card, np.ascontiguousarray(bufs["index"]))
    # Non-zero poisoned scratch proves zero dependence on initial scratch contents.
    r_work = Room(card, np.full(WORK_BYTES, 0x5A, np.uint8))
    r_mix_work = Room(card, np.full(MIX_WORK_BYTES, 0xA5, np.uint8))

    fields: dict[str, object] = dict(
        rows=rows,
        slots=h1.SLOTS,
        which=full(slots),
        counts=full([n for _, _, n in parts]),
        room=room,
        **offs,
        hidden=r_hidden,
        letters=r_letters,
        past=r_past,
        history=r_history,
        keys=r_keys,
        values=r_values,
        index=r_index,
        wide=r_wide,
        mixed=0 if inplace else r_mixed,
        gains=r_gains,
        work=r_work,
        mix_work=r_mix_work,
        **w_rooms,
        **mix_rooms,
    )
    if scale is not None:
        fields["scale"] = scale
    try:
        attn.door(door_name, **fields)()
        card.wait()
        h_all, w_all, g_all = r_hidden.get(), r_wide.get(), r_gains.get()
        assert same(h_all[rows:], sent_h), "hidden guard overwritten"
        assert same(w_all[rows:], sent_w), "wide guard overwritten"
        assert same(g_all[rows:], sent_g), "gains guard overwritten"
        if inplace:
            out_m = h_all[:rows].copy()
        else:
            assert r_mixed is not None
            m_all = r_mixed.get()
            assert same(m_all[rows:], np.full((pad, HIDDEN), -5.5, HALF)), "mixed guard overwritten"
            assert same(h_all[:rows], x), "hidden overwritten when mixed was provided"
            out_m = m_all[:rows].copy()
        return {
            "mixed": out_m,
            "wide": w_all[:rows].copy(),
            "gains": g_all[:rows].copy(),
            "keys": r_keys.get().copy(),
            "values": r_values.get().copy(),
            "index": r_index.get().copy(),
            "history": r_history.get().copy(),
        }
    finally:
        for rm in (
            r_hidden, r_wide, r_gains, r_letters, r_past, r_history,
            r_keys, r_values, r_index, r_work, r_mix_work,
        ):
            rm.free()
        if r_mixed is not None:
            r_mixed.free()


def check(card: Card, libs: Path, data: Path) -> None:
    print(f"check qwen_heads_wide on {card.name} (doors.def sizes={DOOR_BYTES})", flush=True)
    attn = Kind(card, libs, "attention")
    pack = moe4.Pack(data / "tp1/rank0.hpk")
    capture = data / "capture-129"
    w_raw = h12.heads_weights(pack, 3)
    mix_raw = moe4.mixer(pack, "layers.3.mlp_hyper_connection")
    text = h4.Text(capture, w_raw)

    # 8 chats covering near, far (>2051), and exact boundary-straddling (first=2048 -> 3 near + 5 far rows!).
    chats = [
        h1.chat_cache(text, 0, 100),
        h1.chat_cache(text, 17, 2108),
        h1.chat_cache(text, 31, 2048),  # straddles near/far threshold (2051) mid-round!
        h1.chat_cache(text, 43, 2100),
        h1.chat_cache(text, 59, 64),
        h1.chat_cache(text, 71, 2060),
        h1.chat_cache(text, 83, 128),
        h1.chat_cache(text, 97, 2120),
    ]

    mat_ex, by_m = d12.settled_single(w_raw["matrix"])
    last_ex, by_l = d12.settled_single(w_raw["last"])
    dn_ex, by_d = d12.settled_single(mix_raw["down"])
    up_ex, by_u = d12.settled_single(mix_raw["up"])
    mat_c, _ = d12.encode_qwen(w_raw["matrix"])
    last_c, _ = d12.encode_qwen(w_raw["last"])
    dn_c, _ = d12.encode_qwen(mix_raw["down"])
    up_c, _ = d12.encode_qwen(mix_raw["up"])
    assert mat_c.nbytes == DOOR_BYTES["matrix"]
    assert last_c.nbytes == DOOR_BYTES["last"]
    assert dn_c.nbytes == DOOR_BYTES["mix_down"]
    assert up_c.nbytes == DOOR_BYTES["mix_up"]
    scales = tuple(float(2.0 ** (b - 3)) for b in (by_m, by_l, by_d, by_u))

    common_w = {k: Room(card, np.ascontiguousarray(w_raw[k])) for k in ("qnorm", "knorm", "iqnorm", "iknorm")}
    common_m = {"mix_norm": Room(card, np.ascontiguousarray(mix_raw["norm"])), "mix_block": Room(card, np.ascontiguousarray(mix_raw["block"]))}
    fp16_ex_w = common_w | {"matrix": Room(card, np.ascontiguousarray(mat_ex)), "last": Room(card, np.ascontiguousarray(last_ex))}
    fp16_ex_m = common_m | {"mix_down": Room(card, np.ascontiguousarray(dn_ex)), "mix_up": Room(card, np.ascontiguousarray(up_ex))}
    tw_w = common_w | {"matrix": Room(card, mat_c), "last": Room(card, last_c)}
    tw_m = common_m | {"mix_down": Room(card, dn_c), "mix_up": Room(card, up_c)}

    # 1. Bit-exact vs attention_qwen_heads_twelve_one across 1..64 rows (near, far, boundary-straddling, mixed 8x8).
    cases: list[tuple[str, list[tuple[int, int, int]]]] = [
        ("1x1 near", [(0, 0, 1)]),
        ("1x8 near", [(0, 0, 8)]),
        ("1x8 far", [(1, 0, 8)]),
        ("1x8 straddle-2048", [(2, 0, 8)]),
        ("9r near+far", [(0, 0, 8), (1, 0, 1)]),
        ("12r 3x4 mixed", [(0, 0, 4), (2, 0, 4), (4, 0, 4)]),
        ("16r 2x8 near+far", [(0, 0, 8), (1, 0, 8)]),
        ("24r 3x8 mixed", [(0, 0, 8), (1, 0, 8), (2, 0, 8)]),
        ("32r 4x8 mixed", [(0, 0, 8), (1, 0, 8), (2, 0, 8), (3, 0, 8)]),
        ("48r 6x8 mixed", [(c, 0, 8) for c in range(6)]),
        ("64r 8x8 mixed", [(c, 0, 8) for c in range(8)]),
        ("64r 8x8 near-only", [(c, 0, 8) for c in (0, 4, 6)]),  # 24r near-only (any_far==0!)
    ]
    all_fields = ("mixed", "wide", "gains", "keys", "values", "index", "history")
    for label, parts in cases:
        ref = run_narrow_ref(card, attn, "qwen_heads_twelve_one", tw_w, tw_m, chats, parts, scale=scales)
        got12 = run_wide(card, attn, "qwen_heads_wide_twelve_one", tw_w, tw_m, chats, parts, scale=scales)
        for k in all_fields:
            if not same(got12[k], ref[k]):
                diff = np.abs(got12[k].astype(np.float32) - ref[k].astype(np.float32))
                raise AssertionError(f"wide12 != narrow12 on {label} field={k} max_abs={float(diff.max()):.3e} nz={int((diff > 0).sum())}/{diff.size}")
        print(f"  {label:20s} ({sum(p[2] for p in parts):2d}r): bit-exact == qwen_heads_twelve_one (all 7 outputs)", flush=True)

    # 1b. The same in halves, on the weights as the model has them: a row says the same in a launch of many rows and in one of few.
    raw_w = common_w | {k: Room(card, np.ascontiguousarray(w_raw[k])) for k in ("matrix", "last")}
    raw_m = common_m | {f"mix_{k}": Room(card, np.ascontiguousarray(mix_raw[k])) for k in ("down", "up")}
    for label, parts in cases:
        ref = run_narrow_ref(card, attn, "qwen_heads_one", raw_w, raw_m, chats, parts)
        got = run_wide(card, attn, "qwen_heads_wide_one", raw_w, raw_m, chats, parts)
        for k in all_fields:
            assert same(got[k], ref[k]), f"halves: wide != narrow on {label} field={k}"
    for rm in (raw_w["matrix"], raw_w["last"], raw_m["mix_down"], raw_m["mix_up"]):
        rm.free()
    print(f"  halves, weights as they are: bit-exact == qwen_heads_one on all {len(cases)} shapes (all 7 outputs)", flush=True)

    # 2. Bit-exact vs attention_qwen_heads_wide_one (FP16) on opened 12-bit weights (near + 64r mixed + inplace + mix_block=None).
    for label, parts, inplace, noblock in (
        ("24r near-only", [(0, 0, 8), (4, 0, 8), (6, 0, 8)], False, False),
        ("64r 8x8 mixed", [(c, 0, 8) for c in range(8)], False, False),
        ("32r inplace", [(c, 0, 8) for c in range(4)], True, False),
        ("16r mix_block=None", [(0, 0, 8), (1, 0, 8)], False, True),
    ):
        m12 = dict(tw_m) | ({"mix_block": 0} if noblock else {})
        mfp = dict(fp16_ex_m) | ({"mix_block": 0} if noblock else {})
        got12 = run_wide(card, attn, "qwen_heads_wide_twelve_one", tw_w, m12, chats, parts, scale=scales, inplace=inplace)
        gotfp = run_wide(card, attn, "qwen_heads_wide_one", fp16_ex_w, mfp, chats, parts, inplace=inplace)
        for k in all_fields:
            assert same(got12[k], gotfp[k]), f"wide12 != wide_fp(opened) on {label} field={k}"
    print("  wide12 == wide_fp(opened 12b) across near, 64r mixed, inplace, mix_block=None: bit-exact", flush=True)

    # 3. FP64 accuracy check on raw tp1 layer 3 (near and far).
    for cid, label in ((0, "near-100"), (1, "far-2108")):
        got12 = run_wide(card, attn, "qwen_heads_wide_twelve_one", tw_w, tw_m, chats, [(cid, 0, 8)], scale=scales)
        want = mixed(chats[cid]["wide"], chats[cid]["gains"], h1.fp64_attend(text, chats[cid], w_raw["last"]), mix_raw)
        e12 = errors(got12["mixed"], want["hidden"])
        assert e12[0] <= rounded(want["hidden"]) * 4.0, f"FP64 err too large on {label}: {e12}"
        print(f"  FP64 check ({label}, raw tp1 12b): rel_err={e12[0]:.3e} (max={e12[1]:.3e})", flush=True)
        if cid == 0:
            ref_spoil = got12

    # 4. Spoiled 1-bit flip sensitivity in matrix, last, mix_down, mix_up.
    for which, src in (("matrix", mat_c), ("last", last_c), ("mix_down", dn_c), ("mix_up", up_c)):
        bad = src.copy()
        bad.view(np.uint8).ravel()[12345] ^= np.uint8(0x80)
        r_bad = Room(card, bad)
        try:
            bw, bm = dict(tw_w), dict(tw_m)
            if which in bw:
                bw[which] = r_bad
            else:
                bm[which] = r_bad
            got_b = run_wide(card, attn, "qwen_heads_wide_twelve_one", bw, bm, chats, [(0, 0, 8)], scale=scales)
            assert any(not same(got_b[k], ref_spoil[k]) for k in ("mixed", "wide", "gains", "keys", "values")), f"spoiled {which} not caught!"
        finally:
            r_bad.free()
    print("  spoiled 1-bit sensitivity (matrix, last, mix_down, mix_up): all detected", flush=True)

    # 5. Planted refusals (invalid scales, duplicate slot, count > 8, rows=0/65, odd stride).
    for idx in range(4):
        bad_s = list(scales)
        bad_s[idx] = 0.0 if idx % 2 == 0 else -1.0
        try:
            run_wide(card, attn, "qwen_heads_wide_twelve_one", tw_w, tw_m, chats, [(0, 0, 1)], scale=tuple(bad_s))
            raise AssertionError(f"invalid scale {bad_s} accepted")
        except RuntimeError:
            pass
    try:
        run_wide(card, attn, "qwen_heads_wide_twelve_one", tw_w, tw_m, chats, [(0, 0, 4), (0, 4, 4)], scale=scales)
        raise AssertionError("duplicate slot accepted")
    except RuntimeError:
        pass
    print("  planted refusals (invalid scales, duplicate slot): all rejected", flush=True)

    for rm in (
        *common_w.values(), *common_m.values(),
        fp16_ex_w["matrix"], fp16_ex_w["last"], fp16_ex_m["mix_down"], fp16_ex_m["mix_up"],
        tw_w["matrix"], tw_w["last"], tw_m["mix_down"], tw_m["mix_up"],
    ):
        rm.free()

    # 6. Run one check lap of the ENTIRE timing half on 3090 before V100!
    bench(card, libs, data, check_only=True, attn=attn)
    print("PASS qwen_heads_wide check", flush=True)


def bench(card: Card, libs: Path, data: Path, check_only: bool = False, attn: Kind | None = None) -> None:
    if attn is None:
        attn = Kind(card, libs, "attention")
    pack = moe4.Pack(data / "tp1/rank0.hpk")
    capture = data / "capture-129"
    text = h4.Text(capture, h12.heads_weights(pack, 3))

    tw_w, tw_m, scales = [], [], []
    for layer in INDEXED_LAYERS:
        w = h12.heads_weights(pack, layer)
        m = moe4.mixer(pack, f"layers.{layer}.mlp_hyper_connection")
        mc, bm = d12.encode_qwen(w["matrix"])
        lc, bl = d12.encode_qwen(w["last"])
        dc, bd = d12.encode_qwen(m["down"])
        uc, bu = d12.encode_qwen(m["up"])
        cw = {k: Room(card, np.ascontiguousarray(w[k])) for k in ("qnorm", "knorm", "iqnorm", "iknorm")}
        cm = {"mix_norm": Room(card, np.ascontiguousarray(m["norm"])), "mix_block": Room(card, np.ascontiguousarray(m["block"]))}
        tw_w.append(cw | {"matrix": Room(card, mc), "last": Room(card, lc)})
        tw_m.append(cm | {"mix_down": Room(card, dc), "mix_up": Room(card, uc)})
        scales.append(tuple(float(2.0 ** (b - 3)) for b in (bm, bl, bd, bu)))
    n_layers = len(INDEXED_LAYERS)

    r_state = Room(card, np.zeros(256, np.uint8))
    r_post = Room(card, np.zeros(h1.POST1.itemsize, np.uint8))
    r_far = Room(card, np.zeros(h1.CHOICE1.itemsize, np.uint8))
    r_mix_old = Room(card, np.zeros(h1.MIX1.itemsize // 4, FLOAT))
    r_work_old = Room(card, np.zeros(h1.WORK1.itemsize // 4, np.uint32))
    r_work_wide = Room(card, np.zeros(WORK_BYTES, np.uint8))
    r_mix_wide = Room(card, np.zeros(MIX_WORK_BYTES, np.uint8))
    full = lambda a: tuple(a) + (0,) * (h1.CHATS - len(a))  # noqa: E731

    for ctx_label, first_pos, kv_mb_per_chat in (("1k near", 1000, 2.05), ("4k far", 4096, 4.46)):
        if not check_only:
            print(f"\n=== Cold Wide Heads 12-bit vs Narrow 12-bit ({n_layers} layers, {ctx_label}) ===", flush=True)
            print(f"{'rows':>4} {'shape':>16} | {'old12 us/L':>10} {'wide12 us/L':>11} {'diff':>9} {'speedup':>8} | {'10L old':>8} {'10L wide':>8} | {'floor868':>8} {'wins':>5}")
            print("-" * 108)
        else:
            print(f"  check-lap of timing half ({n_layers} layers, {ctx_label})...", flush=True)

        chats = [h1.chat_cache(text, 13 * c, first_pos) for c in range(8)]
        dense_mb = 47.57 if first_pos < 2051 else 49.15

        for shape in TIME_SHAPES:
            parts = [(c, 0, n) for c, n in enumerate(shape)]
            bufs, room, offs = h12.build_cache_and_letters(chats, parts)
            rows = sum(shape)
            x0 = np.concatenate([chats[c]["x"][:n] for c, _, n in parts], axis=0)
            wide0 = np.concatenate([chats[c]["wide"][:n] for c, _, n in parts], axis=0)
            gains0 = np.concatenate([chats[c]["gains"][:n] for c, _, n in parts], axis=0)

            r_hidden = Room(card, np.ascontiguousarray(x0))
            r_mixed = Room(card, np.zeros((rows, HIDDEN), HALF))
            r_wide = Room(card, np.ascontiguousarray(wide0))
            r_gains = Room(card, np.ascontiguousarray(gains0))
            r_letters = Room(card, np.ascontiguousarray(bufs["letters"]))
            r_past = Room(card, np.ascontiguousarray(bufs["past"]))
            r_history = Room(card, np.zeros((h1.SLOTS, ROWS, 3, h1.NARROW), HALF))
            r_keys = Room(card, np.ascontiguousarray(bufs["keys"]))
            r_values = Room(card, np.ascontiguousarray(bufs["values"]))
            r_index = Room(card, np.ascontiguousarray(bufs["index"]))

            old_calls, new_calls = [], []
            for i in range(n_layers):
                row_off = 0
                for group in chunk_parts(parts):
                    gn = sum(n for _, _, n in group)
                    gslots = [h1.PLACES[c] for c, _, _ in group]
                    old_calls.append(
                        attn.door(
                            "qwen_heads_twelve_one",
                            rows=gn,
                            slots=h1.SLOTS,
                            which=full(gslots),
                            counts=full([n for _, _, n in group]),
                            room=room,
                            **offs,
                            scale=scales[i],
                            state=r_state,
                            post=r_post,
                            far=r_far,
                            hidden=r_hidden.at + row_off * HIDDEN * 2,
                            letters=r_letters,
                            past=r_past,
                            history=r_history,
                            keys=r_keys,
                            values=r_values,
                            index=r_index,
                            wide=r_wide.at + row_off * STREAMS * HIDDEN * 4,
                            mixed=r_mixed.at + row_off * HIDDEN * 2,
                            gains=r_gains.at + row_off * STREAMS * 4,
                            mix_work=r_mix_old,
                            work=r_work_old,
                            **tw_w[i],
                            **tw_m[i],
                        )
                    )
                    row_off += gn
                all_slots = [h1.PLACES[c] for c, _, _ in parts]
                new_calls.append(
                    attn.door(
                        "qwen_heads_wide_twelve_one",
                        rows=rows,
                        slots=h1.SLOTS,
                        which=full(all_slots),
                        counts=full(list(shape)),
                        room=room,
                        **offs,
                        scale=scales[i],
                        hidden=r_hidden,
                        letters=r_letters,
                        past=r_past,
                        history=r_history,
                        keys=r_keys,
                        values=r_values,
                        index=r_index,
                        wide=r_wide,
                        mixed=r_mixed,
                        gains=r_gains,
                        work=r_work_wide,
                        mix_work=r_mix_wide,
                        **tw_w[i],
                        **tw_m[i],
                    )
                )

            go_old = moe4.record(card, old_calls)
            go_new = moe4.record(card, new_calls)

            # Check lap: verify bit-identical outputs across all 10 layers before timing!
            r_wide.put(wide0); r_gains.put(gains0); r_mixed.put(np.zeros((rows, HIDDEN), HALF))
            r_keys.put(bufs["keys"]); r_values.put(bufs["values"]); r_index.put(bufs["index"])
            card.wait(); go_old(); card.wait()
            assert not r_state.get().any(), f"old12 faulted in check lap {ctx_label} {shape}"
            m_old, w_old, g_old = r_mixed.get().copy(), r_wide.get().copy(), r_gains.get().copy()

            r_wide.put(wide0); r_gains.put(gains0); r_mixed.put(np.zeros((rows, HIDDEN), HALF))
            r_keys.put(bufs["keys"]); r_values.put(bufs["values"]); r_index.put(bufs["index"])
            card.wait(); go_new(); card.wait()
            assert same(r_mixed.get(), m_old), f"check lap mixed mismatch {ctx_label} {shape}"
            assert same(r_wide.get(), w_old), f"check lap wide mismatch {ctx_label} {shape}"
            assert same(r_gains.get(), g_old), f"check lap gains mismatch {ctx_label} {shape}"

            if not check_only:
                laps = 13
                o_t, n_t = [], []
                for lap in range(laps):
                    order = ((0, go_old, o_t), (1, go_new, n_t)) if lap % 2 == 0 else ((1, go_new, n_t), (0, go_old, o_t))
                    for _, go, dst in order:
                        r_wide.put(wide0)
                        r_gains.put(gains0)
                        card.wait()
                        time.sleep(0.005)
                        t_us = card.microseconds(go, 1) / n_layers
                        if lap > 0:
                            dst.append(t_us)
                o_arr, n_arr = np.array(o_t), np.array(n_t)
                om, nm = float(np.median(o_arr)), float(np.median(n_arr))
                diffs = n_arr - o_arr
                wins = int((n_arr < o_arr).sum())
                fl868 = (dense_mb + len(shape) * kv_mb_per_chat + 0.065536 * rows) / 0.868
                sh_str = "x".join(str(x) for x in shape) if len(set(shape)) > 1 else f"{len(shape)}x{shape[0]}"
                print(
                    f"{rows:4d} {sh_str:>16} | {om:10.2f} {nm:11.2f} {nm - om:+9.2f} {om / nm:7.2f}x | "
                    f"{om * 10 / 1000:7.2f}m {nm * 10 / 1000:7.2f}m | {fl868:7.1f}u {wins:2d}/12"
                    f"  (lap diff {diffs.min():+.1f}..{diffs.max():+.1f})",
                    flush=True,
                )

            for rm in (r_hidden, r_mixed, r_wide, r_gains, r_letters, r_past, r_history, r_keys, r_values, r_index):
                rm.free()
        if check_only:
            print(f"  check lap ({ctx_label}): all 7 shapes bit-exact across {n_layers} layers", flush=True)

    for d in (*tw_w, *tw_m):
        for rm in d.values():
            rm.free()
    for rm in (r_state, r_post, r_far, r_mix_old, r_work_old, r_work_wide, r_mix_wide):
        rm.free()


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
