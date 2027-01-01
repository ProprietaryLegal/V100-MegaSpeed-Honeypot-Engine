# SPDX-License-Identifier: Apache-2.0
"""qwen_heads_twelve.py LIBS DATA [--times]: check and time twelve-bit indexed attention + mixer on one card.

Check mode (3090):
  python3 kernels/test/qwen_heads_twelve.py build/NAME/ptx data
Time mode (V100):
  python3 kernels/test/qwen_heads_twelve.py build/NAME/sm --times data

Verifies:
1. Bit-for-bit equality between attention_qwen_heads_one (FP16) and attention_qwen_heads_twelve_one (12-bit)
   for 1..16 rows across near (first=100) and far (first=2108, index screening) chats on exact-12b weights.
2. Accuracy on raw tp1 layer 3 weights against FP16 and FP64.
3. Spoiled weight detection in matrix, last, mix_down, mix_up and invalid scale refusal.
4. --times: alternating FP16 vs 12-bit laps across all 10 distinct indexed layers (655 MB FP16 vs 492 MB 12b)
   at 1x1, 1x4, 1x8, and 2x8 (1K near and 4K far contexts).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

KERNELS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(KERNELS / p) for p in ("test", "links/tests", "experts/test", "attention/test")]
import qwen_delta_twelve as d12  # noqa: E402
import qwen_heads as h4  # noqa: E402
import qwen_heads_one as h1  # noqa: E402
import qwen_moe as moe4  # noqa: E402
from card import Card, Kind, Room  # noqa: E402
from qwen_letters import FLOAT, HALF, HIDDEN, MOST, ROWS, STREAMS, errors, mixed, rounded, same  # noqa: E402

INDEXED_LAYERS = tuple(i for i in range(40) if i % 4 == 3)
assert len(INDEXED_LAYERS) == 10


def heads_weights(pack: moe4.Pack, layer: int) -> dict[str, np.ndarray]:
    of = f"layers.{layer}.self_attn."
    matrix = pack.run([of + n for n in ("q_proj.weight", "k_proj.weight", "v_proj.weight", "indexer.index_qk_proj.weight")]).view(HALF).reshape(-1, HIDDEN)
    return {
        "matrix": matrix,
        "last": pack.half(of + "o_proj.weight"),
        "qnorm": pack.half(of + "q_norm.weight"),
        "knorm": pack.half(of + "k_norm.weight"),
        "iqnorm": pack.half(of + "indexer.q_layernorm.weight"),
        "iknorm": pack.half(of + "indexer.k_layernorm.weight"),
    }


def build_cache_and_letters(chats: list[dict[str, np.ndarray]], parts: list[tuple[int, int, int]]) -> tuple[dict[str, np.ndarray], int, dict[str, int]]:
    """Pack cache pages and slot letters for a batch of (chat_idx, first_row, n_rows)."""
    total_pages = sum((chats[c]["end"] + h1.LEAF - 1) // h1.LEAF + 2 for c, _, _ in parts)
    room = max(total_pages, 4) * h1.LEAF
    keys = np.zeros((room, h1.KV_HEADS, h1.WIDE), HALF)
    values = np.zeros((room, h1.KV_HEADS, h1.WIDE), HALF)
    index = np.zeros((room // h1.GROUP, h1.NARROW), HALF)
    past = np.zeros((h1.SLOTS, 3, h1.NARROW), HALF)
    max_pages = max((chats[c]["end"] + h1.LEAF - 1) // h1.LEAF for c, _, _ in parts)
    off_first = 0
    off_places = 16
    off_angles = 16 + ((ROWS * 4 + 15) // 16) * 16
    off_table = off_angles + ((ROWS * 2 * 64 * 4 + 15) // 16) * 16
    stride = off_table + ((max_pages * 4 + 15) // 16) * 16
    letters = np.zeros((h1.SLOTS, stride), np.uint8)
    next_page = 0
    for c_idx, r0, n in parts:
        c = chats[c_idx]
        slot = h1.PLACES[c_idx]
        pos0 = c["first"] + r0
        n_pages = (pos0 + n + h1.LEAF - 1) // h1.LEAF
        table = np.arange(next_page, next_page + n_pages, dtype=np.int32)
        next_page += n_pages
        # Fill cache up to pos0 (past words)
        for p in range(pos0):
            phys = int(table[p // h1.LEAF]) * h1.LEAF + (p % h1.LEAF)
            keys[phys] = c["keys"][p]
            values[phys] = c["values"][p]
        for g in range(pos0 // h1.GROUP):
            phys_g = int(table[(g * h1.GROUP) // h1.LEAF]) * h1.FOURS + ((g * h1.GROUP) % h1.LEAF) // h1.GROUP
            index[phys_g] = c["index"][g]
        tail_n = pos0 % h1.GROUP
        if tail_n:
            past[slot, :tail_n] = c["past"][:tail_n] if r0 == 0 else c["raw_sign"][r0 - tail_n : r0]
        places = np.array([int(table[(pos0 + r) // h1.LEAF]) * h1.LEAF + ((pos0 + r) % h1.LEAF) for r in range(n)], np.int32)
        letters[slot, off_first : off_first + 4] = np.array([pos0], np.int32).view(np.uint8)
        letters[slot, off_places : off_places + n * 4] = places.view(np.uint8)
        letters[slot, off_angles : off_angles + n * 2 * 64 * 4] = np.ascontiguousarray(c["angles"][r0 : r0 + n]).view(np.uint8).ravel()
        letters[slot, off_table : off_table + n_pages * 4] = table.view(np.uint8)
    bufs = {"keys": keys, "values": values, "index": index, "past": past, "letters": letters}
    offs = {"stride": stride, "first": off_first, "places": off_places, "angles": off_angles, "table": off_table}
    return bufs, room, offs


def run_heads_one(card: Card, attn: Kind, door_name: str, w_rooms: dict[str, Room], mix_rooms: dict[str, Room],
                  chats: list[dict[str, np.ndarray]], parts: list[tuple[int, int, int]],
                  scale: tuple[float, float, float, float] | None = None) -> dict[str, np.ndarray]:
    bufs, room, offs = build_cache_and_letters(chats, parts)
    slots = [h1.PLACES[c] for c, _, _ in parts]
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

    fields: dict[str, object] = dict(
        rows=rows, slots=h1.SLOTS, which=full(slots), counts=full([n for _, _, n in parts]), room=room, **offs,
        state=r_state, post=r_post, far=r_far, hidden=r_hidden, letters=r_letters, past=r_past, history=r_history,
        keys=r_keys, values=r_values, index=r_index, wide=r_wide, mixed=r_mixed, gains=r_gains,
        mix_work=r_mix_work, work=r_work, **w_rooms, **mix_rooms,
    )
    if scale is not None:
        fields["scale"] = scale
    try:
        attn.door(door_name, **fields)()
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
        for rm in (r_state, r_post, r_far, r_hidden, r_letters, r_past, r_history, r_keys, r_values, r_index, r_wide, r_mixed, r_gains, r_mix_work, r_work):
            rm.free()


def check(card: Card, libs: Path, data: Path) -> None:
    attn = Kind(card, libs, "attention")
    pack = moe4.Pack(data / "tp1/rank0.hpk")
    capture = data / "capture-129"
    w_raw = heads_weights(pack, 3)
    mix_raw = moe4.mixer(pack, "layers.3.mlp_hyper_connection")
    text = h4.Text(capture, w_raw)
    # Near chats + far chats (crossing 2048 index selection threshold)
    chats = [
        h1.chat_cache(text, 0, 100),
        h1.chat_cache(text, 17, 2108),
        h1.chat_cache(text, 31, 64),
        h1.chat_cache(text, 43, 2100),
        h1.chat_cache(text, 59, 25),
        h1.chat_cache(text, 71, 2050),
        h1.chat_cache(text, 83, 12),
        h1.chat_cache(text, 97, 2115),
    ]

    mat_ex, by_m = d12.settled_single(w_raw["matrix"])
    last_ex, by_l = d12.settled_single(w_raw["last"])
    dn_ex, by_d = d12.settled_single(mix_raw["down"])
    up_ex, by_u = d12.settled_single(mix_raw["up"])
    mat_c, _ = d12.encode_qwen(w_raw["matrix"])
    last_c, _ = d12.encode_qwen(w_raw["last"])
    dn_c, _ = d12.encode_qwen(mix_raw["down"])
    up_c, _ = d12.encode_qwen(mix_raw["up"])
    scales = tuple(float(2.0 ** (b - 3)) for b in (by_m, by_l, by_d, by_u))

    common_w = {k: Room(card, np.ascontiguousarray(w_raw[k])) for k in ("qnorm", "knorm", "iqnorm", "iknorm")}
    common_m = {"mix_norm": Room(card, np.ascontiguousarray(mix_raw["norm"])), "mix_block": Room(card, np.ascontiguousarray(mix_raw["block"]))}
    fp16_ex_w = common_w | {"matrix": Room(card, np.ascontiguousarray(mat_ex)), "last": Room(card, np.ascontiguousarray(last_ex))}
    fp16_ex_m = common_m | {"mix_down": Room(card, np.ascontiguousarray(dn_ex)), "mix_up": Room(card, np.ascontiguousarray(up_ex))}
    tw_w = common_w | {"matrix": Room(card, mat_c), "last": Room(card, last_c)}
    tw_m = common_m | {"mix_down": Room(card, dn_c), "mix_up": Room(card, up_c)}

    # 1. Bit-for-bit equality across 1..16 rows (near, far, mixed near+far, 8 chats x 2).
    cases = [
        [(0, 0, 1)], [(0, 0, 4)], [(0, 0, 8)],
        [(1, 0, 1)], [(1, 0, 5)], [(1, 0, 8)],
        [(0, 0, 8), (1, 0, 1)], [(0, 0, 8), (1, 0, 8)],
        [(c, 0, 2) for c in range(8)],
    ]
    for parts in cases:
        a = run_heads_one(card, attn, "qwen_heads_one", fp16_ex_w, fp16_ex_m, chats, parts)
        b = run_heads_one(card, attn, "qwen_heads_twelve_one", tw_w, tw_m, chats, parts, scale=scales)
        for k in ("mixed", "wide", "gains", "keys", "values", "index", "history"):
            assert same(b[k], a[k]), f"exact heads 12b != FP16 on {parts} field {k}"
    print(f"exact weights: 1..16 rows ({len(cases)} near/far/multi-chat shapes) bit-for-bit identical to FP16", flush=True)

    # 2. Raw tp1 weights vs FP16 and FP64 (near and far).
    fp16_raw_w = common_w | {"matrix": Room(card, np.ascontiguousarray(w_raw["matrix"])), "last": Room(card, np.ascontiguousarray(w_raw["last"]))}
    fp16_raw_m = common_m | {"mix_down": Room(card, np.ascontiguousarray(mix_raw["down"])), "mix_up": Room(card, np.ascontiguousarray(mix_raw["up"]))}
    for cid, label in ((0, "near-100"), (1, "far-2108")):
        r16 = run_heads_one(card, attn, "qwen_heads_one", fp16_raw_w, fp16_raw_m, chats, [(cid, 0, 8)])
        r12 = run_heads_one(card, attn, "qwen_heads_twelve_one", tw_w, tw_m, chats, [(cid, 0, 8)], scale=scales)
        want = mixed(chats[cid]["wide"], chats[cid]["gains"], h1.fp64_attend(text, chats[cid], w_raw["last"]), mix_raw)
        e16, e12 = errors(r16["mixed"], want["hidden"]), errors(r12["mixed"], want["hidden"])
        print(f"raw tp1 {label} 1x8: mixed err vs FP64: fp16={e16[0]:.3e} 12b={e12[0]:.3e} (rounded={rounded(want['hidden']):.3e})", flush=True)
        assert e12[0] <= max(e16[0] * 1.15, rounded(want["hidden"]))
        if cid == 0:
            ref_raw12 = r12

    # 3. Spoiled weight detection in matrix, last, mix_down, mix_up.
    for which, src in (("matrix", mat_c), ("last", last_c), ("mix_down", dn_c), ("mix_up", up_c)):
        bad = src.copy()
        bad[0, 0, 0, 0, 0] ^= np.uint32(1 << 13)
        r_bad = Room(card, bad)
        try:
            bw, bm = dict(tw_w), dict(tw_m)
            if which in bw:
                bw[which] = r_bad
            else:
                bm[which] = r_bad
            got_bad = run_heads_one(card, attn, "qwen_heads_twelve_one", bw, bm, chats, [(0, 0, 8)], scale=scales)
            changed = any(not same(got_bad[k], ref_raw12[k]) for k in ("mixed", "wide", "gains", "keys", "values"))
            assert changed, f"spoiled {which} was NOT caught!"
        finally:
            r_bad.free()
    print("spoiled weights: 1-bit corruption in matrix, last, mix_down, mix_up all caught", flush=True)

    # 4. Invalid scale refusal.
    for idx in range(4):
        bad_s = list(scales)
        bad_s[idx] = 0.0
        try:
            run_heads_one(card, attn, "qwen_heads_twelve_one", tw_w, tw_m, chats, [(0, 0, 1)], scale=tuple(bad_s))
            raise AssertionError(f"invalid scale {bad_s} accepted")
        except RuntimeError:
            pass
    print("invalid scale refusal: passed", flush=True)

    for rm in (*common_w.values(), *common_m.values(), fp16_ex_w["matrix"], fp16_ex_w["last"], fp16_ex_m["mix_down"], fp16_ex_m["mix_up"],
               tw_w["matrix"], tw_w["last"], tw_m["mix_down"], tw_m["mix_up"],
               fp16_raw_w["matrix"], fp16_raw_w["last"], fp16_raw_m["mix_down"], fp16_raw_m["mix_up"]):
        rm.free()


def bench(card: Card, libs: Path, data: Path) -> None:
    attn = Kind(card, libs, "attention")
    pack = moe4.Pack(data / "tp1/rank0.hpk")
    capture = data / "capture-129"
    text = h4.Text(capture, heads_weights(pack, 3))

    fp16_w, tw_w, fp16_m, tw_m, scales = [], [], [], [], []
    for layer in INDEXED_LAYERS:
        w = heads_weights(pack, layer)
        m = moe4.mixer(pack, f"layers.{layer}.mlp_hyper_connection")
        mc, bm = d12.encode_qwen(w["matrix"])
        lc, bl = d12.encode_qwen(w["last"])
        dc, bd = d12.encode_qwen(m["down"])
        uc, bu = d12.encode_qwen(m["up"])
        cw = {k: Room(card, np.ascontiguousarray(w[k])) for k in ("qnorm", "knorm", "iqnorm", "iknorm")}
        cm = {"mix_norm": Room(card, np.ascontiguousarray(m["norm"])), "mix_block": Room(card, np.ascontiguousarray(m["block"]))}
        fp16_w.append(cw | {"matrix": Room(card, np.ascontiguousarray(w["matrix"])), "last": Room(card, np.ascontiguousarray(w["last"]))})
        tw_w.append(cw | {"matrix": Room(card, mc), "last": Room(card, lc)})
        fp16_m.append(cm | {"mix_down": Room(card, np.ascontiguousarray(m["down"])), "mix_up": Room(card, np.ascontiguousarray(m["up"]))})
        tw_m.append(cm | {"mix_down": Room(card, dc), "mix_up": Room(card, uc)})
        scales.append(tuple(float(2.0 ** (b - 3)) for b in (bm, bl, bd, bu)))

    r_state = Room(card, np.zeros(256, np.uint8))
    r_post = Room(card, np.zeros(h1.POST1.itemsize, np.uint8))
    r_far = Room(card, np.zeros(h1.CHOICE1.itemsize, np.uint8))
    r_mix_work = Room(card, np.zeros(h1.MIX1.itemsize // 4, FLOAT))
    r_work = Room(card, np.zeros(h1.WORK1.itemsize // 4, np.uint32))

    for ctx_label, first_pos in (("1k near", 1000), ("4k far", 4096)):
        print(f"=== Cold Indexed Attention + Mixer ({len(INDEXED_LAYERS)} distinct layers, {ctx_label}) ===", flush=True)
        chats = [h1.chat_cache(text, 13 * c, first_pos) for c in range(2)]
        for chats_n, n in ((1, 1), (1, 4), (1, 8), (2, 8)):
            parts = [(c, 0, n) for c in range(chats_n)]
            bufs, room, offs = build_cache_and_letters(chats, parts)
            slots = [h1.PLACES[c] for c, _, _ in parts]
            rows = chats_n * n
            x0 = np.concatenate([chats[c]["x"][:n] for c in range(chats_n)], axis=0)
            wide0 = np.concatenate([chats[c]["wide"][:n] for c in range(chats_n)], axis=0)
            gains0 = np.concatenate([chats[c]["gains"][:n] for c in range(chats_n)], axis=0)
            full = lambda a: tuple(a) + (0,) * (h1.CHATS - len(a))  # noqa: E731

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

            def build(use_twelve: bool):
                calls = []
                for i in range(len(INDEXED_LAYERS)):
                    common = dict(rows=rows, slots=h1.SLOTS, which=full(slots), counts=full([n] * chats_n), room=room, **offs,
                                  state=r_state, post=r_post, far=r_far, hidden=r_hidden, letters=r_letters, past=r_past,
                                  history=r_history, keys=r_keys, values=r_values, index=r_index, wide=r_wide, mixed=r_mixed,
                                  gains=r_gains, mix_work=r_mix_work, work=r_work)
                    if use_twelve:
                        calls.append(attn.door("qwen_heads_twelve_one", scale=scales[i], **common, **tw_w[i], **tw_m[i]))
                    else:
                        calls.append(attn.door("qwen_heads_one", **common, **fp16_w[i], **fp16_m[i]))
                return moe4.record(card, calls)

            g16, g12 = build(False), build(True)
            laps = []
            for lap in range(17):
                row = [0.0, 0.0]
                for idx in ((0, 1) if lap % 2 == 0 else (1, 0)):
                    r_hidden.put(x0)
                    r_wide.put(wide0)
                    r_gains.put(gains0)
                    card.wait()
                    time.sleep(0.008)
                    row[idx] = card.microseconds((g16, g12)[idx], 1) / len(INDEXED_LAYERS)
                laps.append(row)
            laps = np.array(laps[1:])
            diff = laps[:, 1] - laps[:, 0]
            m16, m12 = float(np.median(laps[:, 0])), float(np.median(laps[:, 1]))
            wins = int((diff < 0).sum())
            print(f"heads {chats_n}x{n:1d} ({rows:2d}r): fp16={m16:7.2f} us/L  12b={m12:7.2f} us/L  "
                  f"diff={float(np.median(diff)):+7.2f} us/L ({100*(m12-m16)/m16:+5.1f}%, laps {diff.min():+.2f}..{diff.max():+.2f}, {wins}/16)", flush=True)
            assert not r_state.get().any(), f"fault in heads bench {ctx_label} {chats_n}x{n}"
            for rm in (r_hidden, r_mixed, r_wide, r_gains, r_letters, r_past, r_history, r_keys, r_values, r_index):
                rm.free()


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
