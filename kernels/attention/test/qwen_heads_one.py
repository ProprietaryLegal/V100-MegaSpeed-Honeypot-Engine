# SPDX-License-Identifier: Apache-2.0
"""qwen_heads_one.py LIBS DATA [--times]: one-card Qwen4 indexed attention + mixer, held against FP64 and old doors."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

KERNELS = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(KERNELS / p) for p in ("test", "links/tests", "experts/test", "attention/test")]
import qwen_heads as h4  # noqa: E402
from card import Card, Kind, Room  # noqa: E402
from qwen_letters import FLOAT, HALF, HIDDEN, INNER, MOST, PARTS, ROWS, STREAMS, errors, mixed, rounded, same  # noqa: E402
from qwen_moe import Pack, mixer, record  # noqa: E402

HEADS, KV_HEADS, VALUES, COLUMNS = 16, 2, 4096, 9856
WIDE, NARROW, ASKS, LEAF, GROUP, CHOSEN, SHARES = 256, 128, 4, 16, 4, 512, 64
FOURS, LEVELS, BINS, CLOSE, PAGES = LEAF // GROUP, 7, 256, 256, 32768
CHATS, SLOTS = 8, 9
PLACES = [3, 0, 8, 5, 1, 7, 2, 6]

LETTER1 = np.dtype([
    ("sums", HALF, (PARTS, MOST, HIDDEN // PARTS)),
    ("hidden", HALF, (HIDDEN // 8, MOST, 8)),
    ("inner", HALF, (MOST, INNER)),
    ("gains", FLOAT, (STREAMS, MOST)),
    ("spare", np.uint32, 64),
])
POST1 = np.dtype([("page", np.uint32), ("spare", np.uint32, 63), ("pages", LETTER1, (3, 1))])
MIX1 = np.dtype([
    ("between", np.uint32, (2, MOST * 16 * (64 * 16 + 64 * 2))),
    ("size", FLOAT, (3, MOST, STREAMS)),
    ("ready", np.uint32, 3),
    ("spare", np.uint32, 13),
])
PAGE1 = np.dtype([("lines", FLOAT, (MOST, COLUMNS)), ("output", HALF, (MOST, VALUES))])
WORK1 = np.dtype([
    ("page", np.uint32), ("next", np.uint32), ("through", np.uint32),
    ("choice", np.uint32), ("counted", np.uint32), ("spare", np.uint32, 59),
    ("pages", PAGE1, 2),
    ("sums", FLOAT, (MOST, HEADS, SHARES, WIDE)),
    ("about", FLOAT, (MOST, HEADS, SHARES, 2)),
    ("counts", np.uint32, (MOST, BINS)),
    ("close", np.uint32, MOST),
    ("more", np.uint32, 48),
    ("scores", FLOAT, (MOST * (PAGES + 1), FOURS)),
])
BALLOT1 = np.dtype([
    ("counts", np.uint16, (LEVELS, 1, MOST, BINS)),
    ("close", np.uint64, (MOST, 1, CLOSE)),
    ("least", np.uint64, MOST),
    ("spare", np.uint32, 32),
])
CHOICE1 = np.dtype([("ballots", BALLOT1, 2), ("pages", np.uint8, (2, CHATS * PAGES, ROWS))])
assert POST1.itemsize == 419584 and MIX1.itemsize == 2360128
assert WORK1.itemsize == 26837760 and BALLOT1.itemsize == 90368 and CHOICE1.itemsize == 4375040


def chat_cache(text: h4.Text, begin: int, first: int, bent: str = "") -> dict[str, np.ndarray]:
    end = first + ROWS
    place = np.arange(end)
    src = (begin + place) % len(text.x)
    keys = text.turned(text.key[src], place).astype(HALF)  # [end, 2, 256]
    values = text.value[src].astype(HALF)                  # [end, 2, 256]
    sign = text.sign[src]
    whole = end // GROUP
    mean = sign[: whole * GROUP].astype(HALF).astype(np.float64).reshape(whole, GROUP, NARROW).mean(1)
    idx_k = text.turned(text.normed(mean, "iknorm"), np.arange(whole) * GROUP).astype(HALF)
    old = first // GROUP
    if bent == "alike":
        idx_k[:old] = idx_k[7]
    elif bent == "nothing":
        idx_k[:old] = 0
    elif bent == "few":
        idx_k[10:old] = -idx_k[10:old]
    return {
        "first": first, "end": end, "src": src,
        "x": text.x[src[first:]], "wide": text.wide[src[first:]], "gains": text.gains[src[first:]],
        "keys": keys, "values": values, "index": idx_k,
        "past": sign[first - first % GROUP : first].astype(HALF),
        "raw_sign": sign[first:].astype(HALF),
        "angles": np.stack([h4.turns(np.arange(first, end), text.theta), h4.turns(np.arange(first, end) // GROUP * GROUP, text.theta)], 1).astype(FLOAT),
    }


def fp64_attend(text: h4.Text, c: dict[str, np.ndarray], w_last: np.ndarray) -> np.ndarray:
    first, end = c["first"], c["end"]
    src = c["src"][first:]
    q = text.turned(text.query[src], np.arange(first, end))     # [8, 16, 256]
    gate = text.gate[src]                                        # [8, 16, 256]
    iq = text.turned(text.asks[src], np.arange(first, end))      # [8, 4, 128]
    keys = c["keys"].astype(np.float64)                          # [end, 2, 256]
    values = c["values"].astype(np.float64)                      # [end, 2, 256]
    idx = c["index"].astype(np.float64)                          # [whole, 128]
    out = np.zeros((ROWS, HEADS, WIDE), np.float64)
    for r in range(ROWS):
        pos = first + r
        if pos < (CHOSEN + 1) * GROUP - 1:
            seen = np.arange(pos + 1)
        else:
            whole = (pos + 1) // GROUP
            sc = np.maximum(iq[r] @ idx[:whole].T, 0.0).sum(0)
            order = np.argsort(-sc, kind="stable")[:CHOSEN]
            groups = np.sort(order)
            words = (groups[:, None] * GROUP + np.arange(GROUP)).ravel()
            tail = np.arange(whole * GROUP, pos + 1)
            seen = np.concatenate([words, tail])
        for h in range(HEADS):
            kv = h // 8
            s = (q[r, h] @ keys[seen, kv].T) / 16.0
            s -= s.max()
            p = np.exp(s)
            p /= p.sum()
            out[r, h] = (p @ values[seen, kv]) * gate[r, h]
    return out.reshape(ROWS, VALUES) @ w_last.astype(np.float64).T


def run_old_heads(card: Card, attn: Kind, mul: Kind, state: Kind, w_r: dict[str, Room], mix_r: dict[str, Room],
                  c: dict[str, np.ndarray], n: int) -> dict[str, np.ndarray]:
    first, end = c["first"], c["first"] + n
    pages = (end + LEAF - 1) // LEAF
    room = pages * LEAF
    keys = np.zeros((room, KV_HEADS, WIDE), HALF)
    values = np.zeros((room, KV_HEADS, WIDE), HALF)
    index = np.zeros((room // GROUP, NARROW), HALF)
    keys[:first], values[:first] = c["keys"][:first], c["values"][:first]
    index[: first // GROUP] = c["index"][: first // GROUP]
    past = np.zeros((GROUP - 1, NARROW), HALF)
    if first % GROUP:
        past[: first % GROUP] = c["past"]
    r_x = Room(card, np.ascontiguousarray(c["x"][:n]))
    r_proj = Room(card, np.zeros((n, COLUMNS), HALF))
    r_out = Room(card, np.zeros((n, VALUES), HALF))
    r_res = Room(card, np.zeros((n, HIDDEN), HALF))
    r_wide = Room(card, np.ascontiguousarray(c["wide"][:n]))
    r_gains = Room(card, np.ascontiguousarray(c["gains"][:n]))
    r_hid = Room(card, np.zeros((n, HIDDEN), HALF))
    r_scr = Room(card, np.zeros((n, 8192 + 256), FLOAT))
    r_first = Room(card, np.array([first], np.int32))
    r_places = Room(card, np.arange(first, end, dtype=np.int32))
    r_table = Room(card, np.arange(pages, dtype=np.int32))
    r_ang = Room(card, np.ascontiguousarray(c["angles"][:n]))
    r_past = Room(card, past)
    r_hist = Room(card, np.zeros((n, GROUP - 1, NARROW), HALF))
    r_k, r_v, r_idx = Room(card, keys), Room(card, values), Room(card, index)
    r_sc = Room(card, np.zeros((n, room // GROUP), FLOAT))
    r_ch = Room(card, np.zeros((n, CHOSEN), np.int32))
    r_sm = Room(card, np.zeros((n, 4608), FLOAT))
    mul.door("half_rows", rows=n, width=HIDDEN, columns=COLUMNS, input=r_x, matrix=w_r["matrix"], output=r_proj)()
    attn.door("indexed", rows=n, keep=n, pages=pages, slots=room, first=r_first, places=r_places, table=r_table,
              projected=r_proj, qnorm=w_r["qnorm"], knorm=w_r["knorm"], iqnorm=w_r["iqnorm"], iknorm=w_r["iknorm"],
              angles=r_ang, past=r_past, history=r_hist, keys=r_k, values=r_v, index=r_idx,
              scores=r_sc, chosen=r_ch, sums=r_sm, output=r_out)()
    mul.door("half_rows", rows=n, width=VALUES, columns=HIDDEN, input=r_out, matrix=w_r["last"], output=r_res)()
    state.door("add_mix", rows=n, result=r_res, wide=r_wide, gains=r_gains, hidden=r_hid, scratch=r_scr, **mix_r)()
    card.wait()
    res = {"hidden": r_hid.get(), "wide": r_wide.get(), "gains": r_gains.get(),
           "keys": r_k.get()[first:end], "values": r_v.get()[first:end],
           "index": r_idx.get()[first // GROUP : end // GROUP], "history": r_hist.get()}
    for rm in (r_x, r_proj, r_out, r_res, r_wide, r_gains, r_hid, r_scr, r_first, r_places, r_table, r_ang, r_past, r_hist, r_k, r_v, r_idx, r_sc, r_ch, r_sm):
        rm.free()
    return res


class HeadsWorld:
    def __init__(self, card: Card, attn: Kind, w_r: dict[str, Room], mix_r: dict[str, Room], chats: list[dict[str, np.ndarray]]) -> None:
        self.card, self.attn, self.w_r, self.mix_r, self.chats = card, attn, w_r, mix_r, chats
        self.pages_per_chat = [(c["end"] + LEAF - 1) // LEAF for c in chats]
        total_pages = sum(self.pages_per_chat) + 4
        self.room = total_pages * LEAF
        keys = np.full((self.room, KV_HEADS, WIDE), np.nan, HALF)
        values = np.full((self.room, KV_HEADS, WIDE), np.nan, HALF)
        index = np.full((self.room // GROUP, NARROW), np.nan, HALF)
        past = np.zeros((SLOTS, GROUP - 1, NARROW), HALF)

        # Layout letters per slot: first(16), places(32), angles(4096), table(max_pages*4 rounded to 16)
        max_p = max(self.pages_per_chat)
        self.off_first = 0
        self.off_places = 16
        self.off_angles = 48
        self.off_table = 48 + ROWS * 128 * 4
        self.stride = (self.off_table + max_p * 4 + 15) // 16 * 16
        letters = np.zeros((SLOTS, self.stride), np.uint8)
        self.bases: list[int] = []
        cursor = 0
        for ci, c in enumerate(chats):
            slot = PLACES[ci]
            p_cnt = self.pages_per_chat[ci]
            self.bases.append(cursor)
            first = c["first"]
            # Fill cached words strictly before `first`; leave [first..end) as NaN to catch any stale cache reads!
            for w in range(first):
                phys = (cursor + w // LEAF) * LEAF + w % LEAF
                keys[phys] = c["keys"][w]
                values[phys] = c["values"][w]
            for g in range(first // GROUP):
                phys_g = (cursor + g // FOURS) * FOURS + g % FOURS
                index[phys_g] = c["index"][g]
            if first % GROUP:
                past[slot, : first % GROUP] = c["past"]
            letters[slot, self.off_first : self.off_first + 4] = np.array([first], np.int32).view(np.uint8)
            places = np.array([(cursor + (first + r) // LEAF) * LEAF + (first + r) % LEAF for r in range(ROWS)], np.int32)
            letters[slot, self.off_places : self.off_places + ROWS * 4] = places.view(np.uint8)
            letters[slot, self.off_angles : self.off_angles + ROWS * 128 * 4] = c["angles"].ravel().view(np.uint8)
            table = np.arange(cursor, cursor + p_cnt, dtype=np.int32)
            letters[slot, self.off_table : self.off_table + p_cnt * 4] = table.view(np.uint8)
            cursor += p_cnt

        self.keys_init, self.values_init, self.index_init = keys, values, index
        self.keys = Room(card, keys.copy())
        self.values = Room(card, values.copy())
        self.index = Room(card, index.copy())
        self.letters = Room(card, letters)
        self.past = Room(card, past)
        self.history = Room(card, np.zeros((SLOTS, ROWS, GROUP - 1, NARROW), HALF))
        self.state = Room(card, np.zeros(256, np.uint8))
        self.post = Room(card, np.zeros(POST1.itemsize, np.uint8))
        self.far = Room(card, np.zeros(CHOICE1.itemsize, np.uint8))
        self.work = Room(card, np.zeros(WORK1.itemsize // 4, np.uint32))
        self.mix_work = Room(card, np.zeros(MIX1.itemsize // 4, FLOAT))
        self.hidden = Room(card, np.zeros((MOST, HIDDEN), HALF))
        self.wide = Room(card, np.zeros((MOST, STREAMS, HIDDEN), FLOAT))
        self.gains = Room(card, np.zeros((MOST, STREAMS), FLOAT))

    def free(self) -> None:
        for r in (self.keys, self.values, self.index, self.letters, self.past, self.history,
                  self.state, self.post, self.far, self.work, self.mix_work, self.hidden, self.wide, self.gains):
            r.free()

    def run(self, parts: list[tuple[int, int]]) -> dict[str, np.ndarray]:
        # parts: list of (chat_index, count)
        self.keys.put(self.keys_init)
        self.values.put(self.values_init)
        self.index.put(self.index_init)
        self.history.put(np.zeros((SLOTS, ROWS, GROUP - 1, NARROW), HALF))
        xs = np.concatenate([self.chats[ci]["x"][:n] for ci, n in parts])
        wds = np.concatenate([self.chats[ci]["wide"][:n] for ci, n in parts])
        gns = np.concatenate([self.chats[ci]["gains"][:n] for ci, n in parts])
        rows = len(xs)
        pad = lambda a: np.concatenate([a, np.zeros((MOST - rows, *a.shape[1:]), a.dtype)])  # noqa: E731
        self.hidden.put(pad(xs))
        self.wide.put(pad(wds))
        self.gains.put(pad(gns))
        which = tuple(PLACES[ci] for ci, _ in parts) + (0,) * (CHATS - len(parts))
        counts = tuple(n for _, n in parts) + (0,) * (CHATS - len(parts))
        self.attn.door(
            "qwen_heads_one", rows=rows, slots=SLOTS, which=which, counts=counts, room=self.room,
            stride=self.stride, first=self.off_first, places=self.off_places, angles=self.off_angles, table=self.off_table,
            state=self.state, post=self.post, far=self.far, hidden=self.hidden,
            matrix=self.w_r["matrix"], qnorm=self.w_r["qnorm"], knorm=self.w_r["knorm"],
            iqnorm=self.w_r["iqnorm"], iknorm=self.w_r["iknorm"],
            letters=self.letters, past=self.past, history=self.history,
            keys=self.keys, values=self.values, index=self.index, last=self.w_r["last"],
            wide=self.wide, gains=self.gains, mixed=None, mix_work=self.mix_work, work=self.work,
            **{f"mix_{k}": v for k, v in self.mix_r.items()},
        )()
        self.card.wait()
        assert not self.state.get().any(), f"fault {self.state.get().view(np.uint32)[0]}"
        return {
            "hidden": self.hidden.get()[:rows],
            "wide": self.wide.get()[:rows],
            "gains": self.gains.get()[:rows],
            "keys": self.keys.get(),
            "values": self.values.get(),
            "index": self.index.get(),
            "history": self.history.get(),
        }


def check_all(libs: Path, data: Path) -> None:
    card = Card(0)
    print(card.name, flush=True)
    attn, mul, state = Kind(card, libs, "attention"), Kind(card, libs, "multiply"), Kind(card, libs, "state")
    pack = Pack(data / "tp1/rank0.hpk")
    w = h4.weights(pack, 3)
    mix = mixer(pack, "layers.3.mlp_hyper_connection")
    w_r = {k: Room(card, np.ascontiguousarray(v)) for k, v in w.items()}
    mix_r = {k: Room(card, v) for k, v in mix.items()}
    text = h4.Text(data / "capture-129", w)

    for label, spec in (("near", h4.NEAR), ("far", h4.FAR), ("bent", h4.BENT)):
        chats = [chat_cache(text, s[0], s[1], s[2] if len(s) > 2 else "") for s in spec]
        world = HeadsWorld(card, attn, w_r, mix_r, chats)
        # Judge each chat solo against FP64 (and old doors for near/far)
        solo = []
        for ci, c in enumerate(chats):
            res = world.run([(ci, ROWS)])
            ref_tot = fp64_attend(text, c, w["last"])
            ref_m = mixed(c["wide"], c["gains"], ref_tot, mix)
            eh, _ = errors(res["hidden"], ref_m["hidden"])
            ew, _ = errors(res["wide"], ref_m["wide"])
            if label != "bent":
                old = run_old_heads(card, attn, mul, state, w_r, mix_r, c, ROWS)
                eoh, _ = errors(old["hidden"], ref_m["hidden"])
                eow, _ = errors(old["wide"], ref_m["wide"])
                assert eh <= max(eoh * 1.15, rounded(ref_m["hidden"])), f"{label} chat {ci} hidden: new={eh:.3e} old={eoh:.3e}"
                assert ew <= max(eow * 1.15, 2e-4), f"{label} chat {ci} wide: new={ew:.3e} old={eow:.3e}"
            else:
                assert eh <= 5e-3 and ew <= 5e-3, f"{label} chat {ci}: eh={eh:.3e} ew={ew:.3e}"
            # Verify kept keys, values, newly ended group index keys, and raw index history
            base, first, end, slot = world.bases[ci], c["first"], c["end"], PLACES[ci]
            got_k = np.stack([res["keys"][(base + (first + r) // LEAF) * LEAF + (first + r) % LEAF] for r in range(ROWS)])
            got_v = np.stack([res["values"][(base + (first + r) // LEAF) * LEAF + (first + r) % LEAF] for r in range(ROWS)])
            assert errors(got_k, c["keys"][first:])[0] <= 2e-3, f"{label} chat {ci} keys"
            assert errors(got_v, c["values"][first:])[0] <= 2e-3, f"{label} chat {ci} values"
            new_groups = range(first // GROUP, end // GROUP)
            got_idx = np.stack([res["index"][(base + g // FOURS) * FOURS + g % FOURS] for g in new_groups]) if len(new_groups) else np.zeros((0, NARROW), HALF)
            got_hist = res["history"][slot].copy()
            for r in range(ROWS):
                open_ = (first + r + 1) % GROUP
                assert not got_hist[r, open_:].any(), f"{label} chat {ci} row {r} trailing history nonzero"
            if label != "bent":
                if len(new_groups):
                    ei, _ = errors(got_idx, c["index"][first // GROUP : end // GROUP])
                    eoi, _ = errors(old["index"], c["index"][first // GROUP : end // GROUP])
                    assert ei <= max(eoi * 1.15, 2e-3), f"{label} chat {ci} index: new={ei:.3e} old={eoi:.3e}"
                for r in range(ROWS):
                    open_ = (first + r + 1) % GROUP
                    if open_:
                        ehist, _ = errors(got_hist[r, :open_], old["history"][r, :open_])
                        assert ehist <= 2e-3, f"{label} chat {ci} row {r} history vs old: {ehist:.3e}"
            solo.append((res["hidden"].copy(), res["wide"].copy(), res["gains"].copy(), got_idx.copy(), got_hist.copy()))
        # Multi-chat bitwise invariance: 2x8 and 4x4 (and 8x2)
        for batch in ([(0, 8), (5, 8)], [(1, 4), (3, 4), (6, 4), (7, 4)], [(i, 2) for i in range(8)]):
            res = world.run(batch)
            at = 0
            for ci, n in batch:
                assert same(res["hidden"][at : at + n], solo[ci][0][:n]), f"{label} {batch} chat {ci} hidden mismatch"
                assert same(res["wide"][at : at + n], solo[ci][1][:n]), f"{label} {batch} chat {ci} wide mismatch"
                assert same(res["gains"][at : at + n], solo[ci][2][:n]), f"{label} {batch} chat {ci} gains mismatch"
                base, first, slot = world.bases[ci], chats[ci]["first"], PLACES[ci]
                n_groups = range(first // GROUP, (first + n) // GROUP)
                if len(n_groups):
                    g_idx = np.stack([res["index"][(base + g // FOURS) * FOURS + g % FOURS] for g in n_groups])
                    assert same(g_idx, solo[ci][3][: len(n_groups)]), f"{label} {batch} chat {ci} index mismatch"
                assert same(res["history"][slot, :n], solo[ci][4][:n]), f"{label} {batch} chat {ci} history mismatch"
                at += n
        # Untouched slot check
        assert not res["history"][4].any(), "untouched slot modified"
        world.free()
        print(f"{label}: 8 chats accurate vs FP64/old (incl. index & history) and bitwise invariant across 1x8, 2x8, 4x4, 8x2", flush=True)

    # Beyond 131,072 words with all cached scores alike (0): tests 16-bit saturating bin count (>32,767 groups in one bin) on one card.
    huge = [chat_cache(text, 13, 132096, "nothing"), chat_cache(text, 5, 121)]
    hw = HeadsWorld(card, attn, w_r, mix_r, huge)
    res0 = hw.run([(0, ROWS)])
    ref_tot = fp64_attend(text, huge[0], w["last"])
    ref_m = mixed(huge[0]["wide"], huge[0]["gains"], ref_tot, mix)
    eh, _ = errors(res0["hidden"], ref_m["hidden"])
    ew, _ = errors(res0["wide"], ref_m["wide"])
    assert eh <= 5e-3 and ew <= 5e-3, f"huge 132096-word nothing: eh={eh:.3e} ew={ew:.3e}"
    res_pair = hw.run([(0, 4), (1, 4)])
    assert same(res_pair["hidden"][:4], res0["hidden"][:4]), "huge chat 0 hidden mismatch beside chat 1"
    assert same(res_pair["wide"][:4], res0["wide"][:4]), "huge chat 0 wide mismatch beside chat 1"
    hw.free()
    print(f"huge (>131,072 words, >32,767 groups in one bin): accurate (eh={eh:.3e} ew={ew:.3e}) and bitwise invariant", flush=True)

    for d in (w_r, mix_r):
        for r in d.values():
            r.free()
    print("PASS")


def bench(libs: Path, data: Path) -> None:
    card = Card(0)
    print(card.name, flush=True)
    attn, mul, state = Kind(card, libs, "attention"), Kind(card, libs, "multiply"), Kind(card, libs, "state")
    pack = Pack(data / "tp1/rank0.hpk")
    attn_layers = (3, 7, 11, 15, 19, 23, 27, 31, 35, 39)
    ws = [({k: Room(card, np.ascontiguousarray(v)) for k, v in h4.weights(pack, L).items()},
           {k: Room(card, v) for k, v in mixer(pack, f"layers.{L}.mlp_hyper_connection").items()}) for L in attn_layers]
    text = h4.Text(data / "capture-129", h4.weights(pack, 3))
    for ctx in (1000, 30000):
        print(f"--- context {ctx} words, {len(attn_layers)} attention layers ---", flush=True)
        for chats, n in ((1, 1), (1, 4), (1, 8), (2, 4), (4, 4)):
            rows = chats * n
            c_list = [chat_cache(text, (i * 17) % len(text.x), ctx) for i in range(chats)]
            world = HeadsWorld(card, attn, ws[0][0], ws[0][1], c_list)
            which = tuple(PLACES[i] for i in range(chats)) + (0,) * (CHATS - chats)
            counts = tuple(n for _ in range(chats)) + (0,) * (CHATS - chats)
            new_calls = [
                attn.door("qwen_heads_one", rows=rows, slots=SLOTS, which=which, counts=counts, room=world.room,
                          stride=world.stride, first=world.off_first, places=world.off_places, angles=world.off_angles, table=world.off_table,
                          state=world.state, post=world.post, far=world.far, hidden=world.hidden,
                          matrix=w_r["matrix"], qnorm=w_r["qnorm"], knorm=w_r["knorm"], iqnorm=w_r["iqnorm"], iknorm=w_r["iknorm"],
                          letters=world.letters, past=world.past, history=world.history,
                          keys=world.keys, values=world.values, index=world.index, last=w_r["last"],
                          wide=world.wide, gains=world.gains, mixed=None, mix_work=world.mix_work, work=world.work,
                          **{f"mix_{k}": v for k, v in m_r.items()})
                for w_r, m_r in ws
            ]
            new_g = record(card, new_calls)
            r_proj = Room(card, np.zeros((rows, COLUMNS), HALF))
            r_out = Room(card, np.zeros((rows, VALUES), HALF))
            r_res = Room(card, np.zeros((rows, HIDDEN), HALF))
            r_scr = Room(card, np.zeros((rows, 8192 + 256), FLOAT))
            r_sc = Room(card, np.zeros((rows, world.room // GROUP), FLOAT))
            r_ch = Room(card, np.zeros((rows, CHOSEN), np.int32))
            r_sm = Room(card, np.zeros((rows, 4608), FLOAT))
            pages = (ctx + n + LEAF - 1) // LEAF
            old_calls = []
            for w_r, m_r in ws:
                old_calls.append(mul.door("half_rows", rows=rows, width=HIDDEN, columns=COLUMNS, input=world.hidden, matrix=w_r["matrix"], output=r_proj))
                for ci in range(chats):
                    slot = PLACES[ci]
                    off = world.letters.at + slot * world.stride
                    old_calls.append(attn.door(
                        "indexed", rows=n, keep=n, pages=pages, slots=world.room,
                        first=off + world.off_first, places=off + world.off_places, table=off + world.off_table,
                        projected=r_proj.at + ci * n * COLUMNS * 2, qnorm=w_r["qnorm"], knorm=w_r["knorm"],
                        iqnorm=w_r["iqnorm"], iknorm=w_r["iknorm"], angles=off + world.off_angles,
                        past=world.past.at + slot * (GROUP - 1) * NARROW * 2,
                        history=world.history.at + slot * ROWS * (GROUP - 1) * NARROW * 2,
                        keys=world.keys, values=world.values, index=world.index,
                        scores=r_sc, chosen=r_ch, sums=r_sm, output=r_out.at + ci * n * VALUES * 2))
                old_calls.append(mul.door("half_rows", rows=rows, width=VALUES, columns=HIDDEN, input=r_out, matrix=w_r["last"], output=r_res))
                old_calls.append(state.door("add_mix", rows=rows, result=r_res, wide=world.wide, gains=world.gains,
                                            hidden=world.hidden, scratch=r_scr, **m_r))
            old_g = record(card, old_calls)
            laps = []
            for lap in range(17):
                row = [0.0, 0.0]
                for i in ((0, 1) if lap % 2 == 0 else (1, 0)):
                    card.wait()
                    time.sleep(0.008)
                    row[i] = card.microseconds((old_g, new_g)[i], 1) / len(attn_layers)
                laps.append(row)
            laps = np.array(laps[1:])
            print(f"{chats}x{n} ({rows:2d}r): old={np.median(laps[:,0]):7.2f} us/L  new={np.median(laps[:,1]):7.2f} us/L", flush=True)
            assert not world.state.get().any()
            world.free()
            for rm in (r_proj, r_out, r_res, r_scr, r_sc, r_ch, r_sm):
                rm.free()


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--times"]
    do_times = "--times" in sys.argv[1:]
    libs, data = Path(args[0]), Path(args[1])
    if do_times:
        bench(libs, data)
    else:
        check_all(libs, data)
