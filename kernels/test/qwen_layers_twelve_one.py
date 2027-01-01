# SPDX-License-Identifier: Apache-2.0
"""qwen_layers_twelve_one.py LIBS DATA [--times]: check and time twelve-bit joined Qwen4 round on one card.

Check mode (3090):
  python3 kernels/test/qwen_layers_twelve_one.py build/NAME/ptx data
Time mode (V100):
  python3 kernels/test/qwen_layers_twelve_one.py build/NAME/sm --times data

Verifies:
1. Bit-for-bit equality between round_qwen_layers_one (FP16) and round_qwen_layers_twelve_one (12-bit)
   on exact-12b weights across 1x1, 1x4, 1x8, 2x4, 4x4, two companies side-by-side, taps, and bare MoE.
2. Bit-for-bit equality between round_qwen_layers_twelve_one (walk) and separate twelve-bit launches on raw tp1.
3. Spoiled weight detection across Delta, Shared expert, and Mixer weights inside the walk, plus list validation.
4. --times: alternating FP16 round_qwen_layers_one vs 12-bit round_qwen_layers_twelve_one over 8 cold layers
   (TIME_LAYERS = 1,2,4,5,6,8,9,10) at 1x1, 1x4, 1x8, 2x4, 4x4 (and 2 companies 1x8+1x8).
"""
from __future__ import annotations

import argparse
import ctypes as C
import sys
import time
from pathlib import Path

import numpy as np

KERNELS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(KERNELS / p) for p in ("test", "links/tests", "experts/test", "state", "round/test")]
import qwen_delta_test as delta4  # noqa: E402
import qwen_delta_twelve as d12  # noqa: E402
import qwen_layers_one as l1  # noqa: E402
import qwen_moe as moe4  # noqa: E402
import qwen_moe_twelve as m12  # noqa: E402
from card import Card, Kind, Room  # noqa: E402
from qwen_letters import FLOAT, HALF, HIDDEN, MOST, ROWS, STREAMS, errors, same  # noqa: E402

CHECK_LAYERS = (1, 2, 4)
TIME_LAYERS = l1.TIME_LAYERS  # (1, 2, 4, 5, 6, 8, 9, 10)
NUMBER = {
    "state_qwen_delta_one": 4,
    "experts_qwen_moe_one": 5,
    "draft_sized_tap": 3,
    "state_qwen_delta_twelve_one": 6,
    "experts_qwen_moe_twelve_one": 7,
}


class Libs12:
    def __init__(self, card: Card, folder: Path) -> None:
        self.card = card
        self.kinds = {k: Kind(card, folder, k) for k in ("state", "experts", "draft", "round")}
        self.list = self.kinds["round"].lib.round_qwen_layers_list
        self.list.argtypes, self.list.restype = (C.c_void_p, C.c_int32, C.c_void_p, C.c_int32), l1.Taken

    def form(self, name: str, **fields: object) -> tuple[str, C.Structure]:
        kind = self.kinds[name.split("_")[0]]
        form = kind.forms[name]
        missing = {f for f, _ in form._fields_} ^ set(fields)
        assert not missing, (name, missing)
        given = form()
        for f, ty in form._fields_:
            v = fields[f]
            setattr(given, f, v.at if isinstance(v, Room) else ty(*v) if isinstance(v, tuple) else v)
        return name, given

    def go(self, call: tuple[str, C.Structure]) -> None:
        kind = self.kinds[call[0].split("_")[0]]
        door = getattr(kind.lib, call[0])
        door.argtypes = [C.c_void_p, C.c_void_p]
        kind.said(door(C.byref(call[1]), self.card.queue))

    def join(self, calls: list[tuple[str, C.Structure]], room: int | None = None) -> tuple[l1.Taken, np.ndarray]:
        plan = (l1.Launch * len(calls))(*(l1.Launch(NUMBER[n], C.addressof(g)) for n, g in calls))
        room = 4 * len(calls) if room is None else room
        steps = np.zeros((room + 5, 48), np.uint32)[1:]
        steps = steps.reshape(-1)[-steps.ctypes.data % 16 // 4 :][: (room + 1) * 48].reshape(-1, 48)
        steps[room:] = 0xA5A5A5A5
        taken = self.list(plan, len(calls), steps.ctypes.data, room)
        assert taken.steps <= room and (steps[room:] == 0xA5A5A5A5).all(), "list wrote behind its room"
        return taken, steps[: taken.steps].copy()


def encode_layers(card: Card, pack: moe4.Pack, layers: tuple[int, ...], exact_fp16: bool, router: int | None = None):
    """Build paired FP16 and 12-bit weight dicts for `layers`. If exact_fp16, FP16 holds settled_single weights."""
    small = lambda v: Room(card, np.ascontiguousarray(v))  # noqa: E731
    fp16_of: dict[tuple[str, int], dict[str, Room]] = {}
    tw_of: dict[tuple[str, int], dict[str, object]] = {}
    owned: list[Room] = []

    def keep(arr: np.ndarray) -> Room:
        rm = small(arr)
        owned.append(rm)
        return rm

    def mix_pair(name: str):
        m = moe4.mixer(pack, name)
        rn, rb = keep(m["norm"]), keep(m["block"])
        dc, bd = d12.encode_qwen(m["down"])
        uc, bu = d12.encode_qwen(m["up"])
        if exact_fp16:
            d16, _ = d12.settled_single(m["down"])
            u16, _ = d12.settled_single(m["up"])
        else:
            d16, u16 = m["down"], m["up"]
        m16 = {"mix_norm": rn, "mix_block": rb, "mix_down": keep(d16), "mix_up": keep(u16)}
        m12_d = {"mix_norm": rn, "mix_block": rb, "mix_down": keep(dc), "mix_up": keep(uc)}
        return m16, m12_d, (float(2.0 ** (bd - 3)), float(2.0 ** (bu - 3)))

    for i in layers:
        dw = delta4.weights(pack, i)
        mc, bm = d12.encode_qwen(dw["matrix"])
        lc, bl = d12.encode_qwen(dw["last"])
        if exact_fp16:
            m16_w, _ = d12.settled_single(dw["matrix"])
            l16_w, _ = d12.settled_single(dw["last"])
        else:
            m16_w, l16_w = dw["matrix"], dw["last"]
        d_common = {k: keep(dw[k]) for k in ("conv", "decay", "bias", "norm")}
        fm16, fm12, (smd, smu) = mix_pair(f"layers.{i}.mlp_hyper_connection")
        fp16_of["state", i] = d_common | {"matrix": keep(m16_w), "last": keep(l16_w)} | fm16
        tw_of["state", i] = d_common | {"matrix": keep(mc), "last": keep(lc), "scale": (float(2.0 ** (bm - 3)), float(2.0 ** (bl - 3)), smd, smu)} | fm12

        ew_raw = l1.moe_weights_one(card, pack, i, router)
        owned.extend(ew_raw.values())
        base = f"layers.{i}.mlp."
        rg = pack.half(base + "shared_expert.gate_proj.weight")
        ru = pack.half(base + "shared_expert.up_proj.weight")
        rd = pack.half(base + "shared_expert.down_proj.weight")
        gc, bg = m12.encode_shared_up(rg)
        uc, bu = m12.encode_shared_up(ru)
        dc, bd = m12.encode_shared_down(rd)
        e_common = {k: ew_raw[k] for k in ("router", "bypass", "w13", "s13", "g13", "w2", "s2", "g2")}
        am16, am12, (amd, amu) = mix_pair(f"layers.{i + 1}.attn_hyper_connection")
        if exact_fp16:
            g16, _ = d12.settled_single(rg)
            u16, _ = d12.settled_single(ru)
            d16, _ = d12.settled_single(rd)
            fp16_of["experts", i] = e_common | {"gate": keep(g16), "up": keep(u16), "down": keep(d16)} | am16
        else:
            fp16_of["experts", i] = ew_raw | am16
        tw_of["experts", i] = (
            e_common
            | {"gate": keep(gc), "up": keep(uc), "down": keep(dc),
               "scale": (float(2.0 ** (bg - 3)), float(2.0 ** (bu - 3)), float(2.0 ** (bd - 3)), amd, amu)}
            | am12
        )
    return fp16_of, tw_of, owned


class World12:
    def __init__(self, card: Card, layers: tuple[int, ...], start: dict[str, np.ndarray]) -> None:
        self.card = card
        room = lambda *shape, kind=FLOAT: Room(card, np.zeros(shape, kind))  # noqa: E731
        self.state, self.pending = room(256, kind=np.uint8), room(l1.SLOTS, 4, kind=np.uint32)
        self.rows = {
            "wide": room(l1.COMPANIES * MOST, STREAMS, HIDDEN),
            "gains": room(l1.COMPANIES * MOST, STREAMS),
            "hidden": room(l1.COMPANIES * MOST, HIDDEN, kind=HALF),
        }
        self.taps = room(l1.COMPANIES * MOST, 5, HIDDEN, kind=HALF)
        self.own = [{
            "post": room(l1.POST1.itemsize, kind=np.uint8),
            "mix_work": room(l1.WORK1.itemsize // 4),
            "states": room(l1.DWORK1.itemsize // 4, kind=np.uint32),
            "work": room(352, kind=np.uint32),
            "scores": room(MOST, 3, 32, 4),
            "middle": room(129, 16, 64, 8, kind=HALF),
        } for _ in range(l1.COMPANIES)]
        self.of = {
            i: {
                "before": Room(card, start["before"].copy()),
                "tail": Room(card, start["tail"].copy()),
                "tapes": room(l1.SLOTS, l1.STRIDE1, kind=np.uint8),
            }
            for i in layers
        }
        self.list = room(256, 48, kind=np.uint32)
        self.counts = room(256, kind=np.uint32)

    def begin(self, x: np.ndarray, wide: np.ndarray, gains: np.ndarray, pending: np.ndarray, start: dict[str, np.ndarray]) -> None:
        self.rows["hidden"].put(np.ascontiguousarray(x))
        self.rows["wide"].put(np.ascontiguousarray(wide))
        self.rows["gains"].put(np.ascontiguousarray(gains))
        self.pending.put(np.ascontiguousarray(pending))
        self.taps.put(np.zeros((l1.COMPANIES * MOST, 5, HIDDEN), HALF))
        self.state.put(np.zeros(256, np.uint8))
        for own in self.own:
            for rm in own.values():
                rm.put(np.zeros(rm.bytes, np.uint8))
        for d in self.of.values():
            d["before"].put(start["before"])
            d["tail"].put(start["tail"])
            d["tapes"].put(np.zeros(d["tapes"].bytes, np.uint8))

    def call(self, libs: Libs12, wmap: dict, twelve: bool, kind: str, layer: int,
             chats: list[tuple[int, int]], company: int = 0, bare: bool = False) -> tuple[str, C.Structure]:
        own = self.own[company]
        rows = sum(n for _, n in chats)
        at = lambda rm, each: rm.at + company * MOST * each  # noqa: E731
        common = dict(
            rows=rows, state=self.state, post=own["post"],
            hidden=at(self.rows["hidden"], HIDDEN * 2),
            wide=at(self.rows["wide"], STREAMS * HIDDEN * 4),
            gains=at(self.rows["gains"], STREAMS * 4),
            mixed=0, mix_work=own["mix_work"],
        )
        w = dict(wmap[kind, layer])
        if kind == "state":
            slots = tuple(s for s, _ in chats) + (0,) * (l1.CHATS - len(chats))
            counts = tuple(n for _, n in chats) + (0,) * (l1.CHATS - len(chats))
            door = "state_qwen_delta_twelve_one" if twelve else "state_qwen_delta_one"
            return libs.form(door, slots=l1.SLOTS, which=slots, counts=counts, stride=l1.STRIDE1,
                             pending=self.pending, work=own["states"], **self.of[layer], **common, **w)
        if bare:
            for k in ("mix_norm", "mix_down", "mix_up", "mix_block"):
                w[k] = 0
        door = "experts_qwen_moe_twelve_one" if twelve else "experts_qwen_moe_one"
        return libs.form(door, work=own["work"], scores=own["scores"], middle=own["middle"], **common, **w)

    def tap(self, libs: Libs12, index: int, rows: int, company: int = 0) -> tuple[str, C.Structure]:
        return libs.form("draft_sized_tap", rows=rows, hidden=HIDDEN, tap=index,
                         input=self.rows["hidden"].at + company * MOST * HIDDEN * 2,
                         taps=self.taps.at + company * MOST * 5 * HIDDEN * 2)

    def run_walk(self, libs: Libs12, calls: list[tuple[str, C.Structure]], twelve: bool) -> l1.Taken:
        taken, steps = libs.join(calls)
        assert taken.launches == len(calls) and taken.cards == 1, (taken.launches, len(calls), taken.cards)
        assert taken.several == (1 if twelve else 0), f"expected several={int(twelve)}, got {taken.several}"
        whole = np.zeros((256, 48), np.uint32)
        whole[: len(steps)] = steps
        self.list.put(whole)
        door = "round_qwen_layers_twelve_one" if twelve else "round_qwen_layers_one"
        libs.go(libs.form(door, steps=taken.steps, second=taken.heads, rows=taken.rows, list=self.list, counts=self.counts))
        self.card.wait()
        assert not self.state.get().any(), f"{door} fault {self.state.get().view(np.uint32)[0]}"
        assert not self.counts.get().any(), f"{door} left counts non-zero"
        return taken

    def snapshot(self) -> dict[str, np.ndarray]:
        snap = {k: rm.get().copy() for k, rm in self.rows.items()}
        snap["taps"] = self.taps.get().copy()
        for i, d in self.of.items():
            snap[f"before_{i}"] = d["before"].get().copy()
            snap[f"tail_{i}"] = d["tail"].get().copy()
            snap[f"tapes_{i}"] = d["tapes"].get().copy()
        return snap

    def free(self) -> None:
        for rm in (self.state, self.pending, self.taps, self.list, self.counts, *self.rows.values()):
            rm.free()
        for own in self.own:
            for rm in own.values():
                rm.free()
        for d in self.of.values():
            for rm in d.values():
                rm.free()


def check(card: Card, libs: Libs12, pack: moe4.Pack, capture: Path) -> None:
    text = np.fromfile(capture / "multiply_half_rows.input.in", HALF).reshape(-1, HIDDEN)
    wide = np.fromfile(capture / "state_inject.wide.in", FLOAT).reshape(-1, STREAMS, HIDDEN)
    gains = np.fromfile(capture / "state_inject.gains.in", FLOAT).reshape(-1, STREAMS)
    start = {"before": np.zeros((l1.SLOTS, l1.HEADS, l1.WIDE, l1.WIDE), FLOAT), "tail": np.zeros((l1.SLOTS, l1.PAST, l1.MIXED), HALF)}
    x_init = np.concatenate([text[:MOST]] * l1.COMPANIES)
    w_init = np.concatenate([wide[:MOST]] * l1.COMPANIES)
    g_init = np.concatenate([gains[:MOST]] * l1.COMPANIES)
    pending = np.tile(np.array([l1.FRESH, 0, 0, 0], np.uint32), (l1.SLOTS, 1))

    # 1. Exact weights: bit-for-bit equality between FP16 walk and 12-bit walk across all shapes + 2 companies + taps.
    fp16_ex, tw_ex, owned_ex = encode_layers(card, pack, CHECK_LAYERS, exact_fp16=True)
    w16, w12 = World12(card, CHECK_LAYERS, start), World12(card, CHECK_LAYERS, start)
    shapes = [
        ("1x1", [[(l1.PLACES[0], 1)]]),
        ("1x4", [[(l1.PLACES[0], 4)]]),
        ("1x8", [[(l1.PLACES[0], 8)]]),
        ("2x4", [[(l1.PLACES[0], 4), (l1.PLACES[1], 4)]]),
        ("4x4", [[(l1.PLACES[c], 4) for c in range(4)]]),
        ("2comp 1x8+1x8", [[(l1.PLACES[0], 8)], [(l1.PLACES[1], 8)]]),
        ("2comp 2x4+2x4", [[(l1.PLACES[0], 4), (l1.PLACES[1], 4)], [(l1.PLACES[2], 4), (l1.PLACES[3], 4)]]),
    ]
    for label, comps in shapes:
        w16.begin(x_init, w_init, g_init, pending, start)
        w12.begin(x_init, w_init, g_init, pending, start)
        calls16, calls12 = [], []
        for ci, chats in enumerate(comps):
            rows_c = sum(n for _, n in chats)
            for idx, i in enumerate(CHECK_LAYERS):
                calls16.append(w16.call(libs, fp16_ex, False, "state", i, chats, ci))
                calls12.append(w12.call(libs, tw_ex, True, "state", i, chats, ci))
                if idx == 1:
                    calls16.append(w16.tap(libs, 0, rows_c, ci))
                    calls12.append(w12.tap(libs, 0, rows_c, ci))
                bare = (idx == len(CHECK_LAYERS) - 1 and label == "1x4")
                calls16.append(w16.call(libs, fp16_ex, False, "experts", i, chats, ci, bare=bare))
                calls12.append(w12.call(libs, tw_ex, True, "experts", i, chats, ci, bare=bare))
        t16 = w16.run_walk(libs, calls16, False)
        t12 = w12.run_walk(libs, calls12, True)
        assert (t12.steps, t12.heads, t12.rows) == (t16.steps, t16.heads, t16.rows)
        s16, s12 = w16.snapshot(), w12.snapshot()
        for k in s16:
            assert same(s12[k], s16[k]), f"exact walk 12b != FP16 on {label} field {k}"
    print(f"exact weights: {len(shapes)} shapes (1x1..4x4, 2 companies, taps, bare MoE) bit-for-bit identical to FP16 walk", flush=True)

    # 2. Raw tp1: 12-bit walk == separate 12-bit launches bit-for-bit, and close to FP16 walk.
    fp16_raw, tw_raw, owned_raw = encode_layers(card, pack, CHECK_LAYERS, exact_fp16=False)
    chats = [(l1.PLACES[0], 8)]
    w16.begin(x_init, w_init, g_init, pending, start)
    w12.begin(x_init, w_init, g_init, pending, start)
    calls16 = [w16.call(libs, fp16_raw, False, kind, i, chats, 0) for i in CHECK_LAYERS for kind in ("state", "experts")]
    calls12 = [w12.call(libs, tw_raw, True, kind, i, chats, 0) for i in CHECK_LAYERS for kind in ("state", "experts")]
    w16.run_walk(libs, calls16, False)
    w12.run_walk(libs, calls12, True)
    snap_raw16, snap_raw12 = w16.snapshot(), w12.snapshot()
    # Separate 12-bit launches
    w12.begin(x_init, w_init, g_init, pending, start)
    for c in [w12.call(libs, tw_raw, True, kind, i, chats, 0) for i in CHECK_LAYERS for kind in ("state", "experts")]:
        libs.go(c)
    card.wait()
    snap_sep12 = w12.snapshot()
    for k in snap_raw12:
        assert same(snap_raw12[k], snap_sep12[k]), f"raw tp1 12b walk != separate launches on {k}"
    eh, emax = errors(snap_raw12["hidden"][:8], snap_raw16["hidden"][:8])
    print(f"raw tp1 3-layer 1x8: 12b walk == separate bit-for-bit; 12b vs FP16 hidden diff={eh:.3e} (max={emax:.3e})", flush=True)
    assert eh < 2e-3, f"raw tp1 12b vs FP16 too far: {eh}"

    # 3. Spoiled weight detection inside the walk (1-bit flip in state.matrix, state.last, state.mix_down, moe.gate, moe.down, moe.mix_up).
    for kind, field in (("state", "matrix"), ("state", "last"), ("state", "mix_down"), ("experts", "gate"), ("experts", "down"), ("experts", "mix_up")):
        orig: Room = tw_raw[kind, CHECK_LAYERS[0]][field]
        arr = orig.get().copy()
        arr.view(np.uint32).ravel()[0] ^= np.uint32(1 << 13)
        r_bad = Room(card, arr)
        try:
            tw_bad = dict(tw_raw)
            tw_bad[kind, CHECK_LAYERS[0]] = dict(tw_raw[kind, CHECK_LAYERS[0]]) | {field: r_bad}
            w12.begin(x_init, w_init, g_init, pending, start)
            bad_calls = [w12.call(libs, tw_bad, True, k, i, chats, 0) for i in CHECK_LAYERS for k in ("state", "experts")]
            w12.run_walk(libs, bad_calls, True)
            assert not same(w12.snapshot()["hidden"][:8], snap_raw12["hidden"][:8]), f"spoiled {kind}.{field} not caught"
        finally:
            r_bad.free()
    print("spoiled weights: 1-bit flip in delta.{matrix,last,mix_down} and moe.{gate,down,mix_up} all caught", flush=True)

    # 4. List validation: refuse mixing FP16 & 12-bit in the same walk, and refuse invalid scale.
    s12 = w12.call(libs, tw_raw, True, "state", CHECK_LAYERS[0], chats, 0)
    e16 = w12.call(libs, fp16_raw, False, "experts", CHECK_LAYERS[0], chats, 0)
    taken_mix, _ = libs.join([s12, e16])
    assert taken_mix.launches == 1 and taken_mix.several == 1, f"mixed FP16+12b should stop at 1, got {taken_mix.launches}"
    tw_zero = dict(tw_raw)
    tw_zero["state", CHECK_LAYERS[0]] = dict(tw_raw["state", CHECK_LAYERS[0]]) | {"scale": (0.0, 1.0, 1.0, 1.0)}
    taken_bad, _ = libs.join([w12.call(libs, tw_zero, True, "state", CHECK_LAYERS[0], chats, 0)])
    assert taken_bad.launches == 0, "invalid scale accepted by round_qwen_layers_list"
    print("list validation: mixed FP16/12b split and invalid scale refused", flush=True)

    w16.free()
    w12.free()
    for rm in (*owned_ex, *owned_raw):
        rm.free()


def bench(card: Card, libs: Libs12, pack: moe4.Pack, capture: Path) -> None:
    text = np.fromfile(capture / "multiply_half_rows.input.in", HALF).reshape(-1, HIDDEN)
    wide = np.fromfile(capture / "state_inject.wide.in", FLOAT).reshape(-1, STREAMS, HIDDEN)
    gains = np.fromfile(capture / "state_inject.gains.in", FLOAT).reshape(-1, STREAMS)
    start = {"before": np.zeros((l1.SLOTS, l1.HEADS, l1.WIDE, l1.WIDE), FLOAT), "tail": np.zeros((l1.SLOTS, l1.PAST, l1.MIXED), HALF)}
    x_init = np.concatenate([text[:MOST]] * l1.COMPANIES)
    w_init = np.concatenate([wide[:MOST]] * l1.COMPANIES)
    g_init = np.concatenate([gains[:MOST]] * l1.COMPANIES)

    fp16_raw, tw_raw, owned = encode_layers(card, pack, TIME_LAYERS, exact_fp16=False, router=1)

    configs = [
        ("1x1", [[(0, 1)]]),
        ("1x4", [[(0, 4)]]),
        ("1x8", [[(0, 8)]]),
        ("2x4", [[(0, 4), (1, 4)]]),
        ("4x4", [[(0, 4), (1, 4), (2, 4), (3, 4)]]),
        ("2c 1x8+1x8", [[(0, 8)], [(1, 8)]]),
    ]
    print(f"=== Cold Joined Round Walk ({len(TIME_LAYERS)} distinct Delta+MoE+2Mixer layers) ===", flush=True)
    for label, comps in configs:
        n_max = max(n for chats in comps for _, n in chats)
        pending = np.tile(np.array([min(n_max, 5), 0, 0, 0], np.uint32), (l1.SLOTS, 1))
        w16, w12 = World12(card, TIME_LAYERS, start), World12(card, TIME_LAYERS, start)
        w16.begin(x_init, w_init, g_init, pending, start)
        w12.begin(x_init, w_init, g_init, pending, start)
        calls16, calls12 = [], []
        for ci, chats in enumerate(comps):
            for i in TIME_LAYERS:
                calls16.append(w16.call(libs, fp16_raw, False, "state", i, chats, ci))
                calls16.append(w16.call(libs, fp16_raw, False, "experts", i, chats, ci))
                calls12.append(w12.call(libs, tw_raw, True, "state", i, chats, ci))
                calls12.append(w12.call(libs, tw_raw, True, "experts", i, chats, ci))
        t16, st16 = libs.join(calls16)
        t12, st12 = libs.join(calls12)
        assert t16.launches == len(calls16) and t12.launches == len(calls12) and t12.several == 1
        whole16, whole12 = np.zeros((256, 48), np.uint32), np.zeros((256, 48), np.uint32)
        whole16[: len(st16)], whole12[: len(st12)] = st16, st12
        w16.list.put(whole16)
        w12.list.put(whole12)
        g16 = moe4.record(card, [libs.kinds["round"].door("qwen_layers_one", steps=t16.steps, second=t16.heads,
                                                          rows=t16.rows, list=w16.list, counts=w16.counts)])
        g12 = moe4.record(card, [libs.kinds["round"].door("qwen_layers_twelve_one", steps=t12.steps, second=t12.heads,
                                                          rows=t12.rows, list=w12.list, counts=w12.counts)])
        laps = []
        for lap in range(17):
            row = [0.0, 0.0]
            for idx in ((0, 1) if lap % 2 == 0 else (1, 0)):
                card.wait()
                time.sleep(0.008)
                row[idx] = card.microseconds((g16, g12)[idx], 1) / len(TIME_LAYERS)
            laps.append(row)
        laps = np.array(laps[1:])
        diff = laps[:, 1] - laps[:, 0]
        med16, med12 = float(np.median(laps[:, 0])), float(np.median(laps[:, 1]))
        wins = int((diff < 0).sum())
        rows_tot = sum(n for chats in comps for _, n in chats)
        print(f"{label:10s} ({rows_tot:2d}r): fp16={med16:7.2f} us/L  12b={med12:7.2f} us/L  "
              f"diff={float(np.median(diff)):+7.2f} us/L ({100*(med12-med16)/med16:+5.1f}%, laps {diff.min():+.2f}..{diff.max():+.2f}, {wins}/16)", flush=True)
        assert not w16.state.get().any() and not w12.state.get().any(), f"fault in bench {label}"
        w16.free()
        w12.free()
    for rm in owned:
        rm.free()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("libs", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("--times", action="store_true")
    args = p.parse_args()
    card = Card(0)
    print(card.name, flush=True)
    libs = Libs12(card, args.libs)
    pack = moe4.Pack(args.data / "tp1/rank0.hpk")
    capture = args.data / "capture-129"
    if args.times:
        bench(card, libs, pack, capture)
    else:
        check(card, libs, pack, capture)
        print("PASS")


if __name__ == "__main__":
    main()
