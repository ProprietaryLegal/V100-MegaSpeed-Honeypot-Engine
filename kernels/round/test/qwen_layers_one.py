# SPDX-License-Identifier: Apache-2.0
"""qwen_layers_one.py LIBS DATA [--times]: one-card Qwen4 state layers, experts, mixer, and walk.

Check mode (3090):
  python3 kernels/round/test/qwen_layers_one.py build/NAME/ptx data
Time mode (V100):
  python3 kernels/round/test/qwen_layers_one.py build/NAME/sm --times data

Judges state_qwen_delta_one, experts_qwen_moe_one, state_qwen_mixer_one, state_qwen_settle_one,
and round_qwen_layers_one against FP64 and the old one-card doors on real tp1 weights and capture-129
states. Verifies bitwise row invariance across 1x1, 1x4, 1x8, 2x4, 4x4, 2x8 and two companies
side-by-side, untouched slot isolation, list validation, and planted faults.
--times benchmarks 1x1, 1x4, 1x8, 2x4 and 4x4 over 8 state layers by turns against the old doors."""
from __future__ import annotations

import argparse
import ctypes as C
import sys
import time
from pathlib import Path

import numpy as np

KERNELS = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(KERNELS / p) for p in ("test", "links/tests", "experts/test", "state")]
import qwen_delta_test as delta4  # noqa: E402
import qwen_moe as moe4  # noqa: E402
from card import Card, Kind, Room  # noqa: E402
from qwen_letters import FLOAT, HALF, HIDDEN, INNER, MOST, PARTS, ROWS, STREAMS, errors, mixed, rounded, same  # noqa: E402

WIDE, PAST, HEADS, KEYS, VALUES, MIXED = 128, 3, 32, 2048, 4096, 8192
CHATS, SLOTS, FRESH = 8, 9, 32
PLACES = [3, 0, 8, 5, 1, 7, 2, 6]
LAYERS = (1, 2, 4, 5, 6)
TIME_LAYERS = (1, 2, 4, 5, 6, 8, 9, 10)

LETTER1 = np.dtype([
    ("sums", HALF, (PARTS, MOST, HIDDEN // PARTS)),
    ("hidden", HALF, (HIDDEN // 8, MOST, 8)),
    ("inner", HALF, (MOST, INNER)),
    ("gains", FLOAT, (STREAMS, MOST)),
    ("spare", np.uint32, 64),
])
POST1 = np.dtype([("page", np.uint32), ("spare", np.uint32, 63), ("pages", LETTER1, (3, 1))])
WORK1 = np.dtype([
    ("between", np.uint32, (2, MOST * 16 * (64 * 16 + 64 * 2))),
    ("size", FLOAT, (3, MOST, STREAMS)),
    ("ready", np.uint32, 3),
    ("spare", np.uint32, 13),
])
TAPE1 = np.dtype([
    ("window", HALF, (PAST + ROWS, MIXED)),
    ("keys", FLOAT, (ROWS, KEYS)),
    ("rises", FLOAT, (ROWS, VALUES)),
    ("stays", FLOAT, (ROWS, HEADS)),
])
PAGE1 = np.dtype([
    ("mixed", FLOAT, (MOST, MIXED)),
    ("gates", FLOAT, (2, MOST, HEADS)),
    ("opened", FLOAT, (MOST, VALUES)),
    ("squares", FLOAT, (MOST, HEADS, 32)),
    ("output", HALF, (MOST, VALUES)),
])
DWORK1 = np.dtype([
    ("page", np.uint32),
    ("next", np.uint32),
    ("through", np.uint32),
    ("spare", np.uint32, 61),
    ("pages", PAGE1, 2),
])
assert LETTER1.itemsize == 139776 and POST1.itemsize == 419584 and WORK1.itemsize == 2360128
assert TAPE1.itemsize == 377856 and DWORK1.itemsize == 1974528
STRIDE1 = 2 * TAPE1.itemsize + 4096

# round_qwen_layers_list kind numbers (crates/doors/src/walk.rs)
NUMBER = {"state_qwen_delta_one": 4, "experts_qwen_moe_one": 5, "draft_sized_tap": 3}


class Launch(C.Structure):
    _fields_ = [("kind", C.c_int32), ("door", C.c_void_p)]


class Taken(C.Structure):
    _fields_ = [(name, C.c_int32) for name in ("launches", "steps", "heads", "cards", "several", "rows")]


class Libs:
    def __init__(self, card: Card, folder: Path) -> None:
        self.card = card
        self.kinds = {k: Kind(card, folder, k) for k in ("state", "experts", "multiply", "draft", "round")}
        self.list = self.kinds["round"].lib.round_qwen_layers_list
        self.list.argtypes, self.list.restype = (C.c_void_p, C.c_int32, C.c_void_p, C.c_int32), Taken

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

    def join(self, calls: list[tuple[str, C.Structure]], room: int | None = None) -> tuple[Taken, np.ndarray]:
        plan = (Launch * len(calls))(*(Launch(NUMBER[n], C.addressof(g)) for n, g in calls))
        room = 4 * len(calls) if room is None else room
        steps = np.zeros((room + 5, 48), np.uint32)[1:]
        steps = steps.reshape(-1)[-steps.ctypes.data % 16 // 4 :][: (room + 1) * 48].reshape(-1, 48)
        steps[room:] = 0xA5A5A5A5
        taken = self.list(plan, len(calls), steps.ctypes.data, room)
        assert taken.steps <= room and (steps[room:] == 0xA5A5A5A5).all(), "list wrote behind its room"
        return taken, steps[: taken.steps].copy()


def moe_weights_one(card: Card, pack: moe4.Pack, layer: int, router_of: int | None = None) -> dict[str, Room]:
    base = f"layers.{layer}.mlp."
    data = {
        "router": pack.half(f"layers.{layer if router_of is None else router_of}.mlp.gate.weight"),
        "bypass": pack.half(base + "shared_expert_gate.weight"),
        "gate": pack.half(base + "shared_expert.gate_proj.weight"),
        "up": pack.half(base + "shared_expert.up_proj.weight"),
        "down": pack.half(base + "shared_expert.down_proj.weight"),
    }
    for key, kinds in (("13", ("gate", "up")), ("2", ("down",))):
        many = moe4.names(layer, *kinds)
        data["w" + key], data["s" + key] = pack.run(many), pack.run([n + "_scale" for n in many])
        data["g" + key] = np.array([pack.tensors[n]["global_scale"] for n in many[:: len(kinds)]], FLOAT)
    return {k: Room(card, np.ascontiguousarray(v)) for k, v in data.items()}


def moe_expected_one(pack: moe4.Pack, layer: int, x: np.ndarray) -> np.ndarray:
    x64, base = x.astype(np.float64), f"layers.{layer}.mlp."
    wide = lambda n: pack.half(base + n + ".weight").astype(np.float64)  # noqa: E731
    score = x64 @ wide("gate").T
    ids = np.argsort(-score, 1, kind="stable")[:, :8]
    best = np.take_along_axis(score, ids, 1)
    share = np.exp(best - best[:, :1])
    share /= share.sum(1, keepdims=True)
    gain = 1 / (1 + np.exp(-x64 @ wide("shared_expert_gate")[0]))
    mid = moe4.silu(x64 @ wide("shared_expert.gate_proj").T) * (x64 @ wide("shared_expert.up_proj").T)
    total = gain[:, None] * (mid @ wide("shared_expert.down_proj").T)
    for e in np.unique(ids):
        gate, up, down = (pack.dense(f"{base}experts.{e}.{k}_proj.weight") for k in ("gate", "up", "down"))
        for r, j in np.argwhere(ids == e):
            total[r] += share[r, j] * (down @ (moe4.silu(gate @ x64[r]) * (up @ x64[r])))
    return total


def delta_expected_one(x: np.ndarray, past: np.ndarray, state: np.ndarray, weigh: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    ref = delta4.whole(x, past, state, weigh)
    ref["total"] = ref["output"] @ weigh["last"].astype(np.float64).T
    return ref


def run_old_delta(card: Card, libs: Libs, w: dict[str, Room], mix_w: dict[str, Room],
                  x: np.ndarray, wide: np.ndarray, gains: np.ndarray,
                  before: np.ndarray, past: np.ndarray) -> dict[str, np.ndarray]:
    n = len(x)
    r_x = Room(card, np.ascontiguousarray(x))
    r_proj = Room(card, np.zeros((n, 12352), HALF))
    r_out = Room(card, np.zeros((n, VALUES), HALF))
    r_res = Room(card, np.zeros((n, HIDDEN), HALF))
    r_wide = Room(card, np.ascontiguousarray(wide))
    r_gains = Room(card, np.ascontiguousarray(gains))
    r_hid = Room(card, np.zeros((n, HIDDEN), HALF))
    r_scr = Room(card, np.zeros((n, 8192 + 256), FLOAT))
    r_bef = Room(card, np.ascontiguousarray(before))
    r_past = Room(card, np.ascontiguousarray(past))
    r_hist = Room(card, np.zeros((n, PAST, MIXED), HALF))
    r_mat = Room(card, np.zeros((n, HEADS, WIDE, WIDE), FLOAT))
    libs.kinds["multiply"].door("half_rows", rows=n, width=HIDDEN, columns=12352, input=r_x, matrix=w["matrix"], output=r_proj)()
    libs.kinds["state"].door("delta", rows=n, keep=n, projected=r_proj, conv=w["conv"], decay=w["decay"], bias=w["bias"],
                             norm=w["norm"], past=r_past, before=r_bef, history=r_hist, matrices=r_mat, output=r_out, scratch=r_scr)()
    libs.kinds["multiply"].door("half_rows", rows=n, width=VALUES, columns=HIDDEN, input=r_out, matrix=w["last"], output=r_res)()
    libs.kinds["state"].door("add_mix", rows=n, result=r_res, wide=r_wide, gains=r_gains, hidden=r_hid, scratch=r_scr, **mix_w)()
    card.wait()
    res = {"hidden": r_hid.get(), "wide": r_wide.get(), "gains": r_gains.get(), "state": r_mat.get()[-1], "tail": r_hist.get()[-1]}
    for r in (r_x, r_proj, r_out, r_res, r_wide, r_gains, r_hid, r_scr, r_bef, r_past, r_hist, r_mat):
        r.free()
    return res


def run_old_moe(card: Card, libs: Libs, w: dict[str, Room], mix_w: dict[str, Room],
                x: np.ndarray, wide: np.ndarray, gains: np.ndarray) -> dict[str, np.ndarray]:
    n = len(x)
    r_x = Room(card, np.ascontiguousarray(x))
    r_w = Room(card, np.zeros(8 * n, FLOAT))
    r_perm = Room(card, np.zeros(8 * n, np.int32))
    r_ids = Room(card, np.zeros(8 * n, np.int32))
    r_off = Room(card, np.zeros(8 * n + 1, np.int32))
    r_mid = Room(card, np.zeros((8 * n, 512), HALF))
    r_part = Room(card, np.zeros((8 * n, HIDDEN), FLOAT))
    r_routed = Room(card, np.zeros((n, HIDDEN), FLOAT))
    r_res = Room(card, np.zeros((n, HIDDEN), HALF))
    r_wide = Room(card, np.ascontiguousarray(wide))
    r_gains = Room(card, np.ascontiguousarray(gains))
    r_hid = Room(card, np.zeros((n, HIDDEN), HALF))
    r_scr = Room(card, np.zeros((n, 8192 + 256), FLOAT))
    libs.kinds["experts"].door("direct", rows=n, hidden=r_x, router=w["router"], weights=r_w, perm=r_perm, ids=r_ids, offsets=r_off)()
    libs.kinds["experts"].door("skinny", rows=n, width=512, hidden=r_x, weights=r_w, perm=r_perm, ids=r_ids, offsets=r_off,
                               w13=w["w13"], s13=w["s13"], g13=w["g13"], w2=w["w2"], s2=w["s2"], g2=w["g2"],
                               middle=r_mid, partial=r_part, routed=r_routed)()
    libs.kinds["experts"].door("shared", rows=n, hidden=r_x, routed=r_routed, gate=w["gate"], up=w["up"], down=w["down"],
                               bypass=w["bypass"], middle=r_mid, result=r_res)()
    libs.kinds["state"].door("add_mix", rows=n, result=r_res, wide=r_wide, gains=r_gains, hidden=r_hid, scratch=r_scr, **mix_w)()
    card.wait()
    res = {"hidden": r_hid.get(), "wide": r_wide.get(), "gains": r_gains.get()}
    for r in (r_x, r_w, r_perm, r_ids, r_off, r_mid, r_part, r_routed, r_res, r_wide, r_gains, r_hid, r_scr):
        r.free()
    return res


class WeightsOne:
    def __init__(self, card: Card, pack: moe4.Pack, layers: tuple[int, ...] = LAYERS, router: int | None = None) -> None:
        small = lambda v: Room(card, np.ascontiguousarray(v))  # noqa: E731
        mixed_w = lambda name: {f"mix_{k}": Room(card, v) for k, v in moe4.mixer(pack, name).items()}  # noqa: E731
        self.of: dict[tuple[str, int], dict[str, Room]] = {}
        self.raw_delta: dict[int, dict[str, np.ndarray]] = {}
        for i in layers:
            dw = delta4.weights(pack, i)
            self.raw_delta[i] = dw
            self.of["state", i] = {k: small(v) for k, v in dw.items()} | mixed_w(f"layers.{i}.mlp_hyper_connection")
            self.of["experts", i] = moe_weights_one(card, pack, i, router) | mixed_w(f"layers.{i + 1}.attn_hyper_connection")


COMPANIES = 2


class WorldOne:
    def __init__(self, card: Card, weights: WeightsOne, start: dict[str, np.ndarray]) -> None:
        self.card, self.weights = card, weights
        room = lambda *shape, kind=FLOAT: Room(card, np.zeros(shape, kind))  # noqa: E731
        self.state, self.pending = room(256, kind=np.uint8), room(SLOTS, 4, kind=np.uint32)
        self.rows = {
            "wide": room(COMPANIES * MOST, STREAMS, HIDDEN),
            "gains": room(COMPANIES * MOST, STREAMS),
            "hidden": room(COMPANIES * MOST, HIDDEN, kind=HALF),
        }
        self.taps = room(COMPANIES * MOST, 5, HIDDEN, kind=HALF)
        self.own = [{
            "post": room(POST1.itemsize, kind=np.uint8),
            "mix_work": room(WORK1.itemsize // 4),
            "states": room(DWORK1.itemsize // 4, kind=np.uint32),
            "work": room(352, kind=np.uint32),
            "scores": room(MOST, 3, 32, 4),
            "middle": room(129, 16, 64, 8, kind=HALF),
        } for _ in range(COMPANIES)]
        self.of = {
            i: {
                "before": Room(card, start["before"].copy()),
                "tail": Room(card, start["tail"].copy()),
                "tapes": room(SLOTS, STRIDE1, kind=np.uint8),
            }
            for kind, i in weights.of if kind == "state"
        }
        self.list, self.counts = room(256, 48, kind=np.uint32), room(256, kind=np.uint32)

    def free(self) -> None:
        for r in (*self.rooms().values(), self.list, self.counts, self.pending):
            r.free()

    def rooms(self) -> dict[str, Room]:
        layers = {f"{k} of layer {i}": v for i, of in self.of.items() for k, v in of.items()}
        return {
            "faults": self.state, **self.rows, "taps": self.taps,
            **{f"{k} of company {i}": v for i, own in enumerate(self.own) for k, v in own.items()},
            **layers,
        }

    def begin(self, rows: np.ndarray, wide: np.ndarray, gains: np.ndarray, pending: np.ndarray) -> None:
        for r, v in ((self.rows["hidden"], rows), (self.rows["wide"], wide), (self.rows["gains"], gains), (self.pending, pending)):
            r.put(np.ascontiguousarray(v))

    def place(self, name: str, company: int) -> int:
        room = {**self.rows, "taps": self.taps}[name]
        return room.at + company * MOST * {"wide": STREAMS * HIDDEN * 4, "gains": STREAMS * 4, "hidden": HIDDEN * 2, "taps": 5 * HIDDEN * 2}[name]

    def call(self, libs: Libs, kind: str, layer: int, chats: list[tuple[int, int]], company: int = 0, bare: bool = False) -> tuple[str, C.Structure]:
        rows, own = sum(n for _, n in chats), self.own[company]
        common = {
            "rows": rows, "state": self.state, "post": own["post"], "mix_work": own["mix_work"],
            **{k: self.place(k, company) for k in self.rows}, "mixed": None, **self.weights.of[kind, layer],
        }
        if kind == "experts":
            common |= {k: None for k in common if bare and k.startswith("mix_") and k != "mix_work"}
            return libs.form("experts_qwen_moe_one", **common, **{k: own[k] for k in ("work", "scores", "middle")})
        full = lambda a: tuple(a) + (0,) * (CHATS - len(a))  # noqa: E731
        assert rows <= MOST
        return libs.form("state_qwen_delta_one", **common, **self.of[layer], work=own["states"],
                         pending=self.pending, slots=SLOTS, which=full([s for s, _ in chats]), counts=full([n for _, n in chats]), stride=STRIDE1)

    def mixer(self, libs: Libs, layer: int, rows: int, company: int = 0) -> tuple[str, C.Structure]:
        of = self.weights.of["experts", layer]
        return libs.form("state_qwen_mixer_one", rows=rows, incoming=1, seen=None, matrix=None, state=self.state,
                         post=self.own[company]["post"], work=self.own[company]["mix_work"],
                         **{k: self.place(k, company) for k in self.rows},
                         **{k: of[f"mix_{k}"] for k in ("norm", "down", "up", "block")})

    def tap(self, libs: Libs, number: int, rows: int, company: int = 0) -> tuple[str, C.Structure]:
        return libs.form("draft_sized_tap", hidden=HIDDEN, rows=rows, tap=number, input=self.place("hidden", company), taps=self.place("taps", company))

    def walk(self, libs: Libs, calls: list[tuple[str, C.Structure]]) -> int:
        many = 0
        while calls:
            taken, steps = libs.join(calls)
            assert taken.launches and taken.cards == 1, (taken.launches, taken.cards, libs.kinds["round"].why().decode())
            whole = np.zeros((256, 48), np.uint32)
            whole[: len(steps)] = steps
            self.card.wait()
            self.list.put(whole)
            libs.kinds["round"].door("qwen_layers_one", steps=taken.steps, second=taken.heads, rows=taken.rows, list=self.list, counts=self.counts)()
            calls, many = calls[taken.launches :], many + 1
        self.card.wait()
        assert not self.counts.get().any(), "walk counts left behind"
        return many


def check_accuracy_and_invariance(card: Card, libs: Libs, pack: moe4.Pack, capture: Path) -> None:
    text = np.fromfile(capture / "multiply_half_rows.input.in", HALF).reshape(-1, HIDDEN)
    wide_in = np.fromfile(capture / "state_inject.wide.in", FLOAT).reshape(-1, STREAMS, HIDDEN)
    gains_in = np.fromfile(capture / "state_inject.gains.in", FLOAT).reshape(-1, STREAMS)
    # Build real non-zero state behind the first 121 rows of capture-129 on layer 1.
    before_z = np.fromfile(capture / "state_delta.before.in", FLOAT).reshape(HEADS, WIDE, WIDE)
    past_z = np.fromfile(capture / "state_delta.past.in", HALF).reshape(PAST, MIXED)

    w_one = WeightsOne(card, pack, (1,))
    prefix = delta4.whole(text[:121], past_z, before_z, w_one.raw_delta[1], range(121, 122))
    before0 = prefix["states"][121].astype(FLOAT)
    past0 = prefix["window"][-PAST:].astype(HALF)
    tail_x, tail_wd, tail_gn = text[121:129], wide_in[121:129], gains_in[121:129]
    mix_mlp = moe4.mixer(pack, "layers.1.mlp_hyper_connection")
    mix_attn = moe4.mixer(pack, "layers.2.attn_hyper_connection")
    mix_mlp_r = {k: Room(card, v) for k, v in mix_mlp.items()}
    mix_attn_r = {k: Room(card, v) for k, v in mix_attn.items()}
    dw_r = {k: Room(card, np.ascontiguousarray(v)) for k, v in w_one.raw_delta[1].items()}
    mw_r = moe_weights_one(card, pack, 1)

    # Compute FP64 references once for all 8 rows (avoids 3x redundant CPU NVFP4 dequant and state recurrence).
    ref_d_all = delta_expected_one(tail_x, past0, before0, w_one.raw_delta[1])
    ref_m_all = moe_expected_one(pack, 1, tail_x)
    # 1. Judge state_qwen_delta_one and experts_qwen_moe_one against FP64 and old doors for n = 1, 4, 8
    solo_delta: dict[str, np.ndarray] = {}
    solo_moe: dict[str, np.ndarray] = {}
    for n in (1, 4, 8):
        x, wd, gn = tail_x[:n], tail_wd[:n], tail_gn[:n]
        old_d = run_old_delta(card, libs, dw_r, mix_mlp_r, x, wd, gn, before0, past0)
        ref_dm = mixed(wd, gn, ref_d_all["total"][:n], mix_mlp)

        start = {"before": np.broadcast_to(before0, (SLOTS, HEADS, WIDE, WIDE)).copy(),
                 "tail": np.broadcast_to(past0, (SLOTS, PAST, MIXED)).copy()}
        w = WorldOne(card, w_one, start)
        pend = np.full((SLOTS, 4), FRESH + 16, np.uint32)
        pad = lambda a: np.concatenate([a, np.zeros((COMPANIES * MOST - len(a), *a.shape[1:]), a.dtype)])  # noqa: E731
        w.begin(pad(x), pad(wd), pad(gn), pend)
        libs.go(w.call(libs, "state", 1, [(PLACES[0], n)]))
        card.wait()
        assert not w.state.get().any(), "delta fault"
        got_h, got_w, got_g = w.rows["hidden"].get()[:n], w.rows["wide"].get()[:n], w.rows["gains"].get()[:n]
        # Settle tape into before/tail and compare settled state against FP64 and old_d
        pend[PLACES[0], 0] = n  # n rows stayed in tape 0
        w.pending.put(pend)
        libs.kinds["state"].door("qwen_settle_one", layers=1, slots=SLOTS, slot=PLACES[0], stride=STRIDE1,
                                 pending=w.pending, tapes=w.of[1]["tapes"], before=w.of[1]["before"], tail=w.of[1]["tail"])()
        card.wait()
        got_s = w.of[1]["before"].get()[PLACES[0]]
        got_t = w.of[1]["tail"].get()[PLACES[0]]
        for key, got, old_v, want in (
            ("hidden", got_h, old_d["hidden"], ref_dm["hidden"]),
            ("wide", got_w, old_d["wide"], ref_dm["wide"]),
            ("state", got_s, old_d["state"], ref_d_all["states"][n]),
            ("tail", got_t, old_d["tail"], ref_d_all["window"][n : n + PAST]),
        ):
            e_new, _ = errors(got, want)
            e_old, _ = errors(old_v, want)
            bound = max(e_old * 1.15, rounded(want) if key in ("hidden", "tail") else 1e-4)
            assert e_new <= bound, f"delta n={n} {key}: new={e_new:.6g} old={e_old:.6g} bound={bound:.6g}"
        if n == 1:
            solo_delta = {"hidden": got_h[0].copy(), "wide": got_w[0].copy(), "gains": got_g[0].copy()}
        else:
            assert same(got_h[0], solo_delta["hidden"]) and same(got_w[0], solo_delta["wide"]) and same(got_g[0], solo_delta["gains"]), f"delta row 0 changed at n={n}"
        w.free()

        # Experts vs FP64 and old doors
        old_m = run_old_moe(card, libs, mw_r, mix_attn_r, x, wd, gn)
        ref_m = ref_m_all[:n]
        ref_mm = mixed(wd, gn, ref_m, mix_attn)
        w = WorldOne(card, w_one, start)
        w.begin(pad(x), pad(wd), pad(gn), pend)
        libs.go(w.call(libs, "experts", 1, [(PLACES[0], n)]))
        card.wait()
        assert not w.state.get().any(), "moe fault"
        got_h, got_w, got_g = w.rows["hidden"].get()[:n], w.rows["wide"].get()[:n], w.rows["gains"].get()[:n]
        moe_errs = []
        for key, got, old_v, want in (("hidden", got_h, old_m["hidden"], ref_mm["hidden"]), ("wide", got_w, old_m["wide"], ref_mm["wide"])):
            e_new, _ = errors(got, want)
            e_old, _ = errors(old_v, want)
            bound = max(e_old * 1.15, rounded(want) if key == "hidden" else 1e-4)
            assert e_new <= bound, f"moe n={n} {key}: new={e_new:.6g} old={e_old:.6g} bound={bound:.6g}"
            moe_errs.append(f"{key} new={e_new:.6g} old={e_old:.6g}")
        # Bare experts + standalone state_qwen_mixer_one must match fused bit-for-bit!
        w_bare = WorldOne(card, w_one, start)
        w_bare.begin(pad(x), pad(wd), pad(gn), pend)
        libs.go(w_bare.call(libs, "experts", 1, [(PLACES[0], n)], bare=True))
        libs.go(w_bare.mixer(libs, 1, n))
        card.wait()
        assert not w_bare.state.get().any()
        assert same(w_bare.rows["hidden"].get()[:n], got_h) and same(w_bare.rows["wide"].get()[:n], got_w) and same(w_bare.rows["gains"].get()[:n], got_g), "bare+mixer != fused"
        w_bare.free()
        if n == 1:
            solo_moe = {"hidden": got_h[0].copy(), "wide": got_w[0].copy(), "gains": got_g[0].copy()}
        else:
            assert same(got_h[0], solo_moe["hidden"]) and same(got_w[0], solo_moe["wide"]) and same(got_g[0], solo_moe["gains"]), f"moe row 0 changed at n={n}"
        w.free()
        print(f"n={n}: delta & moe match FP64 ({', '.join(moe_errs)}) and old doors, row 0 bitwise invariant", flush=True)

    # 2. Multi-chat bitwise invariance: 2x4, 4x4, 2x8 (row 0 of chat 0 matches 1x1!)
    start = {"before": np.broadcast_to(before0, (SLOTS, HEADS, WIDE, WIDE)).copy(),
             "tail": np.broadcast_to(past0, (SLOTS, PAST, MIXED)).copy()}
    for label, chats in (("2x4", [(PLACES[2], 4), (PLACES[5], 4)]),
                         ("4x4", [(PLACES[1], 4), (PLACES[3], 4), (PLACES[6], 4), (PLACES[0], 4)]),
                         ("2x8", [(PLACES[4], 8), (PLACES[7], 8)])):
        total = sum(n for _, n in chats)
        # Put tail_x[0] (row 121) at start of the second chat to test non-zero offset & non-zero slot!
        pos = chats[0][1]
        x = np.roll(np.concatenate([tail_x, text[:8]])[:total], pos, axis=0)
        wd = np.roll(np.concatenate([tail_wd, wide_in[:8]])[:total], pos, axis=0)
        gn = np.roll(np.concatenate([tail_gn, gains_in[:8]])[:total], pos, axis=0)
        pad = lambda a: np.concatenate([a, np.zeros((COMPANIES * MOST - len(a), *a.shape[1:]), a.dtype)])  # noqa: E731
        pend = np.full((SLOTS, 4), FRESH + 16, np.uint32)
        w = WorldOne(card, w_one, start)
        w.begin(pad(x), pad(wd), pad(gn), pend)
        libs.go(w.call(libs, "state", 1, chats))
        card.wait()
        assert not w.state.get().any()
        assert same(w.rows["hidden"].get()[pos], solo_delta["hidden"]), f"delta {label} row invariance failed"
        assert same(w.rows["wide"].get()[pos], solo_delta["wide"]), f"delta {label} wide invariance failed"
        assert same(w.rows["gains"].get()[pos], solo_delta["gains"]), f"delta {label} gains invariance failed"
        # Untouched slot check
        assert same(w.of[1]["before"].get()[4], before0)
        w.free()
        w = WorldOne(card, w_one, start)
        w.begin(pad(x), pad(wd), pad(gn), pend)
        libs.go(w.call(libs, "experts", 1, chats))
        card.wait()
        assert not w.state.get().any()
        assert same(w.rows["hidden"].get()[pos], solo_moe["hidden"]), f"moe {label} row invariance failed"
        assert same(w.rows["wide"].get()[pos], solo_moe["wide"]), f"moe {label} wide invariance failed"
        assert same(w.rows["gains"].get()[pos], solo_moe["gains"]), f"moe {label} gains invariance failed"
        w.free()
    print("multi-chat 2x4, 4x4, 2x8 bitwise invariant & isolated", flush=True)

    for d in (mix_mlp_r, mix_attn_r, dw_r, mw_r):
        for r in d.values():
            r.free()
    for of in w_one.of.values():
        for r in of.values():
            r.free()


def check_walk(card: Card, libs: Libs, pack: moe4.Pack, capture: Path) -> None:
    text = np.fromfile(capture / "multiply_half_rows.input.in", HALF).reshape(-1, HIDDEN)
    wide = np.fromfile(capture / "state_inject.wide.in", FLOAT).reshape(-1, STREAMS, HIDDEN)
    gains = np.fromfile(capture / "state_inject.gains.in", FLOAT).reshape(-1, STREAMS)
    dice = np.random.default_rng(7)
    start = {
        "before": dice.standard_normal((SLOTS, HEADS, WIDE, WIDE), FLOAT) / 8,
        "tail": dice.standard_normal((SLOTS, PAST, MIXED), FLOAT).astype(HALF),
    }
    weights = WeightsOne(card, pack, LAYERS)
    worlds = [WorldOne(card, weights, start) for _ in range(2)]
    halves = [(k, i) for i in LAYERS for k in ("state", "experts")]
    words = {s: FRESH + 16 for s in PLACES}

    # Test fixed key shapes + randomized multi-company rounds
    shapes = [
        [[(PLACES[0], 1)]],
        [[(PLACES[0], 4)]],
        [[(PLACES[0], 8)]],
        [[(PLACES[0], 4), (PLACES[1], 4)]],
        [[(PLACES[0], 4), (PLACES[1], 4), (PLACES[2], 4), (PLACES[3], 4)]],
        [[(PLACES[0], 8)], [(PLACES[1], 8)]],
        [[(PLACES[0], 4), (PLACES[1], 4)], [(PLACES[2], 4), (PLACES[3], 4)]],
    ]
    for number in range(len(shapes) + 8):
        if number < len(shapes):
            companies = [(chats, halves, {2: 0, 5: 1} if len(chats) == 1 else {}) for chats in shapes[number]]
        else:
            free, companies = dice.permutation(CHATS).tolist(), []
            for company in range(1 + number % 2):
                most, chats = int(dice.choice([1, ROWS, MOST])), []
                for c in free[: int(dice.integers(1, 5))]:
                    left = min(ROWS, most - sum(n for _, n in chats))
                    if left:
                        chats.append((PLACES[c], int(dice.integers(1, left + 1))))
                free = [c for c in free if PLACES[c] not in dict(chats)]
                first = int(dice.integers(0, 2))
                cut = halves[first : int(dice.integers(first + 1, len(halves) + 1))]
                taps = {int(t): k for k, t in enumerate(dice.permutation(len(cut))[: int(dice.integers(0, 3))].tolist())}
                companies.append((chats, cut, taps))
        pending = np.full((SLOTS, 4), 15, np.uint32)
        for slot, _ in (chat for chats, *_ in companies for chat in chats):
            pending[slot, 0] = words[slot]
        pick = dice.permutation(len(text))[: COMPANIES * MOST]
        bare = {ci: int(dice.integers(0, 2)) for ci, (_, cut, taps) in enumerate(companies)
                if cut[-1][0] == "experts" and len(cut) - 1 not in taps and dice.integers(0, 2)}
        for k, w in enumerate(worlds):
            w.begin(text[pick], wide[pick % len(wide)], gains[pick % len(gains)], pending)
            calls = []
            for ci, (chats, cut, taps) in enumerate(companies):
                for at, (kind, layer) in enumerate(cut):
                    calls.append(w.call(libs, kind, layer, chats, ci, at == len(cut) - 1 and bare.get(ci) == k))
                    if at in taps:
                        calls.append(w.tap(libs, taps[at], sum(n for _, n in chats), ci))
            if k == 0:
                for call in calls:
                    libs.go(call)
                card.wait()
            else:
                assert w.walk(libs, calls) == 1, f"round {number}: expected 1 walk"
            for ci, which_w in bare.items():
                chats, cut, _ = companies[ci]
                if which_w == k:
                    libs.go(w.mixer(libs, cut[-1][1], sum(n for _, n in chats), ci))
            card.wait()
        assert not worlds[0].state.get().any() and not worlds[1].state.get().any(), f"round {number}: fault"
        for (name, a), b in zip(worlds[0].rooms().items(), worlds[1].rooms().values()):
            x, y = a.get(), b.get()
            if not same(x, y):
                raise AssertionError(f"round {number}: {name} differs between launches and walk")
        for chats, cut, _ in companies:
            for slot, n in chats:
                words[slot] = int(dice.integers(0, n + 1)) + 16 * (1 - (words[slot] >> 4 & 1)) if len(cut) == len(halves) else FRESH + 16
    print(f"walk: {len(shapes) + 8} rounds exact bit-for-bit against launches (1 & 2 companies, taps, tapes)", flush=True)

    # List validation
    w = worlds[0]
    one = [(PLACES[0], 8)]
    s1, e1 = w.call(libs, "state", 1, one), w.call(libs, "experts", 1, one)
    tap = w.tap(libs, 0, 8)
    taken, _ = libs.join([s1, tap, e1])
    assert (taken.launches, taken.steps, taken.cards, taken.rows) == (3, 4, 1, 8)
    taken, _ = libs.join([s1, e1], 2)
    assert (taken.launches, taken.steps) == (1, 2)
    bare = w.call(libs, "experts", 1, one, 0, True)
    taken, _ = libs.join([s1, bare, w.call(libs, "state", 2, one)])
    assert (taken.launches, taken.steps) == (2, 4)
    print("list validation passed", flush=True)

    for w in worlds:
        w.free()
    for of in weights.of.values():
        for r in of.values():
            r.free()


def bench(card: Card, libs: Libs, pack: moe4.Pack, capture: Path) -> None:
    text = np.fromfile(capture / "multiply_half_rows.input.in", HALF).reshape(-1, HIDDEN)
    wide = np.fromfile(capture / "state_inject.wide.in", FLOAT).reshape(-1, STREAMS, HIDDEN)
    gains = np.fromfile(capture / "state_inject.gains.in", FLOAT).reshape(-1, STREAMS)
    weights = WeightsOne(card, pack, TIME_LAYERS, router=1)
    start = {"before": np.zeros((SLOTS, HEADS, WIDE, WIDE), FLOAT), "tail": np.zeros((SLOTS, PAST, MIXED), HALF)}

    for chats, n in ((1, 1), (1, 4), (1, 8), (2, 4), (4, 4)):
        rows = chats * n
        # New walk
        w = WorldOne(card, weights, start)
        w.begin(*(np.concatenate([v[:MOST]] * COMPANIES) for v in (text, wide, gains)),
                np.tile(np.array([min(n, 5), 0, 0, 0], np.uint32), (SLOTS, 1)))
        chat_list = [(c, n) for c in range(chats)]
        calls = [w.call(libs, kind, i, chat_list, 0) for i in TIME_LAYERS for kind in ("state", "experts")]
        taken, steps = libs.join(calls)
        assert taken.launches == len(calls) and taken.cards == 1
        whole = np.zeros((256, 48), np.uint32)
        whole[: len(steps)] = steps
        w.list.put(whole)
        new_graph = moe4.record(card, [libs.kinds["round"].door("qwen_layers_one", steps=taken.steps, second=taken.heads,
                                                                rows=taken.rows, list=w.list, counts=w.counts)])

        # Old launches for the same 8 layers (state + experts + both add_mixes per layer)
        old_rooms: list[Room] = []
        r = lambda a: (old_rooms.append(Room(card, a)), old_rooms[-1])[1]  # noqa: E731
        r_hid = r(np.ascontiguousarray(text[:rows]))
        r_wide = r(np.ascontiguousarray(wide[:rows]))
        r_gains = r(np.ascontiguousarray(gains[:rows]))
        r_proj = r(np.zeros((rows, 12352), HALF))
        r_seen = r(np.zeros((rows, VALUES), HALF))
        r_res = r(np.zeros((rows, HIDDEN), HALF))
        r_scr = r(np.zeros((rows, 8192 + 256), FLOAT))
        r_w = r(np.zeros(8 * rows, FLOAT))
        r_perm = r(np.zeros(8 * rows, np.int32))
        r_ids = r(np.zeros(8 * rows, np.int32))
        r_off = r(np.zeros(8 * rows + 1, np.int32))
        r_mid = r(np.zeros((8 * rows, 512), HALF))
        r_part = r(np.zeros((8 * rows, HIDDEN), FLOAT))
        r_routed = r(np.zeros((rows, HIDDEN), FLOAT))
        old_calls = []
        for i in TIME_LAYERS:
            ds = weights.of["state", i]
            es = weights.of["experts", i]
            bef = r(np.zeros((chats, HEADS, WIDE, WIDE), FLOAT))
            mat = r(np.zeros((chats, n, HEADS, WIDE, WIDE), FLOAT))
            pst = r(np.zeros((chats, PAST, MIXED), HALF))
            hst = r(np.zeros((chats, n, PAST, MIXED), HALF))
            old_calls.append(libs.kinds["multiply"].door("half_rows", rows=rows, width=HIDDEN, columns=12352,
                                                         input=r_hid, matrix=ds["matrix"], output=r_proj))
            for c in range(chats):
                old_calls.append(libs.kinds["state"].door(
                    "delta", rows=n, keep=n,
                    projected=r_proj.at + c * n * 12352 * 2, conv=ds["conv"], decay=ds["decay"], bias=ds["bias"], norm=ds["norm"],
                    past=pst.at + c * PAST * MIXED * 2, before=bef.at + c * HEADS * WIDE * WIDE * 4,
                    history=hst.at + c * n * PAST * MIXED * 2, matrices=mat.at + c * n * HEADS * WIDE * WIDE * 4,
                    output=r_seen.at + c * n * VALUES * 2, scratch=r_scr))
            old_calls.append(libs.kinds["multiply"].door("half_rows", rows=rows, width=VALUES, columns=HIDDEN,
                                                         input=r_seen, matrix=ds["last"], output=r_res))
            old_calls.append(libs.kinds["state"].door("add_mix", rows=rows, result=r_res, wide=r_wide, gains=r_gains, hidden=r_hid, scratch=r_scr,
                                                      norm=ds["mix_norm"], down=ds["mix_down"], up=ds["mix_up"], block=ds["mix_block"]))
            old_calls.append(libs.kinds["experts"].door("direct" if rows <= 8 else "route", rows=rows, hidden=r_hid, router=es["router"],
                                                        weights=r_w, perm=r_perm, ids=r_ids, offsets=r_off))
            old_calls.append(libs.kinds["experts"].door("skinny", rows=rows, width=512, hidden=r_hid, weights=r_w, perm=r_perm, ids=r_ids, offsets=r_off,
                                                        w13=es["w13"], s13=es["s13"], g13=es["g13"], w2=es["w2"], s2=es["s2"], g2=es["g2"],
                                                        middle=r_mid, partial=r_part, routed=r_routed))
            old_calls.append(libs.kinds["experts"].door("shared", rows=rows, hidden=r_hid, routed=r_routed, gate=es["gate"], up=es["up"],
                                                        down=es["down"], bypass=es["bypass"], middle=r_mid, result=r_res))
            old_calls.append(libs.kinds["state"].door("add_mix", rows=rows, result=r_res, wide=r_wide, gains=r_gains, hidden=r_hid, scratch=r_scr,
                                                      norm=es["mix_norm"], down=es["mix_down"], up=es["mix_up"], block=es["mix_block"]))
        old_graph = moe4.record(card, old_calls)

        laps = []
        for lap in range(17):
            row = [0.0, 0.0]
            for i in ((0, 1) if lap % 2 == 0 else (1, 0)):
                card.wait()
                time.sleep(0.008)
                row[i] = card.microseconds((old_graph, new_graph)[i], 1) / len(TIME_LAYERS)
            laps.append(row)
        laps = np.array(laps[1:])
        diff = laps[:, 1] - laps[:, 0]
        print(f"{chats}x{n:1d} ({rows:2d}r): old={np.median(laps[:,0]):7.2f} us/L  walk={np.median(laps[:,1]):7.2f} us/L  "
              f"diff={np.median(diff):+7.2f} (laps {diff.min():+.2f}..{diff.max():+.2f})", flush=True)
        assert not w.state.get().any(), f"fault in timing {chats}x{n}"
        w.free()
        for rm in old_rooms:
            rm.free()

    for of in weights.of.values():
        for rm in of.values():
            rm.free()


def ablate(card: Card, libs: Libs, pack: moe4.Pack, capture: Path) -> None:
    """Measure one state+experts+2mixers layer's pieces by turns on V100 to isolate waits above HBM floor."""
    text = np.fromfile(capture / "multiply_half_rows.input.in", HALF).reshape(-1, HIDDEN)
    wide = np.fromfile(capture / "state_inject.wide.in", FLOAT).reshape(-1, STREAMS, HIDDEN)
    gains = np.fromfile(capture / "state_inject.gains.in", FLOAT).reshape(-1, STREAMS)
    weights = WeightsOne(card, pack, TIME_LAYERS, router=1)
    start = {"before": np.zeros((SLOTS, HEADS, WIDE, WIDE), FLOAT), "tail": np.zeros((SLOTS, PAST, MIXED), HALF)}
    for chats, n in ((1, 4), (1, 8), (2, 4), (4, 4)):
        rows = chats * n
        chat_list = [(c, n) for c in range(chats)]
        seed = (*(np.concatenate([v[:MOST]] * COMPANIES) for v in (text, wide, gains)),
                np.tile(np.array([min(n, 5), 0, 0, 0], np.uint32), (SLOTS, 1)))
        worlds = {}
        def make_world(key: str) -> WorldOne:
            w = WorldOne(card, weights, start)
            w.begin(*seed)
            worlds[key] = w
            return w

        def call_door(w: WorldOne, kind: str, layer: int, bare: bool = False):
            own = w.own[0]
            common = {
                "rows": rows, "state": w.state, "post": own["post"], "mix_work": own["mix_work"],
                **{k: w.place(k, 0) for k in w.rows}, "mixed": None, **w.weights.of[kind, layer],
            }
            if kind == "experts":
                common |= {k: None for k in common if bare and k.startswith("mix_") and k != "mix_work"}
                return libs.kinds["experts"].door("qwen_moe_one", **common, **{k: own[k] for k in ("work", "scores", "middle")})
            full = lambda a: tuple(a) + (0,) * (CHATS - len(a))  # noqa: E731
            return libs.kinds["state"].door("qwen_delta_one", **common, **w.of[layer], work=own["states"],
                                            pending=w.pending, slots=SLOTS, which=full([s for s, _ in chat_list]),
                                            counts=full([m for _, m in chat_list]), stride=STRIDE1)

        w_walk = make_world("walk")
        both_calls = [w_walk.call(libs, kind, i, chat_list, 0) for i in TIME_LAYERS for kind in ("state", "experts")]
        taken, steps = libs.join(both_calls)
        whole = np.zeros((256, 48), np.uint32)
        whole[: len(steps)] = steps
        w_walk.list.put(whole)

        w_sep = make_world("sep")
        w_delta = make_world("delta")
        w_moe = make_world("moe")
        w_nomix = make_world("moe_nomix")
        w_mix = make_world("mix")

        graphs = {
            "walk": moe4.record(card, [libs.kinds["round"].door("qwen_layers_one", steps=taken.steps, second=taken.heads,
                                                                rows=taken.rows, list=w_walk.list, counts=w_walk.counts)]),
            "sep": moe4.record(card, [call_door(w_sep, kind, i) for i in TIME_LAYERS for kind in ("state", "experts")]),
            "delta": moe4.record(card, [call_door(w_delta, "state", i) for i in TIME_LAYERS]),
            "moe": moe4.record(card, [call_door(w_moe, "experts", i) for i in TIME_LAYERS]),
            "moe_nomix": moe4.record(card, [call_door(w_nomix, "experts", i, bare=True) for i in TIME_LAYERS]),
            "mix": moe4.record(card, [
                libs.kinds["state"].door(
                    "qwen_mixer_one", rows=rows, incoming=0, seen=None, matrix=None, state=w_mix.state, post=w_mix.own[0]["post"],
                    wide=w_mix.rows["wide"], gains=w_mix.rows["gains"], hidden=w_mix.rows["hidden"],
                    norm=weights.of["experts", i]["mix_norm"], down=weights.of["experts", i]["mix_down"],
                    up=weights.of["experts", i]["mix_up"], block=weights.of["experts", i]["mix_block"],
                    work=w_mix.own[0]["mix_work"])
                for i in TIME_LAYERS
            ]),
        }
        names = list(graphs.keys())
        laps = {k: [] for k in names}
        for lap in range(13):
            order = names if lap % 2 == 0 else names[::-1]
            for k in order:
                card.wait()
                time.sleep(0.005)
                laps[k].append(card.microseconds(graphs[k], 1) / len(TIME_LAYERS))
        med = {k: float(np.median(laps[k][1:])) for k in names}
        moe_mix = med["moe"] - med["moe_nomix"]
        walk_save = med["sep"] - med["walk"]
        print(f"{chats}x{n} ({rows:2d}r): walk={med['walk']:6.2f}  sep={med['sep']:6.2f} (walk_save={walk_save:+5.2f}) | "
              f"delta={med['delta']:6.2f}  moe={med['moe']:6.2f} (nomix={med['moe_nomix']:6.2f}, +mix={moe_mix:5.2f})  "
              f"mix_alone={med['mix']:5.2f}  sum(d+m)={med['delta']+med['moe']:6.2f}", flush=True)
        for k, w in worlds.items():
            assert not w.state.get().any(), f"fault in ablate {chats}x{n} {k}"
            w.free()
    for of in weights.of.values():
        for rm in of.values():
            rm.free()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("libs", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("--times", action="store_true")
    p.add_argument("--ablate", action="store_true")
    args = p.parse_args()
    card = Card(0)
    print(card.name, flush=True)
    libs = Libs(card, args.libs)
    pack = moe4.Pack(args.data / "tp1/rank0.hpk")
    capture = args.data / "capture-129"
    if args.ablate:
        ablate(card, libs, pack, capture)
    elif args.times:
        ablate(card, libs, pack, capture)
        bench(card, libs, pack, capture)
    else:
        check_accuracy_and_invariance(card, libs, pack, capture)
        check_walk(card, libs, pack, capture)
        print("PASS")


if __name__ == "__main__":
    main()
