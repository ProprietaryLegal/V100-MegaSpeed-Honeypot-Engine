# SPDX-License-Identifier: Apache-2.0
"""qwen_block_one.py LIB DATA [--times]: check and time state_qwen_block_delta_one against FP64 and state_delta.

Also checks the four-card state_qwen_block_delta path on the same captured layer to verify no regression.
"""
from __future__ import annotations

import json
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

KERNELS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(KERNELS / "test"), str(KERNELS / "links")]
from card import Card, Kind, Room  # noqa: E402
from qwen_check import columns, read_weights  # noqa: E402

BAR = 1.9e-4 * 10**0.5
Q = slice(0, 2048)
K = slice(2048, 4096)
V = slice(4096, 8192)
Z = slice(8192, 12288)
B = slice(12288, 12320)
A = slice(12320, 12352)
Given = dict[str, np.ndarray]


def load_capture(root: Path) -> Given:
    cap = root / "capture-129"
    meta = json.loads((cap / "state_delta.json").read_bytes())
    weights = read_weights(root / "cut/rank0.hpk", meta)
    return weights | {
        "projected": np.fromfile(cap / "state_delta.projected.in", np.float16).reshape(-1, 12352),
        "past": np.fromfile(cap / "state_delta.past.in", np.float16).reshape(3, 8192),
        "before": np.fromfile(cap / "state_delta.before.in", np.float32).reshape(32, 128, 128),
        "ref_out": np.fromfile(cap / "state_delta.output.out", np.float16).reshape(-1, 4096),
    }


def recurrence(p: Given) -> Given:
    """Direct FP64 gated DeltaNet recurrence for all 32 value heads."""
    n = len(p["projected"])
    x = p["projected"].astype(np.float64)
    past = p["past"].reshape(3, 8192).astype(np.float64)
    series = np.vstack((past, x[:, :8192]))
    conv = p["conv"].reshape(8192, 4).astype(np.float64)
    y = sum(series[j : j + n] * conv[:, j] for j in range(4))
    y = y / (1.0 + np.exp(-y))
    q = y[:, Q].reshape(n, 16, 128)
    k = y[:, K].reshape(n, 16, 128)
    q = np.repeat(q / np.sqrt((q * q).sum(-1, keepdims=True) + 1e-6), 2, axis=1)
    k = np.repeat(k / np.sqrt((k * k).sum(-1, keepdims=True) + 1e-6), 2, axis=1)
    v = y[:, V].reshape(n, 32, 128)
    gate = 1.0 / (1.0 + np.exp(-x[:, B]))
    stays = np.exp(-np.exp(p["decay"].astype(np.float64)) * np.logaddexp(0.0, x[:, A] + p["bias"].astype(np.float64)))
    s = p["before"].astype(np.float64).reshape(32, 128, 128).copy()
    raw = np.empty((n, 32, 128), np.float64)
    inv_sqrt = 1.0 / np.sqrt(128.0)
    for t in range(n):
        s *= stays[t, :, None, None]
        found = (k[t][:, None, :] @ s)[:, 0, :]
        s += k[t][:, :, None] * (gate[t, :, None] * (v[t] - found))[:, None, :]
        raw[t] = (q[t][:, None, :] @ s)[:, 0, :] * inv_sqrt
    z = x[:, Z].reshape(n, 32, 128)
    normed = raw / np.sqrt((raw * raw).mean(-1, keepdims=True) + 1e-6)
    output = normed * p["norm"].astype(np.float64) / (1.0 + np.exp(-z))
    return {"raw": raw, "matrices": s, "output": output}


def normed(p: Given, raw: np.ndarray) -> np.ndarray:
    z = p["projected"][:, Z].astype(np.float64).reshape(raw.shape)
    return raw / np.sqrt((raw * raw).mean(-1, keepdims=True) + 1e-6) * p["norm"].astype(np.float64) / (1.0 + np.exp(-z))


def unrounded_one(scratch: np.ndarray, rows: int) -> np.ndarray:
    blocks = (rows + 31) // 32
    halves = blocks * (16 * 64 * 128 + 32 * 64 * 32)
    values = scratch.reshape(-1)[halves // 2 :][: blocks * 32 * 32 * 128].reshape(32, blocks, 8, 32, 16)
    return values.transpose(1, 3, 0, 2, 4).reshape(blocks * 32, 32, 128)[:rows]


def off(got: np.ndarray, want: np.ndarray) -> float:
    return float(np.sqrt(((got.astype(np.float64) - want) ** 2).sum() / max((want**2).sum(), 1e-60)))


def leaning(got: np.ndarray, want: np.ndarray) -> float:
    return float(abs(((got.astype(np.float64) - want) * want).sum() / max((want**2).sum(), 1e-60)))


def rounded(p: Given, got: Given) -> bool:
    want, here = normed(p, got["raw"].astype(np.float64)), got["output"].astype(np.float64)
    return bool(
        (
            (np.isnan(want) & np.isnan(here))
            | (here == want)
            | (np.abs(here - want) <= 1.01 * (2**-11 * np.abs(want) + 2**-25))
        ).all()
    )


def run_one(card: Card, api: Kind, p: Given, door_name: str, same: bool = False) -> Given:
    n = len(p["projected"])
    blocks = (n + 31) // 32
    scratch_len = (blocks * 231936) if door_name == "qwen_block_delta_one" else (n * 8192)
    made = {
        "history": np.full((3, 8192), np.nan, np.float16),
        "matrices": np.full((32, 128, 128), np.nan, np.float32),
        "output": np.full((n, 4096), np.nan, np.float16),
        "scratch": np.full(scratch_len, np.nan, np.float32),
    }
    rooms = {k: Room(card, np.ascontiguousarray(v)) for k, v in (p | made).items()}
    places = rooms | ({"matrices": rooms["before"]} if same else {})
    api.door(door_name, rows=n, keep=1, **places)()
    card.wait()
    got = {k: r.get() for k, r in rooms.items()}
    for r in rooms.values():
        r.free()
    for k, x in p.items():
        if not (same and k == "before"):
            np.testing.assert_array_equal(got[k].view(np.uint8), np.ascontiguousarray(x).view(np.uint8), err_msg=f"wrote into {k}")
    wanted = np.concatenate((p["past"].reshape(3, 8192), p["projected"][:, :8192]))[-3:]
    np.testing.assert_array_equal(got["history"].view(np.uint16), wanted.view(np.uint16), err_msg="history")
    raw = unrounded_one(got["scratch"], n) if door_name == "qwen_block_delta_one" else got["scratch"].reshape(n, 8192)[:, 4096:].reshape(n, 32, 128)
    return {
        "raw": raw,
        "matrices": got["before" if same else "matrices"].reshape(32, 128, 128),
        "output": got["output"].reshape(n, 32, 128),
    }


def eval_splits(card: Card, api: Kind, base: Given, door_name: str, sizes: tuple[int, ...]) -> Given:
    total = sum(sizes)
    proj = base["projected"][np.arange(total) % len(base["projected"])]
    past = base["past"].copy()
    state = base["before"].copy()
    outs, raws = [], []
    start = 0
    for n in sizes:
        sub = {
            "projected": proj[start : start + n],
            "past": past,
            "before": state,
            "conv": base["conv"],
            "decay": base["decay"],
            "bias": base["bias"],
            "norm": base["norm"],
        }
        got = run_one(card, api, sub, door_name)
        past = np.concatenate((past.reshape(3, 8192), sub["projected"][:, :8192]))[-3:]
        state = got["matrices"]
        outs.append(got["output"])
        raws.append(got["raw"])
        start += n
    return {"raw": np.concatenate(raws, axis=0), "matrices": state, "output": np.concatenate(outs, axis=0)}


def check_four_card(card: Card, api: Kind, base: Given, truth: Given) -> None:
    """Confirm four-card state_qwen_block_delta still passes FP64 bar on the same 512 rows."""
    n = 512
    proj_all = base["projected"][np.arange(n) % len(base["projected"])]
    shards = []
    for rank in range(4):
        ix = columns(False, rank, 4)
        arrays = {
            "projected": proj_all[:, ix],
            "past": base["past"].reshape(3, 8192)[:, ix[:2048]],
            "before": base["before"].reshape(4, 8, 128, 128)[rank],
            "conv": base["conv"],
            "decay": base["decay"].reshape(4, 8)[rank],
            "bias": base["bias"].reshape(4, 8)[rank],
            "norm": base["norm"],
            "history": np.full((3, 2048), np.nan, np.float16),
            "matrices": np.full((8, 128, 128), np.nan, np.float32),
            "output": np.full((n, 1024), np.nan, np.float16),
            "scratch": np.full((n, 2048), np.nan, np.float32),
        }
        rooms = {k: Room(card, np.ascontiguousarray(v)) for k, v in arrays.items()}
        api.door("qwen_block_delta", rows=n, keep=1, cards=4, rank=rank, **rooms)()
        card.wait()
        shards.append((rooms["matrices"].get(), rooms["output"].get()))
        for r in rooms.values():
            r.free()
    mat = np.concatenate([s[0] for s in shards], axis=0)
    out = np.concatenate([s[1] for s in shards], axis=1).reshape(n, 32, 128)
    em, eo = off(mat, truth["matrices"]), off(out, truth["output"])
    print(f"four-card regression (512r): matrices={em:.3e}, output={eo:.3e} (bar {BAR:.3e})", flush=True)
    assert em <= BAR and eo <= BAR


Bend = Callable[[Given], None]


def put(key: str, where: object, value: object) -> Bend:
    def bend(p: Given) -> None:
        p[key][where] = value
    return bend


def times(key: str, where: object, by: float) -> Bend:
    def bend(p: Given) -> None:
        p[key][where] = (p[key][where].astype(np.float64) * by).astype(p[key].dtype)
    return bend


def largest(where: slice, size: float) -> Bend:
    def bend(p: Given) -> None:
        for x in (p["projected"], p["past"]):
            if where.stop <= x.shape[1]:
                m = np.abs(p["projected"][:, where].astype(np.float64)).max()
                if m > 0:
                    x[:, where] = (x[:, where].astype(np.float64) * (size / m)).astype(np.float16)
    return bend


def both(*bends: Bend) -> Bend:
    def bend(p: Given) -> None:
        for each in bends:
            each(p)
    return bend


def longest(p: Given) -> None:
    p["conv"][:] = np.tile(np.float16([0, 0, 0, 1]), 8192)
    p["before"][:] = 1
    p["projected"][:, K] = 2
    p["projected"][:, V] = 0
    p["projected"][:, B] = -6
    p["projected"][:, A] = -1e3


ALL = np.s_[:]
CASES: dict[str, tuple[int, Bend]] = {
    f"{n} rows": (n, both()) for n in (9, 10, 31, 32, 33, 64, 129, 256, 257, 1023, 4095, 4096)
} | {
    "no state": (300, put("before", ALL, 0)),
    "one long column": (300, both(times("before", ALL, 1e-3), times("before", np.s_[:, :, 37], 1e6))),
    "one very long column": (300, both(times("before", ALL, 1e-5), times("before", np.s_[:, :, 37], 1e10))),
    "no keys": (300, both(put("projected", np.s_[:, K], 0), put("past", np.s_[:, K], 0))),
    "no keys in middle": (300, put("projected", np.s_[40:200, K], 0)),
    "no queries": (300, both(put("projected", np.s_[:, Q], 0), put("past", np.s_[:, Q], 0))),
    "gates 0": (300, put("projected", np.s_[:, B], -1e3)),
    "gates 1": (300, put("projected", np.s_[:, B], 1e3)),
    "gates 0 and 1": (300, both(put("projected", np.s_[::2, B], -1e3), put("projected", np.s_[1::2, B], 1e3))),
    "nothing stays": (300, put("projected", np.s_[:, A], 1e3)),
    "all stays": (300, put("projected", np.s_[:, A], -1e3)),
    "all stays, gates 1": (300, both(put("projected", np.s_[:, A], -1e3), put("projected", np.s_[:, B], 1e3))),
    "every fifth row clears": (300, put("projected", np.s_[::5, A], 1e3)),
    "a row clears, rest stays": (300, both(put("projected", np.s_[:, A], -9), put("projected", np.s_[::32, A], 1e3))),
    "values of 1e-3": (300, largest(V, 1e-3)),
    "values of 1e3": (300, largest(V, 1e3)),
    "all of 1e-3": (300, largest(slice(0, 8192), 1e-3)),
    "all of 1e3": (300, largest(slice(0, 8192), 1e3)),
    "state of 1e-3": (300, times("before", ALL, 1e-3)),
    "state of 1e3": (300, times("before", ALL, 1e3)),
    "keys along the state": (300, longest),
}

SPOTS = {
    "a query": ("projected", (70, 500)),
    "a key": ("projected", (70, 2048 + 500)),
    "a value": ("projected", (70, 4096 + 1500)),
    "a value of last row": ("projected", (299, 4096 + 1500)),
    "output gate": ("projected", (70, 8192 + 1500)),
    "a gate": ("projected", (70, 12288 + 19)),
    "a decay": ("projected", (70, 12320 + 19)),
    "the state": ("before", (19, 17, 90)),
    "the rows before": ("past", (2, 4096 + 1500)),
    "a tap": ("conv", (4 * (4096 + 1500) + 1,)),
    "a head decay": ("decay", (19,)),
    "a head bias": ("bias", (19,)),
    "the norm": ("norm", (5,)),
}


def cut_input(base: Given, rows: int) -> Given:
    proj = base["projected"][np.arange(rows) % len(base["projected"])].copy()
    return {
        "projected": proj,
        "past": base["past"].copy(),
        "before": base["before"].copy(),
        "conv": base["conv"].copy(),
        "decay": base["decay"].copy(),
        "bias": base["bias"].copy(),
        "norm": base["norm"].copy(),
    }


def check_all(lib: Path, root: Path) -> None:
    np.seterr(over="ignore", invalid="ignore", divide="ignore")
    card = Card(0)
    print(card.name, flush=True)
    api = Kind(card, lib, "state")
    base = load_capture(root)

    # 1. Compare old state_delta and new state_qwen_block_delta_one against FP64 on 4096 rows and multi-chunk splits.
    full_in = cut_input(base, 4096)
    truth4096 = recurrence(full_in)
    old4096 = eval_splits(card, api, base, "delta", (4096,))
    for sizes in ((4096,), (1031, 2041, 1024), (9, 31, 32, 33, 300, 700, 257, 511, 1000, 256, 967)):
        new4096 = eval_splits(card, api, base, "qwen_block_delta_one", sizes)
        for key in ("raw", "matrices", "output"):
            assert np.isfinite(old4096[key]).all() and np.isfinite(new4096[key]).all()
            eo, en = off(old4096[key], truth4096[key]), off(new4096[key], truth4096[key])
            print(f"splits {sizes} {key}: old={eo:.3e}  new={en:.3e}  (bar {BAR:.3e})", flush=True)
            assert en <= BAR, (sizes, key, en)

    # 2. Row independence: spoiling the last row of a chunk must leave earlier rows bitwise unchanged.
    p = cut_input(base, 129)
    a = run_one(card, api, p, "qwen_block_delta_one")
    p2 = {k: v.copy() for k, v in p.items()}
    p2["projected"][-1] = -p2["projected"][-1] - 1.0
    b = run_one(card, api, p2, "qwen_block_delta_one")
    np.testing.assert_array_equal(a["output"][:-1].view(np.uint16), b["output"][:-1].view(np.uint16), err_msg="row depends on later neighbour")
    assert not np.array_equal(a["output"][-1].view(np.uint16), b["output"][-1].view(np.uint16))
    print("row independence (129r): ok", flush=True)

    # 3. Spoiled control: zeroing norm must fail FP64 bar.
    ps = cut_input(base, 64)
    ps["norm"].fill(0)
    got_spoil = run_one(card, api, ps, "qwen_block_delta_one")
    want64 = recurrence(cut_input(base, 64))
    assert off(got_spoil["output"], want64["output"]) > 0.5, "spoiled norm was not caught"
    print("spoiled norm control: caught", flush=True)

    # 4. Corners and in-place state update.
    dice = np.random.default_rng(1)
    for name, (rows, bend) in CASES.items():
        p = cut_input(base, rows)
        bend(p)
        moved = p | {
            k: p[k] + (dice.random(p[k].shape) - 0.5) * np.spacing(np.abs(p[k])).astype(np.float64) * (p[k] != 0)
            for k in ("projected", "past")
        }
        want, near = recurrence(p), recurrence(moved)
        got = run_one(card, api, p, "qwen_block_delta_one")
        again = run_one(card, api, p, "qwen_block_delta_one", same=True)
        for key, x in got.items():
            np.testing.assert_array_equal(again[key].view(np.uint8), x.view(np.uint8), err_msg=f"{name}: in-place {key}")
        assert rounded(p, got), f"{name}: output is not rounded norm(raw)"
        msgs = []
        for key in ("raw", "matrices"):
            y = want[key]
            assert np.isfinite(y).all(), (name, key)
            err, noise = off(got[key], y), off(near[key], y)
            assert np.isfinite(got[key]).all() and err <= max(BAR, 5 * noise), f"{name} {key}: {err:.2e} > max({BAR:.2e}, 5*{noise:.2e})"
            msgs.append(f"{key}={err:.2e}")
        if name.endswith(" rows"):
            lean = leaning(got["raw"], want["raw"])
            assert lean <= BAR / 10, f"{name}: leans {lean:.2e}"
            msgs.append(f"lean={lean:.1e}")
        print(f"corner ok  {name}: {', '.join(msgs)}", flush=True)

    # 5. NaN / Inf propagation.
    for val in (np.nan, np.inf):
        for name, (key, where) in SPOTS.items():
            p = cut_input(base, 300)
            p[key][where] = val
            want, got = recurrence(p), run_one(card, api, p, "qwen_block_delta_one")
            assert rounded(p, got), f"{val} in {name}: bad norm"
            for k in ("raw", "matrices"):
                y = want[k]
                gone, there = ~np.isfinite(y), np.isfinite(got[k])
                assert not (gone & there).any(), f"{val} in {name} {k}: hid non-finite"
                if (~gone & there).any():
                    err = off(got[k][~gone & there], y[~gone & there])
                    assert err <= BAR, f"{val} in {name} {k}: rest off by {err:.2e}"
    print("nan/inf propagation (26 spots): ok", flush=True)

    # 6. Four-card regression check.
    truth512 = recurrence(cut_input(base, 512))
    check_four_card(card, api, base, truth512)
    print("ALL RIGHT", flush=True)


def bench(lib: Path, root: Path) -> None:
    card = Card(0)
    print(card.name, flush=True)
    api = Kind(card, lib, "state")
    base = load_capture(root)
    for n in (9, 32, 64, 256, 512, 1024, 2048, 4096):
        p = cut_input(base, n)
        blocks = (n + 31) // 32
        old_scratch = np.zeros(n * 8192, np.float32)
        new_scratch = np.zeros(blocks * 231936, np.float32)
        common = {
            "projected": Room(card, np.ascontiguousarray(p["projected"])),
            "conv": Room(card, np.ascontiguousarray(p["conv"])),
            "decay": Room(card, np.ascontiguousarray(p["decay"])),
            "bias": Room(card, np.ascontiguousarray(p["bias"])),
            "norm": Room(card, np.ascontiguousarray(p["norm"])),
            "past": Room(card, np.ascontiguousarray(p["past"])),
            "before": Room(card, np.ascontiguousarray(p["before"])),
            "history": Room(card, np.zeros((3, 8192), np.float16)),
            "matrices": Room(card, np.zeros((32, 128, 128), np.float32)),
            "output": Room(card, np.zeros((n, 4096), np.float16)),
        }
        r_old = Room(card, old_scratch)
        r_new = Room(card, new_scratch)
        old_door = api.door("delta", rows=n, keep=1, scratch=r_old, **common)
        new_door = api.door("qwen_block_delta_one", rows=n, keep=1, scratch=r_new, **common)
        # Warmup both.
        old_door()
        new_door()
        card.wait()
        reps = 10 if n <= 512 else 4
        laps = []
        for lap in range(9):
            row = [0.0, 0.0]
            for i in ((0, 1) if lap % 2 == 0 else (1, 0)):
                card.wait()
                time.sleep(0.005)
                row[i] = card.microseconds((old_door, new_door)[i], reps)
            laps.append(row)
        arr = np.array(laps[1:])
        old_med, new_med = float(np.median(arr[:, 0])), float(np.median(arr[:, 1]))
        print(
            f"rows={n:4d}: old={old_med:8.1f} us ({arr[:,0].min():.1f}..{arr[:,0].max():.1f})  "
            f"new={new_med:8.1f} us ({arr[:,1].min():.1f}..{arr[:,1].max():.1f})  "
            f"save={old_med - new_med:8.1f} us/L ({(old_med - new_med)*30/1000:6.2f} ms/pass)",
            flush=True,
        )
        for r in (*common.values(), r_old, r_new):
            r.free()


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--times"]
    do_times = "--times" in sys.argv[1:]
    lib, root = Path(args[0]), Path(args[1])
    if do_times:
        bench(lib, root)
    else:
        check_all(lib, root)
