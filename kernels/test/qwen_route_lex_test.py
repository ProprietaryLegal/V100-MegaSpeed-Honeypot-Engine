# SPDX-License-Identifier: Apache-2.0
"""Verify and time prompt router (experts_route) and PLE n-gram (state_lexical)
against build/base/{ptx,sm} and FP64 on real capture-129 rows and all 40 router layers."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from card import Card, Gate, Kind, Room  # noqa: E402

HALF = np.float16
F32 = np.float32
I32 = np.int32
LEX_STRIDE = 8192 * 3 + 2048


def open_pack(pack: Path) -> tuple[dict, int]:
    with pack.open("rb") as f:
        prefix = f.read(24)
        assert prefix[:8] == b"HONEYPK\0"
        head = json.loads(f.read(int.from_bytes(prefix[12:16], "little")))
    start = pack.stat().st_size - head["data_bytes"]
    return head, start


def unpack_route_choices(rows: int, weights: np.ndarray, perm: np.ndarray, ids: np.ndarray, offsets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Invert (perm, ids, offsets) back into per-row [rows, 8] expert IDs in rank order."""
    slots = rows * 8
    assert int(offsets[slots]) == slots, f"bad final offset {offsets[slots]} != {slots}"
    slot_exp = np.full(slots, -1, dtype=I32)
    prev = 0
    for g in range(slots):
        e = int(ids[g])
        if e < 0:
            assert int(offsets[g]) == slots, f"trailing offset {offsets[g]} != {slots}"
            break
        start = int(offsets[g])
        end = int(offsets[g + 1])
        assert start == prev and end > start, f"bad group {g}: start={start} end={end} prev={prev}"
        p_slice = perm[start:end]
        assert np.all(p_slice[:-1] < p_slice[1:]), f"perm not sorted within expert {e}"
        slot_exp[p_slice] = e
        prev = end
    assert prev == slots and np.all(slot_exp >= 0), "missing slots in dispatch"
    return slot_exp.reshape(rows, 8), weights.reshape(rows, 8)


def fp64_route(hidden: np.ndarray, router: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact FP64 routing: returns (top8_ids, top8_weights, gap_8_9, norm_prod)."""
    x64 = hidden.astype(np.float64)
    w64 = router.astype(np.float64)
    scores = x64 @ w64.T  # [rows, 256]
    rows = scores.shape[0]
    # Stable descending score, ascending expert index on tie
    idx = np.arange(256, dtype=np.int64)
    top8 = np.empty((rows, 8), dtype=I32)
    wts = np.empty((rows, 8), dtype=np.float64)
    gaps = np.empty(rows, dtype=np.float64)
    x_norm = np.linalg.norm(x64, axis=1)
    w_norm_max = float(np.max(np.linalg.norm(w64, axis=1)))
    norm_prod = x_norm * w_norm_max
    for r in range(rows):
        s = scores[r]
        order = np.lexsort((idx, -s))
        t8 = order[:8]
        top8[r] = t8
        gaps[r] = float(s[order[7]] - s[order[8]])
        m = float(s[t8[0]])
        ex = np.exp(s[t8] - m)
        wts[r] = ex / np.sum(ex)
    return top8, wts, gaps, norm_prod


def run_route(card: Card, exp_kind: Kind, hidden: np.ndarray, r_router: Room) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rows = hidden.shape[0]
    r_h = Room(card, np.ascontiguousarray(hidden))
    r_w = Room(card, np.full((rows, 8), np.nan, F32))
    r_p = Room(card, np.full(rows * 8, -1, I32))
    r_i = Room(card, np.full(rows * 8, -1, I32))
    r_o = Room(card, np.full(rows * 8 + 1, -1, I32))
    try:
        call = exp_kind.door("route", rows=rows, hidden=r_h, router=r_router, weights=r_w, perm=r_p, ids=r_i, offsets=r_o)
        call()
        card.wait()
        return r_w.get(), r_p.get(), r_i.get(), r_o.get()
    finally:
        for r in (r_h, r_w, r_p, r_i, r_o):
            r.free()


def check_router(card: Card, old_exp: Kind, new_exp: Kind, data: Path | None) -> None:
    assert data is not None and (data / "tp1/rank0.hpk").is_file(), "need data/tp1/rank0.hpk"
    pack = data / "tp1/rank0.hpk"
    head, start = open_pack(pack)
    cap_x = np.fromfile(data / "capture-129/experts_route.hidden.in", HALF).reshape(-1, 2048)
    n_cap = cap_x.shape[0]
    pad_x = np.vstack([cap_x, cap_x[: 256 - n_cap]])

    routers = sorted(
        (t for t in head["tensors"] if t["name"].endswith(".mlp.gate.weight")),
        key=lambda t: int(t["name"].split(".")[1]),
    )
    assert len(routers) == 40, f"expected 40 routers, got {len(routers)}"

    def summarize(tag: str, stats: dict) -> str:
        return (
            f"{tag}: set_diff={stats['set_diff']}/{stats['total']} "
            f"(exact_tie={stats['set_tie']} near_tie={stats['set_near']} clear={stats['set_clear']}) "
            f"order_diff={stats['ord_diff']} (clear={stats['ord_clear']}) "
            f"w_max={stats['w_max']:.3e} w_rel={stats['w_rel']:.3e}"
        )

    def make_stats() -> dict:
        return dict(total=0, set_diff=0, set_tie=0, set_near=0, set_clear=0, ord_diff=0, ord_clear=0, w_max=0.0, w_err2=0.0, w_ref2=0.0)

    old_st, new_st = make_stats(), make_stats()
    worst_new = []

    for entry in routers:
        w = np.array(np.memmap(pack, mode="r", dtype=HALF, offset=start + entry["offset"], shape=(256, 2048)))
        top64, wt64, gaps, norm_prod = fp64_route(cap_x, w)
        r_w = Room(card, w)
        try:
            ow, op, oi, oo = run_route(card, old_exp, pad_x, r_w)
            nw, np_, ni, no = run_route(card, new_exp, pad_x, r_w)
        finally:
            r_w.free()
        o_ids, o_wts = unpack_route_choices(256, ow, op, oi, oo)
        n_ids, n_wts = unpack_route_choices(256, nw, np_, ni, no)
        o_ids, o_wts = o_ids[:n_cap], o_wts[:n_cap]
        n_ids, n_wts = n_ids[:n_cap], n_wts[:n_cap]

        for label, ids_g, wts_g, st in (("old", o_ids, o_wts, old_st), ("new", n_ids, n_wts, new_st)):
            for r in range(n_cap):
                st["total"] += 1
                g = gaps[r]
                rel_gap = g / max(1e-12, norm_prod[r])
                is_tie = (g == 0.0)
                is_near = (not is_tie) and (rel_gap < 1e-4)
                set_eq = (set(ids_g[r].tolist()) == set(top64[r].tolist()))
                ord_eq = bool(np.array_equal(ids_g[r], top64[r]))
                if not set_eq:
                    st["set_diff"] += 1
                    if is_tie:
                        st["set_tie"] += 1
                    elif is_near:
                        st["set_near"] += 1
                    else:
                        st["set_clear"] += 1
                        if label == "new":
                            worst_new.append((entry["name"], r, g, rel_gap))
                if not ord_eq:
                    st["ord_diff"] += 1
                    if not is_tie and not is_near:
                        st["ord_clear"] += 1
                if set_eq:
                    m64 = {int(e): float(v) for e, v in zip(top64[r], wt64[r])}
                    err = np.array([float(v) - m64[int(e)] for e, v in zip(ids_g[r], wts_g[r])], dtype=np.float64)
                    st["w_max"] = max(st["w_max"], float(np.max(np.abs(err))))
                    st["w_err2"] += float(np.sum(err * err))
                    st["w_ref2"] += float(np.sum(wt64[r] * wt64[r]))

    for st in (old_st, new_st):
        st["w_rel"] = float(np.sqrt(st["w_err2"] / max(1e-30, st["w_ref2"])))

    print("ROUTER 40 layers x 129 capture rows (5160 decisions, prompt rows>=256):", flush=True)
    print("  " + summarize("OLD vs FP64", old_st), flush=True)
    print("  " + summarize("NEW vs FP64", new_st), flush=True)
    if worst_new:
        print(f"  CLEAR NEW MISMATCHES (top 5): {worst_new[:5]}", flush=True)
    assert new_st["set_clear"] == 0, f"router had {new_st['set_clear']} clear set mismatches vs FP64!"

    w0 = np.array(np.memmap(pack, mode="r", dtype=HALF, offset=start + routers[0]["offset"], shape=(256, 2048)))
    rng = np.random.default_rng(20270105)
    x_big = (rng.standard_normal((4096, 2048)) * 0.35).astype(HALF)
    x_big[:n_cap] = cap_x
    r_w0 = Room(card, w0)
    try:
        ref256 = None
        for rows in (1, 7, 8, 129, 255, 256, 257, 513, 1024, 4096):
            ow, op, oi, oo = run_route(card, old_exp, x_big[:rows], r_w0)
            nw, np_, ni, no = run_route(card, new_exp, x_big[:rows], r_w0)
            n_ids, n_wts = unpack_route_choices(rows, nw, np_, ni, no)
            if rows < 256:
                assert np.array_equal(nw.view(np.uint32), ow.view(np.uint32)), f"rows={rows} weights changed"
                assert np.array_equal(np_, op) and np.array_equal(ni, oi) and np.array_equal(no, oo), f"rows={rows} dispatch changed"
            if rows == 256:
                ref256 = (n_ids.copy(), n_wts.copy())
            elif rows in (257, 513, 1024, 4096):
                assert np.array_equal(n_ids[:256], ref256[0]), f"router prefix ids mismatch at rows={rows}"
                assert np.array_equal(n_wts[:256].view(np.uint32), ref256[1].view(np.uint32)), f"router prefix weights mismatch at rows={rows}"
        print("OK experts_route: rows 1..4096 dispatch valid + short<256 bitwise=EXACT + prompt prefix-invariant", flush=True)
    finally:
        r_w0.free()


def e4m3_table() -> np.ndarray:
    lut = np.zeros(256, dtype=np.float64)
    for b in range(256):
        s = -1.0 if (b & 0x80) else 1.0
        e = (b >> 3) & 0xF
        m = b & 0x7
        if e == 15 and m == 7:
            lut[b] = np.nan
        elif e == 0:
            lut[b] = s * (m / 8.0) * (2.0 ** -6)
        else:
            lut[b] = s * (1.0 + m / 8.0) * (2.0 ** (e - 7))
    return lut


def lexical_fp64(features: np.ndarray, scale: float, key: np.ndarray, value: np.ndarray,
                 nk: np.ndarray, nq: np.ndarray, nc: np.ndarray, conv: np.ndarray,
                 past: np.ndarray, wide_in: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rows = features.shape[0]
    lut = e4m3_table()
    x = lut[features] * float(scale)  # [rows, 2048]
    k_all = (x @ key.astype(np.float64).T).reshape(rows, 4, 2048)
    v_all = x @ value.astype(np.float64).T  # [rows, 2048]
    q_all = wide_in.reshape(rows, 4, 2048).astype(np.float64)
    nk64 = nk.reshape(4, 2048).astype(np.float64)
    nq64 = nq.reshape(4, 2048).astype(np.float64)
    nc64 = nc.reshape(4, 2048).astype(np.float64)
    ik = 1.0 / np.sqrt(np.mean(k_all * k_all, axis=2, keepdims=True) + 1e-6)
    iq = 1.0 / np.sqrt(np.mean(q_all * q_all, axis=2, keepdims=True) + 1e-6)
    kn = k_all * ik * (1.0 + nk64[None, :, :])
    qn = q_all * iq * (1.0 + nq64[None, :, :])
    d = np.sum(kn * qn, axis=2, keepdims=True) / np.sqrt(2048.0)
    signed = np.where(d == 0.0, 0.0, np.copysign(np.sqrt(np.maximum(np.abs(d), 1e-6)), d))
    gain = 1.0 / (1.0 + np.exp(-signed))
    g = v_all[:, None, :] * gain
    ig = 1.0 / np.sqrt(np.mean(g * g, axis=2, keepdims=True) + 1e-6)
    normed = (g * ig * (1.0 + nc64[None, :, :])).reshape(rows, 8192)
    normed_h = normed.astype(HALF).astype(np.float64)
    past64 = past.astype(np.float64)
    seq = np.vstack([past64, normed_h])  # [9 + rows, 8192]
    conv64 = conv.astype(np.float64)
    c = (
        seq[0:rows] * conv64[:, 0]
        + seq[3 : rows + 3] * conv64[:, 1]
        + seq[6 : rows + 6] * conv64[:, 2]
        + seq[9 : rows + 9] * conv64[:, 3]
    )
    silu_c = c / (1.0 + np.exp(-c))
    wide_out = wide_in.astype(np.float64) + g.reshape(rows, 8192) + silu_c
    hist_out = seq[rows : rows + 9].astype(HALF)
    return wide_out, hist_out


def load_capture_lex(data: Path) -> dict:
    meta = json.loads((data / "capture-129/state_lexical.json").read_text())
    pack = data / "cut/rank0.hpk"

    def read_w(name: str, shape: tuple[int, ...]) -> np.ndarray:
        off, nbytes = meta["weights"][name]
        arr = np.fromfile(pack, HALF, nbytes // 2, offset=off).reshape(shape)
        assert arr.nbytes == nbytes
        return arr

    rows = meta["args"]["rows"]
    return {
        "rows": rows,
        "scale": float(meta["args"]["scale"]),
        "key": read_w("key", (8192, 2048)),
        "value": read_w("value", (2048, 2048)),
        "nk": read_w("nk", (4, 2048)),
        "nq": read_w("nq", (4, 2048)),
        "nc": read_w("nc", (4, 2048)),
        "conv": read_w("conv", (8192, 4)),
        "features": np.fromfile(data / "capture-129/state_lexical.features.in", np.uint8).reshape(rows, 2048),
        "past": np.fromfile(data / "capture-129/state_lexical.past.in", HALF).reshape(9, 8192),
        "wide_in": np.fromfile(data / "capture-129/state_lexical.wide.in", F32).reshape(rows, 8192),
        "wide_gold": np.fromfile(data / "capture-129/state_lexical.wide.out", F32).reshape(rows, 8192),
        "hist_gold": np.fromfile(data / "capture-129/state_lexical.history.out", HALF).reshape(1, 9, 8192),
    }


def run_lex(card: Card, st_kind: Kind, cap: dict, features: np.ndarray, wide_in: np.ndarray, rooms: dict) -> tuple[np.ndarray, np.ndarray]:
    rows = features.shape[0]
    keep = rows if rows <= 8 else 1
    r_feat = Room(card, np.ascontiguousarray(features))
    r_wide = Room(card, np.ascontiguousarray(wide_in))
    r_hist = Room(card, np.full((keep, 9, 8192), np.nan, HALF))
    r_scr = Room(card, np.zeros((rows, LEX_STRIDE), F32))
    try:
        call = st_kind.door(
            "lexical",
            rows=rows, keep=keep, scale=cap["scale"],
            features=r_feat, key=rooms["key"], value=rooms["value"],
            nk=rooms["nk"], nq=rooms["nq"], nc=rooms["nc"], conv=rooms["conv"],
            past=rooms["past"], history=r_hist, wide=r_wide, scratch=r_scr,
        )
        call()
        card.wait()
        return r_wide.get(), r_hist.get()
    finally:
        for r in (r_feat, r_wide, r_hist, r_scr):
            r.free()


def check_lexical(card: Card, old_st: Kind, new_st: Kind, data: Path | None) -> dict:
    assert data is not None and (data / "capture-129/state_lexical.json").is_file()
    cap = load_capture_lex(data)
    rooms = {k: Room(card, cap[k]) for k in ("key", "value", "nk", "nq", "nc", "conv", "past")}
    try:
        ow, oh = run_lex(card, old_st, cap, cap["features"], cap["wide_in"], rooms)
        nw, nh = run_lex(card, new_st, cap, cap["features"], cap["wide_in"], rooms)
        gold_rel = float(np.linalg.norm(ow.astype(np.float64) - cap["wide_gold"].astype(np.float64)) / max(1e-12, np.linalg.norm(cap["wide_gold"].astype(np.float64))))
        assert gold_rel < 1e-4, f"base lexical wide vs gold rel={gold_rel}"
        ref_w, ref_h = lexical_fp64(
            cap["features"], cap["scale"], cap["key"], cap["value"],
            cap["nk"], cap["nq"], cap["nc"], cap["conv"], cap["past"], cap["wide_in"],
        )
        for tag, w_g, h_g in (("OLD", ow, oh), ("NEW", nw, nh)):
            dw = np.abs(w_g.astype(np.float64) - ref_w)
            rw = np.linalg.norm(dw) / max(1e-12, np.linalg.norm(ref_w))
            off_h = int(np.count_nonzero(h_g[0].view(np.uint16) != ref_h.view(np.uint16)))
            print(f"LEXICAL capture-129 {tag} vs FP64: wide(max={dw.max():.3e} rel={rw:.3e}) hist(off16={off_h}/{ref_h.size})", flush=True)
            assert np.isfinite(dw).all() and rw < 1e-4, f"{tag} lexical wide rel={rw}"

        rng = np.random.default_rng(20270106)
        feat_big = np.tile(cap["features"], (32, 1))[:4096].copy()
        wide_big = (rng.standard_normal((4096, 8192)) * 0.5).astype(F32)
        wide_big[: cap["rows"]] = cap["wide_in"]
        ref129 = nw.copy()
        for rows in (1, 8, 15, 16, 32, 33, 129, 257, 1024, 4096):
            ow_r, oh_r = run_lex(card, old_st, cap, feat_big[:rows], wide_big[:rows], rooms)
            nw_r, nh_r = run_lex(card, new_st, cap, feat_big[:rows], wide_big[:rows], rooms)
            if rows < 16:
                assert np.array_equal(nw_r.view(np.uint32), ow_r.view(np.uint32)), f"lex rows={rows} wide changed"
                assert np.array_equal(nh_r.view(np.uint16), oh_r.view(np.uint16)), f"lex rows={rows} hist changed"
            else:
                dw = np.abs(nw_r.astype(np.float64) - ow_r.astype(np.float64))
                rw = np.linalg.norm(dw) / max(1e-12, np.linalg.norm(ow_r.astype(np.float64)))
                assert np.isfinite(dw).all() and rw < 1e-4, f"lex rows={rows} rel vs old={rw}"
            if rows in (257, 1024, 4096):
                assert np.array_equal(nw_r[:129].view(np.uint32), ref129.view(np.uint32)), f"lex prefix mismatch at rows={rows}"
        print("OK state_lexical: rows 1..4096 verified + short<16 bitwise=EXACT + prompt prefix-invariant", flush=True)
    finally:
        for r in rooms.values():
            r.free()
    return cap


def time_all(card: Card, old_exp: Kind, new_exp: Kind, old_st: Kind, new_st: Kind, data: Path, cap: dict) -> None:
    pack = data / "tp1/rank0.hpk"
    head, start = open_pack(pack)
    entry = next(t for t in head["tensors"] if t["name"] == "layers.0.mlp.gate.weight")
    w0 = np.array(np.memmap(pack, mode="r", dtype=HALF, offset=start + entry["offset"], shape=(256, 2048)))
    rng = np.random.default_rng(99)
    r_w0 = Room(card, w0)
    try:
        for rows in (4096, 1024, 513, 256):
            x_h = (rng.standard_normal((rows, 2048)) * 0.35).astype(HALF)
            r_h = Room(card, x_h)
            r_w = Room(card, np.zeros((rows, 8), F32))
            r_p = Room(card, np.zeros(rows * 8, I32))
            r_i = Room(card, np.zeros(rows * 8, I32))
            r_o = Room(card, np.zeros(rows * 8 + 1, I32))
            try:
                c_old = old_exp.door("route", rows=rows, hidden=r_h, router=r_w0, weights=r_w, perm=r_p, ids=r_i, offsets=r_o)
                c_new = new_exp.door("route", rows=rows, hidden=r_h, router=r_w0, weights=r_w, perm=r_p, ids=r_i, offsets=r_o)
                for _ in range(3):
                    c_old()
                    c_new()
                card.wait()
                reps = 6 if rows == 4096 else 12
                ot, nt = [], []
                for p in range(12):
                    if p % 2 == 0:
                        to = card.microseconds(c_old, reps)
                        tn = card.microseconds(c_new, reps)
                    else:
                        tn = card.microseconds(c_new, reps)
                        to = card.microseconds(c_old, reps)
                    ot.append(to)
                    nt.append(tn)
                mo, mn = float(np.median(ot)), float(np.median(nt))
                wins = sum(1 for a, b in zip(ot, nt) if b < a)
                extra = f" | 40x={(mn - mo) * 40 / 1000.0:+.2f} ms/pass" if rows == 4096 else ""
                print(f"ABAB experts_route rows={rows:4d}: old={mo:7.1f} us -> new={mn:7.1f} us ({(mn-mo)/mo*100:+6.2f}%) wins={wins}/12{extra}", flush=True)
            finally:
                for r in (r_h, r_w, r_p, r_i, r_o):
                    r.free()
    finally:
        r_w0.free()

    rooms = {k: Room(card, cap[k]) for k in ("key", "value", "nk", "nq", "nc", "conv", "past")}
    try:
        for rows in (4096, 1024, 513, 129):
            feat_h = np.tile(cap["features"], (32, 1))[:rows].copy()
            wide_h = (rng.standard_normal((rows, 8192)) * 0.5).astype(F32)
            r_feat = Room(card, feat_h)
            r_wide = Room(card, wide_h)
            r_hist = Room(card, np.zeros((1, 9, 8192), HALF))
            r_scr = Room(card, np.zeros((rows, LEX_STRIDE), F32))
            try:
                c_old = old_st.door("lexical", rows=rows, keep=1, scale=cap["scale"], features=r_feat, key=rooms["key"], value=rooms["value"], nk=rooms["nk"], nq=rooms["nq"], nc=rooms["nc"], conv=rooms["conv"], past=rooms["past"], history=r_hist, wide=r_wide, scratch=r_scr)
                c_new = new_st.door("lexical", rows=rows, keep=1, scale=cap["scale"], features=r_feat, key=rooms["key"], value=rooms["value"], nk=rooms["nk"], nq=rooms["nq"], nc=rooms["nc"], conv=rooms["conv"], past=rooms["past"], history=r_hist, wide=r_wide, scratch=r_scr)
                for _ in range(3):
                    c_old()
                    c_new()
                card.wait()
                reps = 2 if rows == 4096 else 6
                ot, nt = [], []
                for p in range(12):
                    if p % 2 == 0:
                        to = card.microseconds(c_old, reps)
                        tn = card.microseconds(c_new, reps)
                    else:
                        tn = card.microseconds(c_new, reps)
                        to = card.microseconds(c_old, reps)
                    ot.append(to)
                    nt.append(tn)
                mo, mn = float(np.median(ot)), float(np.median(nt))
                wins = sum(1 for a, b in zip(ot, nt) if b < a)
                print(f"ABAB state_lexical rows={rows:4d}: old={mo:7.1f} us -> new={mn:7.1f} us ({(mn-mo)/mo*100:+6.2f}%) wins={wins}/12", flush=True)
            finally:
                for r in (r_feat, r_wide, r_hist, r_scr):
                    r.free()
    finally:
        for r in rooms.values():
            r.free()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("lib_dir", type=Path)
    ap.add_argument("data_dir", type=Path, nargs="?", default=None)
    ap.add_argument("--times", action="store_true")
    args = ap.parse_args()

    new_dir = args.lib_dir.resolve()
    base_dir = new_dir.parent.parent / "base" / new_dir.name
    card = Card(0)
    print(f"Card: {card.name} | new={new_dir} | base={base_dir}", flush=True)
    old_exp, new_exp = Kind(card, base_dir, "experts"), Kind(card, new_dir, "experts")
    old_st, new_st = Kind(card, base_dir, "state"), Kind(card, new_dir, "state")
    check_router(card, old_exp, new_exp, args.data_dir)
    cap = check_lexical(card, old_st, new_st, args.data_dir)
    if args.times:
        time_all(card, old_exp, new_exp, old_st, new_st, args.data_dir, cap)
    print("PASS", flush=True)


if __name__ == "__main__":
    main()
