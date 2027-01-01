# SPDX-License-Identifier: Apache-2.0
"""b2_edge_cases.py LIB_DIR

Exercises the untested paths of `old-decode` b273533e (`final-r4/ptx` vs `base/ptx`):
  1. `links_host_settle_tap` vs `base` (`links_host_settle` + `state_tap`) — never run by any test!
     Tests both `asked == 0` and `asked != 0` (host reply populated at `Output`/`Answered`).
  2. `state_seed_stamp` with non-zero pre-filled `wide`/`pre`/`mix`.
  3. `attention_latent_clock_both` with `first != 0` and non-zero pre-filled `valid0`/`valid1`.
  4. `attention_latent_compress_single` with dirty `state` (`0xDEADBEEF`) plus Fault 14 and Fault 15.
  5. `draft_spark_flat_head` with `meta[7] > rows == 1` (`Job::Last` end of prompt).
"""
from __future__ import annotations

import ctypes as C
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "kernels" / "test"))
from card import Card, Kind, Room  # noqa: E402


def open_base(card: Card, folder: Path, name: str, forms: dict[str, type[C.Structure]]) -> Kind:
    obj = Kind.__new__(Kind)
    obj.card, obj.name, obj.forms = card, name, forms
    obj.lib = C.CDLL(str(folder / f"libhoneypot_{name}.so"))
    obj.why = getattr(obj.lib, f"{name}_why")
    obj.why.restype = C.c_char_p
    obj.said(getattr(obj.lib, f"{name}_open")(card.queue))
    return obj


def assert_same_bytes(what: str, got: np.ndarray, want: np.ndarray) -> None:
    assert got.shape == want.shape and got.dtype == want.dtype, what
    bad = np.flatnonzero(got.reshape(-1).view(np.uint8) != want.reshape(-1).view(np.uint8))
    if len(bad):
        raise AssertionError(f"{what}: {len(bad)} of {got.nbytes} bytes differ, first at {bad[0]}")

H = 5120
V = 129280
ROWS = 6
SETTLE_MAIL_BYTES = 491520
NEXT_BYTES = 1976832
EMPTY_U32 = 0x7F7F7F7F

# mailbox.cuh constants (in u32 words)
MB_ROWS = 4092
MB_PAIRS = 2560
MB_PICKS = 32
MB_INPUT = MB_PICKS + MB_ROWS * 12
MB_OUTPUT = MB_INPUT + MB_ROWS * MB_PAIRS
MB_LOG = MB_OUTPUT + MB_ROWS * MB_PAIRS
MB_LEFT = MB_LOG + 4 * 40 * 36
MB_ASKS = MB_LEFT + 4 * 2 * 40 * 384
MB_ANSWERED = MB_ASKS + 96
MB_WAITING = 20
MB_APART = 8
MB_WORDS = 22020096


def make_struct(name: str, fields: list[tuple[str, object]]) -> type[C.Structure]:
    return type(name, (C.Structure,), {"_fields_": fields})


LINKS_FORMS = {
    "links_host_settle": make_struct("links_host_settle", [
        ("rows", C.c_int32), ("rank", C.c_int32),
        ("status", C.c_void_p), ("mail0", C.c_void_p), ("mail1", C.c_void_p),
        ("mail2", C.c_void_p), ("mail3", C.c_void_p),
        ("part", C.c_void_p), ("routes", C.c_void_p), ("weights", C.c_void_p),
        ("mix", C.c_void_p), ("pre", C.c_void_p), ("next", C.c_void_p),
        ("wide", C.c_void_p), ("hidden", C.c_void_p), ("sums", C.c_void_p),
        ("told", C.c_void_p), ("asked", C.c_void_p), ("reply", C.c_void_p),
        ("turn", C.c_void_p), ("layer", C.c_int32),
    ]),
    "links_host_settle_tap": make_struct("links_host_settle_tap", [
        ("rows", C.c_int32), ("rank", C.c_int32),
        ("status", C.c_void_p), ("mail0", C.c_void_p), ("mail1", C.c_void_p),
        ("mail2", C.c_void_p), ("mail3", C.c_void_p),
        ("part", C.c_void_p), ("routes", C.c_void_p), ("weights", C.c_void_p),
        ("mix", C.c_void_p), ("pre", C.c_void_p), ("next", C.c_void_p),
        ("wide", C.c_void_p), ("hidden", C.c_void_p), ("sums", C.c_void_p),
        ("told", C.c_void_p), ("asked", C.c_void_p), ("reply", C.c_void_p),
        ("turn", C.c_void_p), ("layer", C.c_int32), ("tap", C.c_void_p),
    ]),
}
assert C.sizeof(LINKS_FORMS["links_host_settle"]) == 160
assert C.sizeof(LINKS_FORMS["links_host_settle_tap"]) == 168

STATE_FORMS = {
    "state_tap": make_struct("state_tap", [
        ("rows", C.c_int32), ("wide", C.c_void_p), ("mean", C.c_void_p),
    ]),
    "state_seed": make_struct("state_seed", [
        ("rows", C.c_int32), ("ids", C.c_void_p), ("table", C.c_void_p),
        ("wide", C.c_void_p), ("pre", C.c_void_p), ("mix", C.c_void_p),
    ]),
    "state_seed_stamp": make_struct("state_seed_stamp", [
        ("rows", C.c_int32), ("ids", C.c_void_p), ("table", C.c_void_p), ("meta", C.c_void_p),
        ("wide", C.c_void_p), ("pre", C.c_void_p), ("mix", C.c_void_p),
        ("kept", C.c_void_p), ("positions", C.c_void_p), ("angles", C.c_void_p), ("clear", C.c_void_p),
    ]),
}
assert C.sizeof(STATE_FORMS["state_seed_stamp"]) == 88

ATTN_FORMS = {
    "attention_latent_clock": make_struct("attention_latent_clock", [
        ("rows", C.c_int32), ("first", C.c_int32), ("indexed", C.c_int32),
        ("meta", C.c_void_p), ("positions", C.c_void_p), ("valid", C.c_void_p),
        ("angles", C.c_void_p), ("scores", C.c_void_p), ("taken", C.c_void_p), ("made", C.c_void_p),
    ]),
    "attention_latent_clock_both": make_struct("attention_latent_clock_both", [
        ("rows", C.c_int32), ("first", C.c_int32), ("meta", C.c_void_p),
        ("positions0", C.c_void_p), ("valid0", C.c_void_p), ("angles0", C.c_void_p),
        ("positions1", C.c_void_p), ("valid1", C.c_void_p), ("angles1", C.c_void_p),
    ]),
    "attention_latent_reset": make_struct("attention_latent_reset", [
        ("status", C.c_void_p), ("rows", C.c_int32), ("meta", C.c_void_p),
        ("state", C.c_void_p), ("positions", C.c_void_p), ("valid", C.c_void_p),
        ("angles", C.c_void_p), ("partial", C.c_void_p), ("tails", C.c_void_p),
    ]),
    "attention_latent_single": make_struct("attention_latent_single", [
        ("rows", C.c_int32), ("hidden", C.c_void_p), ("matrix", C.c_void_p), ("state", C.c_void_p),
    ]),
    "attention_latent_append": make_struct("attention_latent_append", [
        ("status", C.c_void_p), ("rows", C.c_int32), ("ratio", C.c_int32), ("groups", C.c_int32),
        ("state", C.c_void_p), ("positions", C.c_void_p), ("valid", C.c_void_p), ("angles", C.c_void_p),
        ("norm", C.c_void_p), ("key_norm", C.c_void_p), ("wk", C.c_void_p),
        ("partial", C.c_void_p), ("tails", C.c_void_p), ("cache", C.c_void_p),
        ("compact", C.c_void_p), ("turned", C.c_void_p),
    ]),
    "attention_latent_compress_single": make_struct("attention_latent_compress_single", [
        ("status", C.c_void_p), ("rows", C.c_int32), ("groups", C.c_int32),
        ("meta", C.c_void_p), ("hidden", C.c_void_p), ("matrix", C.c_void_p),
        ("norm", C.c_void_p), ("key_norm", C.c_void_p), ("wk", C.c_void_p),
        ("cache", C.c_void_p), ("state", C.c_void_p), ("positions", C.c_void_p),
        ("valid", C.c_void_p), ("angles", C.c_void_p), ("compact", C.c_void_p), ("turned", C.c_void_p),
    ]),
}
assert C.sizeof(ATTN_FORMS["attention_latent_clock_both"]) == 64
assert C.sizeof(ATTN_FORMS["attention_latent_compress_single"]) == 120

DRAFT_FORMS = {
    "draft_spark_stamp": make_struct("draft_spark_stamp", [
        ("rows", C.c_int32), ("meta", C.c_void_p), ("following", C.c_void_p),
        ("kept", C.c_void_p), ("positions", C.c_void_p), ("angles", C.c_void_p), ("clear", C.c_void_p),
    ]),
    "draft_spark_flat": make_struct("draft_spark_flat", [
        ("rows", C.c_int32), ("wide", C.c_void_p), ("pre", C.c_void_p), ("meta", C.c_void_p),
        ("dice", C.c_void_p), ("anchor", C.c_void_p), ("hidden", C.c_void_p),
        ("positions", C.c_void_p), ("trust", C.c_void_p), ("control", C.c_void_p),
    ]),
    "draft_spark_head": make_struct("draft_spark_head", [
        ("rows", C.c_int32), ("input", C.c_void_p), ("norm", C.c_void_p), ("projection", C.c_void_p),
        ("output", C.c_void_p), ("woven", C.c_void_p), ("trust", C.c_void_p),
    ]),
    "draft_spark_flat_head": make_struct("draft_spark_flat_head", [
        ("rows", C.c_int32), ("wide", C.c_void_p), ("pre", C.c_void_p), ("input", C.c_void_p),
        ("meta", C.c_void_p), ("dice", C.c_void_p), ("anchor", C.c_void_p),
        ("norm", C.c_void_p), ("projection", C.c_void_p), ("output", C.c_void_p),
        ("woven", C.c_void_p), ("positions", C.c_void_p), ("trust", C.c_void_p), ("control", C.c_void_p),
    ]),
}


def make_settle_mail(rng: np.random.Generator, rank: int, rows: int) -> np.ndarray:
    buf = np.full((2, 4, 6, H // 2), EMPTY_U32, dtype=np.uint32)
    for c in range(4):
        if c == rank:
            continue
        vals = (rng.standard_normal((rows, H)) * 0.25).astype(np.float16).view(np.uint32).reshape(rows, H // 2)
        vals = np.where(vals == EMPTY_U32, np.uint32(0), vals)
        buf[0, c, :rows, :] = vals
    return buf.view(np.uint8).reshape(-1).copy()


def check_host_settle_tap(card: Card, links_o: Kind, links_b: Kind, state_b: Kind, rng: np.random.Generator) -> None:
    rooms: list[Room] = []
    mk = lambda arr: (rooms.append(Room(card, arr)), rooms[-1])[1]  # noqa: E731
    try:
        part_np = (rng.standard_normal((ROWS, H)) * 0.25).astype(np.float16)
        routes_np = (rng.standard_normal((ROWS * 6, H)) * 0.2).astype(np.float16)
        weights_np = rng.uniform(0.05, 0.3, size=(ROWS, 6)).astype(np.float32)
        mix_np = rng.uniform(0.1, 0.5, size=(ROWS, 20)).astype(np.float32)
        pre_np = rng.uniform(0.1, 0.5, size=(ROWS, 4)).astype(np.float32)
        wide0 = (rng.standard_normal((ROWS, 4, H)) * 0.5).astype(np.float32)
        next_np = (rng.standard_normal(NEXT_BYTES // 4) * 0.05).astype(np.float32).view(np.uint8)
        reply_np = np.zeros(MB_WORDS, dtype=np.uint32)
        turn_val = 7
        layer = 37
        req_num = turn_val * 64 + layer + 1
        for w in range(MB_WAITING):
            reply_np[MB_ANSWERED + w * MB_APART] = req_num
        out_vals = (rng.standard_normal((ROWS, H)) * 0.15).astype(np.float16).view(np.uint32).reshape(-1)
        reply_np[MB_OUTPUT : MB_OUTPUT + len(out_vals)] = out_vals

        part_r, routes_r, weights_r = mk(part_np), mk(routes_np), mk(weights_np)
        mix_r, pre_r, next_r, reply_r = mk(mix_np), mk(pre_np), mk(next_np), mk(reply_np)
        turn_r = mk(np.array([turn_val], np.uint32))

        for rows, rank, with_host in ((6, 0, False), (6, 2, True), (3, 1, True), (1, 3, True)):
            asked_np = np.array([0x00150003, 0x00000001, 0x00150003, 0x00000001], np.uint32) if with_host else np.zeros(4, np.uint32)
            asked_r = mk(asked_np)
            mail_np = make_settle_mail(rng, rank, rows)
            empty_mail = np.full(SETTLE_MAIL_BYTES, 0x7F, dtype=np.uint8)
            mails_o = [mk(mail_np.copy() if c == rank else empty_mail.copy()) for c in range(4)]
            mails_b = [mk(mail_np.copy() if c == rank else empty_mail.copy()) for c in range(4)]
            st_o, st_b = mk(np.zeros(256, np.uint8)), mk(np.zeros(256, np.uint8))
            wide_o, wide_b = mk(wide0[:rows].copy()), mk(wide0[:rows].copy())
            hid_o, hid_b = mk(np.zeros((rows, H), np.float16)), mk(np.zeros((rows, H), np.float16))
            sums_o, sums_b = mk(np.zeros((6, 80, 32), np.float32)), mk(np.zeros((6, 80, 32), np.float32))
            told_o, told_b = mk(np.zeros((60, 64), np.uint32)), mk(np.zeros((60, 64), np.uint32))
            tap_o, tap_b = mk(np.full((rows, H), 3.0, np.float16)), mk(np.full((rows, H), 7.0, np.float16))

            kw = dict(
                rows=rows, rank=rank, part=part_r, routes=routes_r, weights=weights_r,
                mix=mix_r, pre=pre_r, next=next_r, asked=asked_r, reply=reply_r, turn=turn_r, layer=layer,
            )
            links_b.door("host_settle", status=st_b, mail0=mails_b[0], mail1=mails_b[1], mail2=mails_b[2], mail3=mails_b[3],
                         wide=wide_b, hidden=hid_b, sums=sums_b, told=told_b, **kw)()
            state_b.door("tap", rows=rows, wide=wide_b, mean=tap_b)()
            links_o.door("host_settle_tap", status=st_o, mail0=mails_o[0], mail1=mails_o[1], mail2=mails_o[2], mail3=mails_o[3],
                         wide=wide_o, hidden=hid_o, sums=sums_o, told=told_o, tap=tap_o, **kw)()
            card.wait()
            assert int(st_o.get()[:4].view(np.uint32)[0]) == 0 and int(st_b.get()[:4].view(np.uint32)[0]) == 0
            tag = f"host_settle_tap rows={rows} rank={rank} host={with_host}"
            assert_same_bytes(f"{tag} wide", wide_o.get(), wide_b.get())
            assert_same_bytes(f"{tag} hidden", hid_o.get(), hid_b.get())
            assert_same_bytes(f"{tag} sums", sums_o.get(), sums_b.get())
            assert_same_bytes(f"{tag} tap", tap_o.get(), tap_b.get())
            assert_same_bytes(f"{tag} told", told_o.get(), told_b.get())
            for c in range(4):
                assert_same_bytes(f"{tag} mail[{c}]", mails_o[c].get(), mails_b[c].get())
        print("PASS  links_host_settle_tap: bit-for-bit == base host_settle+state_tap (rows=1..6, host=False/True, all 4 mails)", flush=True)
    finally:
        for r in rooms:
            r.free()


def check_dirty_seed_stamp(card: Card, state_o: Kind, state_b: Kind, draft_b: Kind, rng: np.random.Generator) -> None:
    rooms: list[Room] = []
    mk = lambda arr: (rooms.append(Room(card, arr)), rooms[-1])[1]  # noqa: E731
    try:
        table_np = np.zeros((V, H), np.uint16)
        ids = [0, 7, 4242, 99999, 129279]
        for idx in ids:
            vals = (rng.standard_normal(H) * 0.5).astype(np.float32)
            table_np[idx] = (vals.view(np.uint32) >> 16).astype(np.uint16)
        table_r = mk(table_np)
        ids_r = mk(np.array(ids, np.int32))
        meta_r = mk(np.array([1, 12345, 0, 0, 0, 0, 0, 5], np.int32))
        wide_o, wide_b = mk(np.full((5, 4, H), 9.0, np.float32)), mk(np.full((5, 4, H), 9.0, np.float32))
        pre_o, pre_b = mk(np.full((5, 4), 9.0, np.float32)), mk(np.full((5, 4), 9.0, np.float32))
        mix_o, mix_b = mk(np.full((5, 20), 9.0, np.float32)), mk(np.full((5, 20), 9.0, np.float32))
        kept_o, kept_b = mk(np.full(1, -1, np.int32)), mk(np.full(1, -1, np.int32))
        pos_o, pos_b = mk(np.full(5, 99, np.uint64)), mk(np.full(5, 99, np.uint64))
        ang_o, ang_b = mk(np.full((5, 64), 3.0, np.float32)), mk(np.full((5, 64), 3.0, np.float32))
        clr_o, clr_b = mk(np.full(4162, 7, np.int32)), mk(np.full(4162, 7, np.int32))
        state_b.door("seed", rows=5, ids=ids_r, table=table_r, wide=wide_b, pre=pre_b, mix=mix_b)()
        draft_b.door("spark_stamp", rows=5, meta=meta_r, following=None, kept=kept_b, positions=pos_b, angles=ang_b, clear=clr_b)()
        state_o.door("seed_stamp", rows=5, ids=ids_r, table=table_r, meta=meta_r,
                     wide=wide_o, pre=pre_o, mix=mix_o, kept=kept_o, positions=pos_o, angles=ang_o, clear=clr_o)()
        card.wait()
        for n, go, gb in (("wide", wide_o, wide_b), ("pre", pre_o, pre_b), ("mix", mix_o, mix_b),
                          ("kept", kept_o, kept_b), ("pos", pos_o, pos_b), ("ang", ang_o, ang_b), ("clr", clr_o, clr_b)):
            assert_same_bytes(f"dirty_seed_stamp {n}", go.get(), gb.get())
        print("PASS  state_seed_stamp (dirty wide/pre/mix): bit-for-bit == base", flush=True)
    finally:
        for r in rooms:
            r.free()


def check_clock_both_and_single(card: Card, attn_o: Kind, attn_b: Kind, rng: np.random.Generator) -> None:
    rooms: list[Room] = []
    mk = lambda arr: (rooms.append(Room(card, arr)), rooms[-1])[1]  # noqa: E731
    try:
        # clock_both with first=37 and dirty valid0/valid1 = 0xFF
        meta_r = mk(np.array([1, 1234, 0, 0, 0, 0, 0, 3], np.int32))
        p0_o, p0_b = mk(np.full(6, 99, np.uint64)), mk(np.full(6, 99, np.uint64))
        v0_o, v0_b = mk(np.full(6, 0xFF, np.uint8)), mk(np.full(6, 0xFF, np.uint8))
        a0_o, a0_b = mk(np.full((6, 64), 3.0, np.float32)), mk(np.full((6, 64), 3.0, np.float32))
        p1_o, p1_b = mk(np.full(6, 99, np.uint64)), mk(np.full(6, 99, np.uint64))
        v1_o, v1_b = mk(np.full(6, 0xFF, np.uint8)), mk(np.full(6, 0xFF, np.uint8))
        a1_o, a1_b = mk(np.full((6, 64), 3.0, np.float32)), mk(np.full((6, 64), 3.0, np.float32))
        attn_b.door("latent_clock", rows=3, first=37, indexed=False, meta=meta_r, positions=p0_b, valid=v0_b, angles=a0_b, scores=None, taken=None, made=None)()
        attn_b.door("latent_clock", rows=3, first=37, indexed=True, meta=meta_r, positions=p1_b, valid=v1_b, angles=a1_b, scores=None, taken=None, made=None)()
        attn_o.door("latent_clock_both", rows=3, first=37, meta=meta_r, positions0=p0_o, valid0=v0_o, angles0=a0_o, positions1=p1_o, valid1=v1_o, angles1=a1_o)()
        card.wait()
        for n, go, gb in (("p0", p0_o, p0_b), ("v0", v0_o, v0_b), ("a0", a0_o, a0_b), ("p1", p1_o, p1_b), ("v1", v1_o, v1_b), ("a1", a1_o, a1_b)):
            assert_same_bytes(f"clock_both_first37 {n}", go.get(), gb.get())
        print("PASS  attention_latent_clock_both (first=37, dirty valid): bit-for-bit == base", flush=True)

        # compress_single with dirty state (0xDE) + Fault 14 + Fault 15
        groups = 8192
        hid_r = mk((rng.standard_normal((6, 5120)) * 0.4).astype(np.float16))
        mat_r = mk((rng.standard_normal((512, 5120)) * 0.05).astype(np.float16))
        norm_r = mk(rng.uniform(0.5, 1.5, size=(512,)).astype(np.float32))
        knorm_r = mk(rng.uniform(0.5, 1.5, size=(128,)).astype(np.float32))
        wk_r = mk((rng.standard_normal((8, 4, 16, 32, 4)) * 0.05).astype(np.float32))
        cache0 = rng.integers(0, 256, size=(groups, 356), dtype=np.uint8)
        cache_o, cache_b = mk(cache0.copy()), mk(cache0.copy())
        state_o, state_b = mk(np.full(26144, 0xDE, np.uint8)), mk(np.full(26144, 0xDE, np.uint8))
        st_o, st_b = mk(np.zeros(1, np.uint32)), mk(np.zeros(1, np.uint32))
        meta6 = mk(np.array([1, 1000, 0, 0, 0, 0, 0, 6], np.int32))
        pos_o, pos_b = mk(np.zeros(6, np.uint64)), mk(np.zeros(6, np.uint64))
        val_o, val_b = mk(np.zeros(6, np.uint8)), mk(np.zeros(6, np.uint8))
        ang_o, ang_b = mk(np.zeros((7, 64), np.float32)), mk(np.zeros((7, 64), np.float32))
        cmp_o, cmp_b = mk(np.zeros((6, 512), np.float16)), mk(np.zeros((6, 512), np.float16))
        trn_o, trn_b = mk(np.zeros((6, 128), np.float16)), mk(np.zeros((6, 128), np.float16))
        attn_b.door("latent_reset", status=st_b, rows=6, meta=meta6, state=state_b, positions=pos_b, valid=val_b, angles=ang_b, partial=None, tails=None)()
        attn_b.door("latent_single", rows=6, hidden=hid_r, matrix=mat_r, state=state_b)()
        attn_b.door("latent_append", status=st_b, rows=6, ratio=1, groups=groups, state=state_b, positions=pos_b, valid=val_b, angles=ang_b,
                    norm=norm_r, key_norm=knorm_r, wk=wk_r, partial=None, tails=None, cache=cache_b, compact=cmp_b, turned=trn_b)()
        attn_o.door("latent_compress_single", status=st_o, rows=6, groups=groups, meta=meta6, hidden=hid_r, matrix=mat_r,
                    norm=norm_r, key_norm=knorm_r, wk=wk_r, cache=cache_o, state=state_o, positions=pos_o, valid=val_o,
                    angles=ang_o, compact=cmp_o, turned=trn_o)()
        card.wait()
        assert int(st_o.get()[0]) == 0 and int(st_b.get()[0]) == 0
        assert_same_bytes("compress_single dirty compact", cmp_o.get(), cmp_b.get())
        assert_same_bytes("compress_single dirty turned", trn_o.get(), trn_b.get())
        assert_same_bytes("compress_single dirty cache", cache_o.get(), cache_b.get())

        for fault_code, bad_first in ((14, 1048575), (15, groups)):
            st_o.put(np.zeros(1, np.uint32))
            bm = mk(np.array([1, bad_first, 0, 0, 0, 0, 0, 6], np.int32))
            attn_o.door("latent_compress_single", status=st_o, rows=6, groups=groups, meta=bm, hidden=hid_r, matrix=mat_r,
                        norm=norm_r, key_norm=knorm_r, wk=wk_r, cache=cache_o, state=state_o, positions=pos_o, valid=val_o,
                        angles=ang_o, compact=cmp_o, turned=trn_o)()
            card.wait()
            assert int(st_o.get()[0]) == fault_code, f"compress_single expected fault {fault_code}, got {st_o.get()[0]}"
        print("PASS  attention_latent_compress_single (dirty state, faults 14/15): bit-for-bit == base", flush=True)
    finally:
        for r in rooms:
            r.free()


def check_flat_head_job_last(card: Card, draft_o: Kind, draft_b: Kind, rng: np.random.Generator) -> None:
    rooms: list[Room] = []
    mk = lambda arr: (rooms.append(Room(card, arr)), rooms[-1])[1]  # noqa: E731
    try:
        wide_r = mk((rng.standard_normal((1, 4, H)) * 0.5).astype(np.float32))
        pre_r = mk(rng.uniform(0.1, 0.9, size=(1, 4)).astype(np.float32))
        norm_r = mk(rng.uniform(0.5, 1.5, size=(H,)).astype(np.float32))
        dice_r = mk(np.array([0x12345678, 0x23456789, 0, np.float32(-1.0).view(np.int32)], np.int32))
        meta_r = mk(np.array([1, 5000, 0, 0, 77, 0, 0, 1024], np.int32))  # Job::Last: m[7]=1024 > rows=1
        hid_b = mk(np.zeros((1, H), np.float32))
        out_o, out_b = mk(np.full((640, 8, 8), 3.0, np.float16)), mk(np.full((640, 8, 8), 3.0, np.float16))
        pos_o, pos_b = mk(np.full(1, 99, np.uint64)), mk(np.full(1, 88, np.uint64))
        tr_o, tr_b = mk(np.full(10, 7.0, np.float32)), mk(np.full(10, 7.0, np.float32))
        ctl_o, ctl_b = mk(np.full(16, 55, np.int32)), mk(np.full(16, 55, np.int32))

        draft_b.door("spark_flat", rows=1, wide=wide_r, pre=pre_r, meta=meta_r, dice=dice_r, anchor=None,
                     hidden=hid_b, positions=pos_b, trust=tr_b, control=ctl_b)()
        draft_b.door("spark_head", rows=1, input=hid_b, norm=norm_r, projection=None, output=None, woven=out_b, trust=None)()
        draft_o.door("spark_flat_head", rows=1, wide=wide_r, pre=pre_r, input=None, meta=meta_r, dice=dice_r, anchor=None,
                     norm=norm_r, projection=None, output=None, woven=out_o, positions=pos_o, trust=tr_o, control=ctl_o)()
        card.wait()
        assert int(pos_o.get()[0]) == 6023, f"expected 5000+1024-1=6023, got {pos_o.get()[0]}"
        assert_same_bytes("flat_head Job::Last pos", pos_o.get(), pos_b.get())
        assert_same_bytes("flat_head Job::Last woven", out_o.get()[:, :1, :], out_b.get()[:, :1, :])
        assert_same_bytes("flat_head Job::Last trust", tr_o.get(), tr_b.get())
        assert_same_bytes("flat_head Job::Last control", ctl_o.get(), ctl_b.get())
        print("PASS  draft_spark_flat_head (Job::Last m[7]=1024 > rows=1): bit-for-bit == base", flush=True)
    finally:
        for r in rooms:
            r.free()


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: b2_edge_cases.py LIB_DIR")
    lib_dir = Path(sys.argv[1]).resolve()
    base_dir = (lib_dir.parents[1] / "base" / lib_dir.name).resolve()
    assert base_dir.is_dir() and base_dir != lib_dir

    card = Card(0)
    print(f"GPU: {card.name} | lib={lib_dir} | base={base_dir}", flush=True)
    links_o = open_base(card, lib_dir, "links", LINKS_FORMS)
    links_b = open_base(card, base_dir, "links", LINKS_FORMS)
    state_o = open_base(card, lib_dir, "state", STATE_FORMS)
    state_b = open_base(card, base_dir, "state", STATE_FORMS)
    attn_o = open_base(card, lib_dir, "attention", ATTN_FORMS)
    attn_b = open_base(card, base_dir, "attention", ATTN_FORMS)
    draft_o = open_base(card, lib_dir, "draft", DRAFT_FORMS)
    draft_b = open_base(card, base_dir, "draft", DRAFT_FORMS)
    rng = np.random.default_rng(20270102)

    check_host_settle_tap(card, links_o, links_b, state_b, rng)
    check_dirty_seed_stamp(card, state_o, state_b, draft_b, rng)
    check_clock_both_and_single(card, attn_o, attn_b, rng)
    check_flat_head_job_last(card, draft_o, draft_b, rng)
    print("ALL HELD", flush=True)


if __name__ == "__main__":
    main()
