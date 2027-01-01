# SPDX-License-Identifier: Apache-2.0
"""qwen_lexed_one_test.py LIBS DATA [--times]: one-card n-gram features and lexed update + mixer, held against FP64 and state_lexical."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

KERNELS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(KERNELS / p) for p in ("test", "links/tests", "experts/test", "state")]
from card import Card, Kind, Room  # noqa: E402
from qwen_letters import FLOAT, HALF, HIDDEN, INNER, MOST, PARTS, ROWS, STREAMS, errors, mixed, rounded, same, shown, sigmoid  # noqa: E402
from qwen_lexed_test import CHATS, FRONT, NAMES, PAST, SCALE, SLOTS, WIDE, Update, before, cut, whose  # noqa: E402
from qwen_moe import Pack, mixer, record  # noqa: E402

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
MAIL1 = np.dtype([("values", FLOAT, (1, HIDDEN // 8, MOST, 8)), ("gains", FLOAT, (STREAMS, MOST))])
assert POST1.itemsize == 419584 and WORK1.itemsize == 2360128 and MAIL1.itemsize == 131328


def left(mail: np.void) -> bool:
    return any(mail[k].view(np.uint32).any() for k in MAIL1.names)


class LexedOne:
    def __init__(self, card: Card, state: Kind, pack: Pack, features: np.ndarray, past: dict[int, np.ndarray], wide: np.ndarray, gains: np.ndarray) -> None:
        self.card, self.kind = card, state
        self.w = {k: Room(card, np.ascontiguousarray(pack.half(f"layers.1.ple.{v}.weight"))) for k, v in NAMES.items()}
        self.mix = {f"mix_{k}": Room(card, v) for k, v in mixer(pack, "layers.1.attn_hyper_connection").items()}
        self.stride = FRONT + ROWS * HIDDEN + 64
        letters, past_buf = np.full((SLOTS, self.stride), 0x5A, np.uint8), np.full((SLOTS, PAST, WIDE), 9, HALF)
        for slot, first, many in CHATS:
            letters[slot, FRONT : FRONT + many * HIDDEN], past_buf[slot] = features[first : first + many].ravel(), past[slot]
        self.letters, self.past = Room(card, letters), Room(card, past_buf)
        self.keys = Room(card, np.zeros((MOST, STREAMS, HIDDEN), FLOAT))
        self.history = Room(card, np.zeros((SLOTS, ROWS, PAST, WIDE), HALF))
        self.mail = Room(card, np.zeros(1, MAIL1).view(np.uint8))
        self.post = Room(card, np.zeros(1, POST1).view(np.uint8))
        self.work = Room(card, np.zeros(WORK1.itemsize // 4, FLOAT))
        self.state = Room(card, np.zeros(256, np.uint8))
        self.wide0, self.gains0 = wide.copy(), gains.copy()
        self.wide = Room(card, wide.copy())
        self.gains = Room(card, gains.copy())
        self.hidden = Room(card, np.zeros((MOST, HIDDEN), HALF))

    def free(self) -> None:
        for r in (*self.w.values(), *self.mix.values(), self.letters, self.past, self.keys, self.history,
                  self.mail, self.post, self.work, self.state, self.wide, self.gains, self.hidden):
            r.free()

    def bring(self, rows: int) -> tuple[np.ndarray, np.ndarray]:
        self.mail.put(np.zeros(1, MAIL1).view(np.uint8))
        self.keys.put(np.zeros((MOST, STREAMS, HIDDEN), FLOAT))
        self.kind.door("qwen_features_one", **whose(rows), stride=self.stride, first=FRONT, scale=SCALE,
                       letters=self.letters, key=self.w["key"], value=self.w["value"], keys=self.keys, mail=self.mail)()
        self.card.wait()
        mail = self.mail.get().view(MAIL1)[0]
        got = np.moveaxis(mail["values"][0], 1, 0)[:rows].reshape(rows, HIDDEN).copy()
        np.moveaxis(mail["values"][0], 1, 0)[:rows] = 0
        assert not left(mail), "unexpected words in mail after features"
        keys = self.keys.get()
        assert not keys[rows:].any(), "keys written past rows"
        return keys[:rows], got

    def run(self, rows: int, page: int, sums: np.ndarray, values: np.ndarray, keys: np.ndarray) -> dict[str, np.ndarray]:
        post = np.zeros(1, POST1)
        post["page"] = page
        post["pages"]["sums"][0, page, 0, :, :rows] = np.moveaxis(shown(sums[:rows]).reshape(rows, PARTS, HIDDEN // PARTS), 0, 1)
        self.post.put(post.view(np.uint8))
        self.work.put(np.zeros(WORK1.itemsize // 4, FLOAT))
        mail = np.zeros(1, MAIL1)
        mail["values"][0, 0, :, :rows] = shown(values[:rows]).reshape(rows, HIDDEN // 8, 8).transpose(1, 0, 2)
        self.mail.put(mail.view(np.uint8))
        self.keys.put(np.concatenate([keys[:rows], np.full((MOST - rows, STREAMS, HIDDEN), 3, FLOAT)]))
        self.wide.put(self.wide0)
        self.gains.put(self.gains0)
        self.hidden.put(np.zeros((MOST, HIDDEN), HALF))
        self.history.put(np.zeros((SLOTS, ROWS, PAST, WIDE), HALF))
        self.kind.door("qwen_lexed_one", **whose(rows), state=self.state, post=self.post, mail=self.mail,
                       hidden=self.hidden, keys=self.keys, **{k: self.w[k] for k in ("nk", "nq", "nc", "conv")},
                       past=self.past, history=self.history, wide=self.wide, gains=self.gains, mix_work=self.work, **self.mix)()
        self.card.wait()
        assert not self.state.get().any(), f"fault {self.state.get().view(np.uint32)[0]}"
        assert not left(self.mail.get().view(MAIL1)[0]), "mail left non-zero"
        got_post = self.post.get().view(POST1)[0]
        assert int(got_post["page"]) == (page + 1) % 3, "page not turned"
        history, parts = self.history.get(), []
        for slot, _, many in cut(rows):
            parts.append(history[slot, :many].copy())
            history[slot, :many] = 0
        assert not history.any(), "untouched chat slot modified"
        return {
            "hidden": self.hidden.get()[:rows],
            "wide": self.wide.get()[:rows],
            "gains": self.gains.get()[:rows],
            "history": np.concatenate(parts),
        }


def check_all(libs: Path, data: Path) -> None:
    card = Card(0)
    print(card.name, flush=True)
    state, pack = Kind(card, libs, "state"), Pack(data / "tp1/rank0.hpk")
    capture = data / "capture-129"
    features = np.fromfile(capture / "state_lexical.features.in", np.uint8).reshape(-1, HIDDEN)
    whole = np.fromfile(capture / "state_lexical.wide.in", FLOAT).reshape(-1, STREAMS, HIDDEN)
    where = np.concatenate([np.arange(first, first + many) for _, first, many in CHATS])
    dice = np.random.default_rng(3)
    sums = dice.normal(0, 0.06, (MOST, HIDDEN)).astype(HALF)
    gains = dice.uniform(0.5, 1.5, (MOST, STREAMS)).astype(FLOAT)
    more = gains.astype(np.float64)[..., None] * sums.astype(np.float64)[:, None]
    wide = (whole[where] - more).astype(FLOAT)
    full = whole.astype(np.float64)
    full[where] = wide + more
    w = {k: np.ascontiguousarray(pack.half(f"layers.1.ple.{v}.weight")) for k, v in NAMES.items()}
    exact = Update(w, features, full)
    past = {slot: exact.fresh[first - PAST : first].astype(HALF) for slot, first, _ in CHATS}
    streams = np.concatenate([exact.streams(full[first : first + many], past[slot], first, many) for slot, first, many in CHATS])
    lines = {slot: np.concatenate([past[slot].astype(np.float64), exact.fresh[first : first + many]]) for slot, first, many in CHATS}
    history = np.concatenate([[lines[slot][i + 1 : i + 1 + PAST] for i in range(many)] for slot, _, many in CHATS])
    want = mixed(streams, np.zeros((MOST, STREAMS)), np.zeros((MOST, HIDDEN)), mixer(pack, "layers.1.attn_hyper_connection"))

    one = LexedOne(card, state, pack, features, past, wide, gains)
    keys, values = one.bring(MOST)
    for rows in range(1, MOST):
        fk, fv = one.bring(rows)
        assert same(fk, keys[:rows]) and same(fv, values[:rows]), f"features {rows}r != {MOST}r"
    ek, ev = errors(keys, exact.keys[where]), errors(values, exact.values[where])
    print(f"features 1..{MOST}r exact: keys err={ek[0]:.3e}, values err={ev[0]:.3e}", flush=True)
    assert max(ek[0], ev[0]) < 1e-6

    ref_out = one.run(MOST, 0, sums, values, keys)
    for rows in (1, 2, 7, 8, 9, 13, 15, 16):
        got = one.run(rows, rows % 3, sums, values, keys)
        for k, v in got.items():
            assert same(v, ref_out[k][:rows]), f"{rows}r {k} mismatch vs {MOST}r"
    print(f"lexed 1..{MOST}r bitwise invariant across all 3 pages", flush=True)

    old = [before(card, state, one.w, features[first : first + many], past[slot], full[first : first + many].astype(FLOAT)) for slot, first, many in CHATS]
    theirs = (np.concatenate([o[0] for o in old]), np.concatenate([o[1] for o in old]))
    for name, a, b, right, most in (("streams", ref_out["wide"], theirs[0], streams, None), ("history", ref_out["history"], theirs[1], history, rounded(history))):
        x, y = errors(a, right), errors(b, right)
        print(f"{name}: new={x[0]:.3e} (max {x[1]:.3e}), old={y[0]:.3e} (max {y[1]:.3e})", flush=True)
        assert x[0] <= max(y[0] * 1.02, most or 0)
    eh, eg = errors(ref_out["hidden"], want["hidden"]), errors(ref_out["gains"], 2 * sigmoid(0.25 * want["gain"]))
    print(f"mixer: hidden={eh[0]:.3e}, gains={eg[0]:.3e}", flush=True)
    assert eh[0] <= rounded(want["hidden"]) and eg[0] < 2.0**-12
    one.free()
    print("PASS")


def bench(libs: Path, data: Path) -> None:
    card = Card(0)
    print(card.name, flush=True)
    state, pack = Kind(card, libs, "state"), Pack(data / "tp1/rank0.hpk")
    capture = data / "capture-129"
    features = np.fromfile(capture / "state_lexical.features.in", np.uint8).reshape(-1, HIDDEN)
    whole = np.fromfile(capture / "state_lexical.wide.in", FLOAT).reshape(-1, STREAMS, HIDDEN)
    w = {k: np.ascontiguousarray(pack.half(f"layers.1.ple.{v}.weight")) for k, v in NAMES.items()}
    exact = Update(w, features, whole)
    past = {slot: exact.fresh[first - PAST : first].astype(HALF) for slot, first, _ in CHATS}
    wide = whole[:MOST].copy()
    gains = np.ones((MOST, STREAMS), FLOAT)
    one = LexedOne(card, state, pack, features, past, wide, gains)
    mix_w = {k: Room(card, v) for k, v in mixer(pack, "layers.1.attn_hyper_connection").items()}
    r_res = Room(card, np.zeros((MOST, HIDDEN), HALF))
    r_scr = Room(card, np.zeros((MOST, 8192 * 3 + 2048), FLOAT))
    r_feat = Room(card, features[:MOST].copy())
    for rows in (1, 4, 8, 16):
        post_seed = np.zeros(1, POST1)
        for p in range(3):
            post_seed["pages"]["sums"][0, p, 0, :, :rows] = np.float16(0.01)
        new_g = record(card, [
            state.door("qwen_features_one", **whose(rows), stride=one.stride, first=FRONT, scale=SCALE,
                       letters=one.letters, key=one.w["key"], value=one.w["value"], keys=one.keys, mail=one.mail),
            state.door("qwen_lexed_one", **whose(rows), state=one.state, post=one.post, mail=one.mail,
                       hidden=one.hidden, keys=one.keys, **{k: one.w[k] for k in ("nk", "nq", "nc", "conv")},
                       past=one.past, history=one.history, wide=one.wide, gains=one.gains, mix_work=one.work, **one.mix),
        ])
        # Old: inject + lexical (per chat) + mix
        old_calls = [state.door("inject", rows=rows, gains=one.gains, result=r_res, wide=one.wide)]
        at = 0
        for slot, _, many in cut(rows):
            old_calls.append(state.door("lexical", rows=many, keep=many, scale=SCALE,
                                        features=r_feat.at + at * HIDDEN, past=one.past.at + slot * PAST * WIDE * 2,
                                        history=one.history.at + slot * ROWS * PAST * WIDE * 2,
                                        wide=one.wide.at + at * WIDE * 4, scratch=r_scr, **one.w))
            at += many
        old_calls.append(state.door("mix", rows=rows, wide=one.wide, hidden=one.hidden, gains=one.gains, scratch=r_scr, **mix_w))
        old_g = record(card, old_calls)
        laps = []
        for lap in range(17):
            row = [0.0, 0.0]
            for i in ((0, 1) if lap % 2 == 0 else (1, 0)):
                if i == 1:
                    one.post.put(post_seed.view(np.uint8))
                card.wait()
                time.sleep(0.008)
                row[i] = card.microseconds((old_g, new_g)[i], 1)
            laps.append(row)
        laps = np.array(laps[1:])
        print(f"{rows:2d}r: old={np.median(laps[:,0]):6.1f} us  new={np.median(laps[:,1]):6.1f} us", flush=True)
    one.free()


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--times"]
    do_times = "--times" in sys.argv[1:]
    libs, data = Path(args[0]), Path(args[1])
    if do_times:
        bench(libs, data)
    else:
        check_all(libs, data)
