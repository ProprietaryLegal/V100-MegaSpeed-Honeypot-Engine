# SPDX-License-Identifier: Apache-2.0
"""qwen_lexed_test.py LIBS CAPTURE PACKS: the n-gram update of a written round of Qwen4 over four cards, and the mixer behind it, on real weights, words and streams.

LIBS holds libhoneypot_state.so, CAPTURE the Transformers states of a prompt of 129 words (crates/qwen4/tests/capture.py), PACKS the four cards' packs.
One card plays the four ranks one after the other (links/tests/qwen_letters.py): what the others tell is there before a launch starts, first as FP64 has it and in the last lap
as they really said it. The sixteen rows are those of three chats at different places of the prompt, each with the nine rows before it. All is held against FP64, and the update may
not be further off than the program before it, which one card runs alone and which has the sums as FP32. A row has the same bits with one row and with sixteen; the four cards have the same."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

KERNELS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(KERNELS / p) for p in ("test", "links/tests", "experts/test")]
from card import Card, Kind, Room  # noqa: E402
from qwen_letters import CARDS, FLOAT, HALF, HIDDEN, MOST, ROWS, STREAMS, Rank, Said, alike, errors, mixed, rounded, same, shown, sigmoid, told  # noqa: E402
from qwen_moe import Pack, mixer  # noqa: E402

PAST, SLOTS, SCALE, WIDE, FRONT = 9, 5, 0.005126953125, STREAMS * HIDDEN, 48  # FRONT: bytes of a slot's letters before its features
CHATS = ((3, 20, 8), (0, 60, 5), (4, 100, 3))  # each one's slot, its first row in the prompt, how many
MAIL = np.dtype([("values", FLOAT, (CARDS, HIDDEN // CARDS // 8, MOST, 8)), ("gains", FLOAT, (CARDS, MOST))])
assert MAIL.itemsize == 131328
NAMES = {"key": "key_proj", "value": "value_proj", "nk": "norm_key", "nq": "norm_query", "nc": "norm_conv", "conv": "conv1d"}


def left(mail: np.void) -> bool:
    """Whether a word of it is not 0."""
    return any(mail[k].view(np.uint32).any() for k in MAIL.names)


def number(byte: np.ndarray) -> np.ndarray:
    """E4M3 in FP64."""
    b = byte.astype(np.int64)
    exponent, rest = b >> 3 & 15, b & 7
    return np.where(b & 128, -1, 1) * np.where(exponent > 0, (8 + rest) * 2.0 ** (exponent - 10), rest * 2.0**-9)


class Update:
    """The update in FP64, for all rows of a prompt."""

    def __init__(self, w: dict[str, np.ndarray], features: np.ndarray, wide: np.ndarray) -> None:
        f = {k: v.astype(np.float64) for k, v in w.items()}
        rms = lambda a: a / np.sqrt((a**2).mean(-1, keepdims=True) + 1e-6)  # noqa: E731
        x = number(features) * SCALE
        self.keys, self.values, self.conv = (x @ f["key"].T).reshape(-1, STREAMS, HIDDEN), x @ f["value"].T, f["conv"].reshape(WIDE, 4)
        by = {k: 1 + f[k].reshape(STREAMS, HIDDEN) for k in ("nk", "nq", "nc")}
        d = (rms(self.keys) * by["nk"] * (rms(wide.astype(np.float64)) * by["nq"])).sum(-1) / np.sqrt(HIDDEN)
        self.gain = sigmoid(np.where(d == 0, 0, np.sign(d) * np.sqrt(np.maximum(np.abs(d), 1e-6))))
        self.grown = self.gain[..., None] * self.values[:, None]
        self.fresh = (rms(self.grown) * by["nc"]).reshape(-1, WIDE)

    def streams(self, wide: np.ndarray, before: np.ndarray, first: int, rows: int) -> np.ndarray:
        """Those of a chat's rows from `first` on, behind the nine rows `before`."""
        line = np.concatenate([before.astype(np.float64), self.fresh[first : first + rows]])
        c = sum(line[PAST - reach : PAST - reach + rows] * self.conv[:, k] for k, reach in enumerate((9, 6, 3, 0)))
        return wide.astype(np.float64) + self.grown[first : first + rows] + (c * sigmoid(c)).reshape(rows, STREAMS, HIDDEN)


def cut(rows: int) -> list[tuple[int, int, int]]:
    """The chats of a round that has only the first `rows` rows."""
    left, some = rows, []
    for slot, first, many in CHATS:
        if left:
            some.append((slot, first, min(many, left)))
            left -= some[-1][2]
    return some


def whose(rows: int) -> dict[str, object]:
    chats = cut(rows)
    full = lambda a: tuple(a) + (0,) * (8 - len(a))  # noqa: E731
    return {"rows": rows, "slots": SLOTS, "which": full([c[0] for c in chats]), "counts": full([c[2] for c in chats])}


class Lexed(Rank):
    def __init__(self, card: Card, state: Kind, pack: Pack, features: np.ndarray, past: dict[int, np.ndarray], wide: np.ndarray, gains: np.ndarray) -> None:
        super().__init__(card, pack.rank, wide, gains)
        self.kind, self.w = state, {k: Room(card, np.ascontiguousarray(pack.half(f"layers.1.ple.{v}.weight"))) for k, v in NAMES.items()}
        self.mix = {f"mix_{k}": Room(card, v) for k, v in mixer(pack, "layers.1.attn_hyper_connection").items()}
        self.stride = FRONT + ROWS * HIDDEN + 64
        letters, before = np.full((SLOTS, self.stride), 0x5A, np.uint8), np.full((SLOTS, PAST, WIDE), 9, HALF)
        for slot, first, many in CHATS:
            letters[slot, FRONT : FRONT + many * HIDDEN], before[slot] = features[first : first + many].ravel(), past[slot]
        self.letters, self.past = Room(card, letters), Room(card, before)
        self.keys, self.history = Room(card, np.zeros((MOST, HIDDEN), FLOAT)), Room(card, np.zeros((SLOTS, ROWS, PAST, WIDE), HALF))
        self.mails = [Room(card, np.zeros(1, MAIL).view(np.uint8)) for _ in range(CARDS)]

    def bring(self, rows: int) -> tuple[np.ndarray, np.ndarray]:
        """Its stream's keys, and what it tells of the values."""
        for room in (*self.mails, self.keys):
            room.put(np.zeros_like(room.get()))
        self.kind.door("qwen_features", rank=self.rank, **whose(rows), stride=self.stride, first=FRONT, scale=SCALE, letters=self.letters, key=self.w["key"], value=self.w["value"], keys=self.keys,
                       **{f"mail{k}": m for k, m in enumerate(self.mails)})()
        self.card.wait()
        said = [m.get().view(MAIL)[0] for m in self.mails]
        got = np.moveaxis(said[0]["values"][self.rank], 1, 0)[:rows].reshape(rows, -1).copy()
        for one in said:
            assert same(np.moveaxis(one["values"][self.rank], 1, 0)[:rows].reshape(rows, -1), got), "the four mails do not have the same"
            np.moveaxis(one["values"][self.rank], 1, 0)[:rows] = 0
            assert not left(one), "a word where none belongs"
        keys = self.keys.get()
        assert not keys[rows:].any(), "keys of rows that are not there"
        return keys[:rows], got

    def run(self, rows: int, page: int, others: Said, values: np.ndarray, gains: np.ndarray, keys: np.ndarray) -> Said:
        """`values` of all cards, `gains` a stream each."""
        mail = np.zeros(1, MAIL)
        np.moveaxis(mail["values"][0], 2, 1)[:, :rows] = shown(values[:, :rows]).reshape(CARDS, rows, -1, 8)
        mail["gains"][0, :, :rows] = np.where(np.arange(CARDS)[:, None] == self.rank, 0, gains[:, :rows])
        for k, room in enumerate(self.mails):
            room.put((mail if k == self.rank else np.zeros(1, MAIL)).view(np.uint8))
        self.keys.put(np.concatenate([keys[:rows], np.full((MOST - rows, HIDDEN), 3, FLOAT)]))
        self.history.put(np.zeros(self.history.shape, HALF))
        door = self.kind.door("qwen_lexed", rank=self.rank, **whose(rows), state=self.state, **self.names(), **{f"mail{k}": m for k, m in enumerate(self.mails)}, keys=self.keys,
                              **{k: self.w[k] for k in ("nk", "nq", "nc", "conv")}, past=self.past, history=self.history, mix_work=self.work, **self.has, **self.mix)
        said = self.go(door, rows, page, others)
        mails = [m.get().view(MAIL)[0] for m in self.mails]
        assert not left(mails[self.rank]), "words of its own mail were left behind"
        mine = mails[(self.rank + 1) % CARDS]["gains"][self.rank, :rows].copy()
        for k, one in enumerate(mails):
            if k != self.rank:
                assert same(one["gains"][self.rank, :rows], mine), "the four mails do not have the same gains"
                one["gains"][self.rank, :rows] = 0
                assert not left(one), "a word where none belongs"
        history, parts = self.history.get(), []
        for slot, _, many in cut(rows):
            parts.append(history[slot, :many].copy())
            history[slot, :many] = 0
        assert not history.any(), "a chat that has no rows here got some"
        return {**said, "mine": mine, "history": np.concatenate(parts)}


def before(card: Card, state: Kind, w: dict[str, Room], features: np.ndarray, past: np.ndarray, wide: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The program for one card that reads all of both matrices."""
    rooms = {"features": Room(card, features), "past": Room(card, past), "history": Room(card, np.zeros((len(wide), PAST, WIDE), HALF)), "wide": Room(card, wide),
             "scratch": Room(card, np.zeros((len(wide), 8192 * 3 + 2048), FLOAT))}
    state.door("lexical", rows=len(wide), keep=len(wide), scale=SCALE, **rooms, **w)()
    card.wait()
    got = rooms["wide"].get(), rooms["history"].get()
    for room in rooms.values():
        room.free()
    return got


def main(libs: Path, capture: Path, folder: Path) -> None:
    card = Card(0)
    print(card.name, flush=True)
    state, packs = Kind(card, libs, "state"), [Pack(folder / f"rank{r}.hpk") for r in range(CARDS)]
    features = np.fromfile(capture / "state_lexical.features.in", np.uint8).reshape(-1, HIDDEN)
    whole = np.fromfile(capture / "state_lexical.wide.in", FLOAT).reshape(-1, STREAMS, HIDDEN)
    where = np.concatenate([np.arange(first, first + many) for _, first, many in CHATS])
    # The first layer's experts' part of these streams is made up; with it they are what they were.
    dice = np.random.default_rng(3)
    parts, gains = dice.normal(0, .03, (CARDS, MOST, HIDDEN)).astype(HALF), dice.uniform(.5, 1.5, (MOST, STREAMS)).astype(FLOAT)
    more = gains.astype(np.float64)[..., None] * parts.astype(np.float64).sum(0)[:, None]
    wide = (whole[where] - more).astype(FLOAT)
    full = whole.astype(np.float64)
    full[where] = wide + more
    w = {k: np.ascontiguousarray(packs[0].half(f"layers.1.ple.{v}.weight")) for k, v in NAMES.items()}
    exact = Update(w, features, full)
    past = {slot: exact.fresh[first - PAST : first].astype(HALF) for slot, first, _ in CHATS}
    streams = np.concatenate([exact.streams(full[first : first + many], past[slot], first, many) for slot, first, many in CHATS])
    lines = {slot: np.concatenate([past[slot].astype(np.float64), exact.fresh[first : first + many]]) for slot, first, many in CHATS}
    history = np.concatenate([[lines[slot][i + 1 : i + 1 + PAST] for i in range(many)] for slot, _, many in CHATS])
    want = mixed(streams, np.zeros((MOST, STREAMS)), np.zeros((MOST, HIDDEN)), mixer(packs[0], "layers.1.attn_hyper_connection"))
    ranks = [Lexed(card, state, pack, features, past, wide, gains) for pack in packs]

    keys, values = (list(x) for x in zip(*(r.bring(MOST) for r in ranks)))
    for r in ranks:
        for rows in range(1, MOST):
            few = r.bring(rows)
            assert same(few[0], keys[r.rank][:rows]) and same(few[1], values[r.rank][:rows]), f"features of rank {r.rank}: with {rows} rows other bits than with {MOST}"
        off = errors(keys[r.rank], exact.keys[where, r.rank]), errors(values[r.rank], np.split(exact.values[where], CARDS, 1)[r.rank])
        print(f"rank {r.rank}: features of 1 to {MOST} rows with the same bits; error of the keys {off[0][0]:.3e}, of the values {off[1][0]:.3e} of the whole", flush=True)
        assert max(off[0][0], off[1][0]) < 1e-6, "keys and values"
    values = np.stack(values)

    others: Said = {**told(want), "sums": parts}
    known = exact.gain[where].T.astype(FLOAT)
    for lap in range(5):  # the gains are known behind the first lap, the narrow side behind the second, the rows behind the third
        said = [r.run(MOST, lap % 3, others, values, known, keys[r.rank]) for r in ranks]
        others = {k: np.stack([s[k] for s in said]) if k in said[0] else v for k, v in others.items()}
        known = np.stack([s["mine"] for s in said])
    alike(said)
    assert all(same(s["history"], said[0]["history"]) for s in said), "the four cards do not have the same history"
    for r in ranks:
        for rows in (8, 7, 1, 13, 15, 9, 2, 16):
            few = r.run(rows, rows % 3, others, values, known, keys[r.rank])
            for k, v in few.items():
                assert same(v, said[r.rank][k][:rows]), f"rank {r.rank}, {rows} rows: other bits in {k} than with {MOST}"
    print(f"four ranks alike, rounds of 1 to {MOST} rows of up to three chats with the same bits, all pages", flush=True)

    old = [before(card, state, ranks[0].w, features[first : first + many], past[slot], full[first : first + many].astype(FLOAT)) for slot, first, many in CHATS]
    ours, theirs = (said[0]["wide"], said[0]["history"]), (np.concatenate([o[0] for o in old]), np.concatenate([o[1] for o in old]))
    for name, a, b, right, most in (("streams", ours[0], theirs[0], streams, None), ("history", ours[1], theirs[1], history, rounded(history))):
        x, y = errors(a, right), errors(b, right)
        print(f"{name}: error {x[0]:.3e} of the whole, largest {x[1]:.3e}; the program before {y[0]:.3e}, {y[1]:.3e}", flush=True)
        # What the halves of the sums cost nobody can take back: they are part of what is right here.
        assert x[0] <= max(y[0] * 1.02, most or 0), f"{name}: an error of {x[0]:.3e}"
    off = errors(said[0]["all"], want["hidden"]), errors(said[0]["next"], 2 * sigmoid(.25 * want["gain"]))
    print(f"the mixer behind it: error of the rows {off[0][0]:.3e}, of the gains {off[1][0]:.3e}", flush=True)
    assert off[0][0] <= rounded(want["hidden"]) and off[1][0] < 2.0**-12, "the mixer"
    print("PASS")


if __name__ == "__main__":
    main(*(Path(a) for a in sys.argv[1:4]))
