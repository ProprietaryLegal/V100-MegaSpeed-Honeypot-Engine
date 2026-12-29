# SPDX-License-Identifier: Apache-2.0
"""The corners of the four-card Delta block step against the plain recurrence in double numbers.

qwen_block_corners.py FILE LIB [CASE ...]

FILE is what qwen_block_check.py recorded. Every case takes the rows of a card from it, goes on from the state that these
rows leave behind, and bends one thing. The recurrence is written from Transformers' gated DeltaNet and not from the
kernel's algebra. Guards stand around every piece of memory, and what the door only reads must come back bit by bit.

Some corners make small outputs out of large numbers. There even the projection's own halves say little: the recurrence is
run again with every one of them moved by up to half a unit. A result may be off by the bar of qwen_block_check.py or by
five times what that does, whichever is more. The rows that leave are held against the norm of the door's own numbers
before it: every one of them must be that, rounded once. And in the plain rows the errors may not lean to one side, as they
do when a number is cut to a half and not rounded.
"""
from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "links"))
from qwen_block_check import Bar
from qwen_check import columns
from doors import Card, Kind, Room

Q, K, V, Z, B, A = (slice(*x) for x in ((0, 512), (512, 1024), (1024, 2048), (2048, 3072), (3072, 3080), (3080, 3088)))
Given = dict[str, np.ndarray]


def recurrence(p: Given, rank: int) -> Given:
    """S <- g S, S <- S + k (b (v - S'k))', y = S'q / sqrt(128), row by row."""
    n, x = len(p["projected"]), p["projected"].astype(np.float64)
    taps = p["conv"].reshape(8192, 4)[columns(False, rank, 4)[:2048]].astype(np.float64)
    rows = np.concatenate((p["past"].astype(np.float64), x[:, :2048]))
    u = sum(rows[j:j + n] * taps[:, j] for j in range(4))
    u = u / (1 + np.exp(-u))
    unit = lambda y: np.repeat(y / np.sqrt((y * y).sum(-1, keepdims=True) + 1e-6), 2, axis=1)
    q, k = (unit(u[:, part].reshape(n, 4, 128)) for part in (Q, K))
    v = u[:, V].reshape(n, 8, 128)
    gate = 1 / (1 + np.exp(-x[:, B]))
    stays = np.exp(-np.exp(p["decay"].astype(np.float64)) * np.logaddexp(0, x[:, A] + p["bias"].astype(np.float64)))
    s, y = p["before"].astype(np.float64).copy(), np.empty((n, 8, 128))
    for t in range(n):
        s *= stays[t, :, None, None]
        found = (k[t][:, None] @ s)[:, 0]
        s += k[t][:, :, None] * (gate[t, :, None] * (v[t] - found))[:, None]
        y[t] = (q[t][:, None] @ s)[:, 0] / np.sqrt(128)
    return dict(raw=y, matrices=s)


def normed(p: Given, y: np.ndarray) -> np.ndarray:
    """What becomes of the outputs y: a head's root of the mean square is one, then the weights and the gate."""
    z = p["projected"][:, Z].astype(np.float64).reshape(y.shape)
    return y / np.sqrt((y * y).mean(-1, keepdims=True) + 1e-6) * p["norm"].astype(np.float64) / (1 + np.exp(-z))


def cut(data: Given, rank: int, rows: int) -> Given:
    """A card's part of the first rows, behind the state and the three rows that the whole text left."""
    ix, x = columns(False, rank, 4), data["projected"]
    return dict(projected=x[:rows][:, ix].copy(), past=x[-3:][:, ix[:2048]].copy(), conv=data["conv"].copy(), norm=data["norm"].copy(),
                before=data["matrices"].reshape(4, 8, 128, 128)[rank].astype(np.float32),
                **{k: data[k].reshape(4, 8)[rank].copy() for k in ("bias", "decay")})


def run(card: Card, api: Kind, p: Given, rank: int, same: bool = False) -> Given:
    n, blocks = len(p["projected"]), -(-len(p["projected"]) // 32)
    made = dict(history=np.full((3, 2048), np.nan, np.float16), matrices=np.full((8, 128, 128), np.nan, np.float32),
                output=np.full((n, 1024), np.nan, np.float16), scratch=np.full((n, 2048), np.nan, np.float32))
    rooms = {k: Room(card, x) for k, x in (p | made).items()}
    places = rooms | (dict(matrices=rooms["before"]) if same else {})
    api.door("qwen_block_delta", rows=n, keep=1, cards=4, rank=rank, **places)()
    card.wait()
    got = {k: room.get() for k, room in rooms.items()}
    for room in rooms.values():
        room.free()
    for k, x in p.items():
        if not (same and k == "before"):
            np.testing.assert_array_equal(got[k].view(np.uint8), x.view(np.uint8), err_msg=f"wrote into {k}")
    wanted = np.concatenate((p["past"], p["projected"][:, :2048]))[-3:]
    np.testing.assert_array_equal(got["history"].view(np.uint16), wanted.view(np.uint16), err_msg="history")
    # [head][32 rows][16 values each][row][value], behind keys, queries, T and M in halves.
    raw = got["scratch"].ravel()[blocks * (4 * 64 * 128 + 8 * 64 * 32) // 2:][:blocks * 8 * 32 * 128].reshape(8, blocks, 8, 32, 16)
    return dict(raw=raw.transpose(1, 3, 0, 2, 4).reshape(-1, 8, 128)[:n], matrices=got["before" if same else "matrices"], output=got["output"].reshape(n, 8, 128))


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
                x[:, where] = (x[:, where].astype(np.float64) * (size / np.abs(p["projected"][:, where].astype(np.float64)).max())).astype(np.float16)
    return bend


def both(*bends: Bend) -> Bend:
    def bend(p: Given) -> None:
        for each in bends:
            each(p)
    return bend


def longest(p: Given) -> None:
    """All of a key alike and all of the state alike, and no values: S'k is as long as it can be, and all of it goes into the steps."""
    p["conv"][:] = np.tile(np.float16([0, 0, 0, 1]), 8192)
    p["before"][:] = 1
    p["projected"][:, K] = 2
    p["projected"][:, V] = 0
    p["projected"][:, B] = -6
    p["projected"][:, A] = -1e3


All = np.s_[:]
Cases: dict[str, tuple[int, Bend]] = {f"{n} rows": (n, both()) for n in (256, 257, 287, 288, 1023, 4095, 4096)} | {
    "no state": (300, put("before", All, 0)),
    "one long column": (300, both(times("before", All, 1e-3), times("before", np.s_[:, :, 37], 1e6))),
    "one very long column": (300, both(times("before", All, 1e-5), times("before", np.s_[:, :, 37], 1e10))),
    "no keys": (300, both(put("projected", np.s_[:, K], 0), put("past", np.s_[:, K], 0))),
    "no keys in every other row": (300, put("projected", np.s_[40:200, K], 0)),
    "no queries": (300, both(put("projected", np.s_[:, Q], 0), put("past", np.s_[:, Q], 0))),
    "gates 0": (300, put("projected", np.s_[:, B], -1e3)),
    "gates 1": (300, put("projected", np.s_[:, B], 1e3)),
    "gates 0 and 1": (300, both(put("projected", np.s_[::2, B], -1e3), put("projected", np.s_[1::2, B], 1e3))),
    "nothing stays": (300, put("projected", np.s_[:, A], 1e3)),
    "all stays": (4096, put("projected", np.s_[:, A], -1e3)),
    "all stays, gates 1": (4096, both(put("projected", np.s_[:, A], -1e3), put("projected", np.s_[:, B], 1e3))),
    "every fifth row clears": (300, put("projected", np.s_[::5, A], 1e3)),
    "a row clears, the rest stays": (300, both(put("projected", np.s_[:, A], -9), put("projected", np.s_[::32, A], 1e3))),
    "values of 1e-3": (300, largest(V, 1e-3)),
    "values of 1e3": (300, largest(V, 1e3)),
    "all of 1e-3": (300, largest(slice(0, 2048), 1e-3)),
    "all of 1e3": (300, largest(slice(0, 2048), 1e3)),
    "state of 1e-3": (300, times("before", All, 1e-3)),
    "state of 1e3": (300, times("before", All, 1e3)),
    "keys along the state": (300, longest),
}


def off(got: np.ndarray, want: np.ndarray) -> float:
    return float(np.sqrt(((got.astype(np.float64) - want) ** 2).sum() / max((want ** 2).sum(), 1e-60)))


def leaning(got: np.ndarray, want: np.ndarray) -> float:
    """How much shorter or longer the whole became: next to nothing if the roundings know nothing of each other."""
    return float(abs(((got.astype(np.float64) - want) * want).sum() / (want ** 2).sum()))


def rounded(p: Given, got: Given) -> bool:
    """Whether every number that leaves is a half next to what the norm makes of the numbers before it."""
    want, here = normed(p, got["raw"].astype(np.float64)), got["output"].astype(np.float64)
    return bool((np.isnan(want) & np.isnan(here) | (here == want) | (np.abs(here - want) <= 1.01 * (2**-11 * np.abs(want) + 2**-25))).all())


def corners(card: Card, api: Kind, data: Given, names: list[str]) -> int:
    bad, dice = 0, np.random.default_rng(1)
    for i, (name, (rows, bend)) in enumerate(Cases.items()):
        if names and name not in names:
            continue
        rank = i % 4
        p = cut(data, rank, rows)
        bend(p)
        moved = p | {k: p[k] + (dice.random(p[k].shape) - .5) * np.spacing(np.abs(p[k])).astype(np.float64) * (p[k] != 0) for k in ("projected", "past")}
        want, near = recurrence(p, rank), recurrence(moved, rank)
        got, again = run(card, api, p, rank), run(card, api, p, rank, same=True)
        for key, x in got.items():
            np.testing.assert_array_equal(again[key], x, err_msg=f"{name}: {key} differs when the state is changed in its place")
        said, good = [], rounded(p, got)
        for key, y in want.items():
            assert np.isfinite(y).all(), (name, key)
            error, noise = off(got[key], y), off(near[key], y)
            good &= bool(np.isfinite(got[key]).all()) and error <= max(Bar, 5 * noise)
            said.append(f"{key} off by {error:.2e}, half a unit of the projection does {noise:.2e}")
        if name.endswith(" rows"):
            lean = leaning(got["raw"], want["raw"])
            good &= lean <= Bar / 10
            said.append(f"raw leans by {lean:.1e}")
        bad += not good
        print(f"{'ok   ' if good else 'FAIL '} {name}, card {rank}: {'; '.join(said)}{'' if rounded(p, got) else '; the output is not the norm of these'}", flush=True)
    return bad


# One number that is none, or has no end, in a row or in a weight. (key, place), as card 2 sees it.
Spots = {
    "a query": ("projected", (70, 130)), "a key": ("projected", (70, 512 + 130)), "a value": ("projected", (70, 1024 + 300)),
    "a value of the last row": ("projected", (299, 1024 + 300)), "the output's gate": ("projected", (70, 2048 + 300)),
    "a gate": ("projected", (70, 3072 + 3)), "a decay": ("projected", (70, 3080 + 3)), "the state": ("before", (3, 17, 90)),
    "the rows before": ("past", (2, 1024 + 300)), "a tap": ("conv", (4 * (4096 + 2 * 1024 + 300) + 1,)), "a head's decay": ("decay", (3,)),
    "a head's bias": ("bias", (3,)), "the norm": ("norm", (5,)),
}


def lost(card: Card, api: Kind, data: Given) -> int:
    """Whatever the recurrence loses to such a number must be lost here too, and what no such number touches must be right."""
    bad, rank = 0, 2
    for value in (np.nan, np.inf):
        for name, (key, where) in Spots.items():
            p = cut(data, rank, 300)
            p[key][where] = value
            want, got = recurrence(p, rank), run(card, api, p, rank)
            said, good = [], rounded(p, got)
            for k, y in want.items():
                gone, there = ~np.isfinite(y), np.isfinite(got[k])
                hidden, error = int((gone & there).sum()), off(got[k][~gone & there], y[~gone & there])
                good &= not hidden and error <= Bar
                said.append(f"{k} lost {int(gone.sum())}, hidden {hidden}, lost only here {int((~gone & ~there).sum())}, the rest off by {error:.2e}")
            bad += not good
            print(f"{'ok   ' if good else 'FAIL '} {value} in {name}: {'; '.join(said)}", flush=True)
    return bad


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("file", type=Path)
    parser.add_argument("lib", type=Path)
    parser.add_argument("cases", nargs="*")
    said = parser.parse_args()
    np.seterr(over="ignore", invalid="ignore", divide="ignore")
    with np.load(said.file) as archive:
        data = dict(archive)
    card = Card(0)
    api = Kind(card, said.lib, "state")
    bad = corners(card, api, data, said.cases)
    if not said.cases:
        bad += lost(card, api, data)
    print("corners:", f"{bad} FAILED" if bad else "all good")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
