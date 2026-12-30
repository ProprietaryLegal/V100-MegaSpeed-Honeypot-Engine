# SPDX-License-Identifier: Apache-2.0
"""Nano's long attention by rows on one card, against FP64 and against the picks of the short passes. Input: the recorded rows that go into layer 32 of a real prompt, and that layer's weights."""
from __future__ import annotations

import argparse
import sys
from contextlib import ExitStack
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "test"))
from card import Card, Kind, Room

HALF, WIDE = np.float16, np.float64
BEST = 2048


class Layer:
    """The weights of layer 32, whole, and the rows of two passes of 4,096 that go into it."""

    def __init__(self, root: Path) -> None:
        def weight(name: str, width: int = 3072) -> np.ndarray:
            return np.fromfile(root / "pattn" / name, dtype=HALF).reshape(-1, width)

        self.queries = np.vstack([weight(f"{card}.wq") for card in range(4)])
        self.keys = np.vstack([weight("0.wk"), weight("0.wv")])
        self.index = np.vstack([weight("0.indexer.wk"), weight("0.indexer.weights_proj")])
        self.kw, self.kb = weight("0.indexer.k_norm", 128)[0], weight("0.indexer.k_norm.bias", 128)[0]
        self.qw, self.qb = weight("0.indexer.q_input_norm")[0], weight("0.indexer.q_input_norm.bias")[0]
        self.wq_b = weight("0.indexer.wq_b")
        self.folded = (self.wq_b.astype(np.float32) * self.qw).astype(HALF).astype(WIDE)
        self.bias = self.wq_b.astype(WIDE) @ self.qb.astype(WIDE)
        self.x = np.vstack([np.fromfile(root / "recorded" / f"n4096-c{i}-r0/32-mix_in.bin", dtype=HALF).reshape(4096, 3072) for i in range(2)])

    @staticmethod
    def norm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
        y = x - x.mean(axis=1, keepdims=True)
        return y / np.sqrt((y * y).mean(axis=1, keepdims=True) + 1e-6) * weight.astype(WIDE) + bias.astype(WIDE)

    def entries(self, x: np.ndarray) -> np.ndarray:
        """K, V and the index key of each row, in FP64."""
        x = x.astype(WIDE)
        return np.hstack([x @ self.keys.T.astype(WIDE), self.norm(x @ self.index[:128].T.astype(WIDE), self.kw, self.kb)])


def ulps(got: np.ndarray, exact: np.ndarray) -> float:
    """The largest error in steps of a half, those of small numbers taken at a hundredth of the largest."""
    size = np.maximum(np.abs(exact), np.abs(exact).max() / 100).astype(HALF)
    return float((np.abs(got.astype(WIDE) - exact) / np.spacing(size).astype(WIDE)).max())


def within_twice(error: float, reference: float) -> bool:
    # The first word attends to exactly one value. Both errors can be zero.
    return error == 0 if reference == 0 else error < 2 * reference


def attended(q: np.ndarray, entries: np.ndarray) -> np.ndarray:
    entries = entries.astype(WIDE)
    score = q.astype(WIDE) @ entries[:, :256].T / 16
    weight = np.exp(score - score.max(axis=1, keepdims=True))
    return weight @ entries[:, 256:512] / weight.sum(axis=1, keepdims=True)


def folded(card: Card, lib: Kind, layer: Layer) -> tuple[np.ndarray, np.ndarray]:
    """The index's queries with the norm in front of them multiplied in, as the card makes it at the start."""
    asks, turns = (layer.wq_b.astype(WIDE) * layer.qw).astype(HALF), layer.wq_b.astype(WIDE) @ layer.qb.astype(WIDE)
    given = [Room(card, a) for a in (layer.wq_b, layer.qw, layer.qb, np.full_like(asks, np.nan), np.full((2, 512), np.nan, np.float32))]
    lib.door("nano_pass_asks", **dict(zip(("matrix", "weight", "bias", "asks", "turns"), given)))()
    card.wait()
    made = given[3].get(), given[4].get()
    for room in given:
        room.free()
    # Rounded once in FP32 and then to a half, a product can be a step off where it lies between two halves.
    assert ulps(made[0], layer.wq_b.astype(WIDE) * layer.qw) < 0.501 and (made[0] != asks).mean() < 1e-4
    np.testing.assert_allclose(made[1], [made[0].astype(WIDE).sum(axis=1), turns], rtol=1e-6)
    return made


def check(card: Card, lib: Kind, layer: Layer, fold: tuple[np.ndarray, np.ndarray], rows: int, history: int, rank: int, bench: bool) -> None:
    first, own = rank * (rows // 4) + min(rank, rows % 4), rows // 4 + (rank < rows % 4)
    rng = np.random.default_rng(history + rows + rank)
    past, now = (layer.x[:0], layer.x[:rows]) if history == 0 else (layer.x[:4096], layer.x[4096:4096 + rows])
    # The rows come before their norm, as large as they are in the streams, with their squares in 24 parts.
    size = rng.uniform(.004, .05, (rows, 1))
    raw, squares = (now * size).astype(HALF), np.full((rows, 32), np.nan, np.float32)
    squares[:, :24] = 3072 * (size ** 2 - 1e-5) / 24
    now = raw.astype(WIDE) / np.sqrt(squares[:, :24].astype(WIDE).sum(axis=1, keepdims=True) / 3072 + 1e-5)
    total, mine = history + rows, slice(history + first, history + first + own)
    before = np.zeros((total, 640), HALF)
    if history:
        real = layer.entries(past).astype(np.float32)
        for at in range(0, history, 4096):  # the same words again and again, but no two keys alike
            n = min(4096, history - at)
            before[at:at + n] = real[:n]
            if at + n < history:
                before[at:at + n, 512:] = real[:n, 512:] * (1 + 0.02 * rng.standard_normal((n, 128), np.float32))
    before[history:] = layer.entries(now)
    exact = before[mine].astype(WIDE), layer.entries(now[first:first + own])
    pages = (total + 15) // 16 + 3
    table = rng.permutation(pages).astype(np.int32)[None]
    slot = table[0, np.arange(total) // 16] * 16 + np.arange(total) % 16
    cache = np.full((pages * 16, 640), 7.0, HALF)
    cache[slot] = before
    cache[slot[mine]] = np.nan
    x = raw[first:first + own]
    with ExitStack() as stack:
        def store(a: np.ndarray) -> Room:
            room = Room(card, a)
            stack.callback(room.free)
            return room

        where = np.stack([np.zeros(rows, np.int32), history + np.arange(rows, dtype=np.int32)], axis=1)
        there = dict(where_at=store(where), table=store(table), cache=store(cache))
        work = dict(q=store(np.full((own, 4096), np.nan, HALF)), iq=store(np.full((own, 512), np.nan, HALF)), known=store(np.zeros((own, 8), np.float32)),
                    picked=store(np.full((own, BEST), -1, np.int32)), output=store(np.full((own, 4096), np.nan, HALF)))
        run = lib.door("nano_pass", rank=0, cards=1, stride=16, box0=None, box1=None, box2=None, box3=None, rows=rows, first=first, own=own, pages=pages, slots=len(cache), chats=1,
                       where_at=there["where_at"], places=store(slot[history:].astype(np.int32)), table=there["table"], input=store(x), sizes=store(squares[first:first + own].copy()), queries=store(layer.queries), keys=store(layer.keys),
                       index=store(layer.index), asks=store(fold[0]), turns=store(fold[1]), kw=store(layer.kw), kb=store(layer.kb), cache0=there["cache"], cache1=None, cache2=None,
                       cache3=None, lists=store(np.zeros((160, 16384), np.int32)), sheet=store(np.zeros((own, pages * 16), HALF)), **work)
        run()
        card.wait()
        q, iq, known, picked, out = (work[k].get() for k in ("q", "iq", "known", "picked", "output"))
        filled = there["cache"].get()
        untouched = np.ones(len(cache), bool)
        untouched[slot[mine]] = False
        assert (filled[untouched].view(np.uint16) == cache[untouched].view(np.uint16)).all(), "a place of another row was written"
        wide = now[first:first + own]
        off = {"q": ulps(q, wide @ layer.queries.T.astype(WIDE)), "kv": ulps(filled[slot[mine]][:, :512], exact[1][:, :512]), "index key": ulps(filled[slot[mine]][:, 512:], exact[1][:, 512:])}
        said = [f"{name} {steps:.2f}" for name, steps in off.items()]
        normed = layer.norm(wide, layer.qw, layer.qb)
        true = normed @ layer.wq_b.T.astype(WIDE)
        usual = (normed.astype(HALF).astype(WIDE) @ layer.wq_b.T.astype(WIDE)).astype(HALF)
        asked, as_usual = ulps(iq, true), ulps(usual, true)
        said.append(f"index query {asked:.2f} (as the short passes have it {as_usual:.2f})")
        # The folded matrix rounds weights, whereas the short path rounds
        # activations. Evaluate the folded expression separately in FP64.
        centered = wide - wide.mean(axis=1, keepdims=True)
        normal = centered / np.sqrt((centered ** 2).mean(axis=1, keepdims=True) + 1e-6)
        target = normal @ layer.folded.T + layer.bias
        off["folded query"] = ulps(iq, target)
        said.append(f"folded query {off['folded query']:.2f}")
        gains = known[:, 4:]
        off["its weight"] = ulps(gains, wide @ layer.index[128:].T.astype(WIDE))
        said.append(f"its weight {off['its weight']:.2f}")
        print(f"{rows} rows behind {history}, rank {rank}; largest errors in steps of a half: " + ", ".join(said), flush=True)
        assert all(e < .75 for e in off.values()), "a number is further from FP64 than its rounding"
        if rows > 64:
            assert asked < 2 * as_usual, "index query exceeds the short path's error budget"
        else:
            # The engine only uses this launch above 64 rows. For the extra
            # tiny cuts require the worst error of a correctly rounded fold.
            assert asked <= ulps(target.astype(HALF), true)

        # The reference takes four heads and at least 65 rows. Repeat rows only
        # in the reference, keeping their original positions and causal limits.
        count = max(65, own)
        take = np.arange(count) % own
        old = dict(where_at=store(where[first + take]), table=there["table"], iq=store(iq[take]),
                   raw=store(np.hstack([np.zeros((count, 128), HALF), gains[take].astype(HALF)])), cache=there["cache"],
                   picked=store(np.full((count, BEST), -1, np.int32)), scores=store(np.zeros((count, BEST), np.float32)),
                   scratch=store(np.zeros((count, 5120), np.int32)))
        quarters = [store(np.full((count, 1024), np.nan, HALF)) for _ in range(4)]
        short = [lib.door("nano_read", rows=count, pages=pages, slots=len(cache), chats=1,
                          q=store(q[take, i * 1024:(i + 1) * 1024]), output=output, **old) for i, output in enumerate(quarters)]
        for part in short:
            part()
        card.wait()
        theirs = old["picked"].get()[:own]
        their_out = np.hstack([part.get()[:own] for part in quarters]).reshape(own, 16, 256)
        assert np.isfinite(their_out).all(), "reference did not produce every head"
        sparse = where[first:first + own, 1] >= BEST
        other = [int(r) for r in np.flatnonzero(sparse) if set(picked[r]) != set(theirs[r])]
        assert all(len(set(picked[r])) == BEST for r in np.flatnonzero(sparse)), "a position was picked twice"
        print(f"  picks of {int(sparse.sum())} rows: {'all as the short passes pick' if not other else f'{len(other)} rows differ, first {other[:4]}'}", flush=True)

        assert np.isfinite(out).all(), "a head was not written"
        worst = [0.0, 0.0]
        apart = [0.0, 0.0]
        some = sorted({*range(0, own, max(1, own // 96)), *range(max(0, own - 9), own)})
        for r in some:
            count = history + first + r + 1
            chosen = slot[:count] if count <= BEST else slot[theirs[r]]
            truth = attended(q[r].reshape(16, 256), filled[chosen])
            size = np.sqrt((truth ** 2).mean())
            new = out[r].reshape(16, 256)
            for i, got in enumerate((new, their_out[r])):
                error = np.abs(got.astype(WIDE) - truth) / size
                worst[i], apart[i] = max(worst[i], float(error.max())), max(apart[i], float(np.sqrt((error ** 2).mean())))
        print(f"  attention, {len(some)} rows, error by the size of a row: largest {worst[0]:.2e}, mean square {apart[0]:.2e}; as it was: {worst[1]:.2e}, {apart[1]:.2e}", flush=True)
        assert not other and within_twice(*apart) and within_twice(*worst)
        if bench:
            laps = [(card.microseconds(short[0], 4), card.microseconds(run, 4)) for _ in range(5)]
            print("  us: a quarter of the queries of these rows, search on one card, as it was", *(f"{a:.0f}" for a, _ in laps), "| all of it by rows", *(f"{b:.0f}" for _, b in laps), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recorded", type=Path, required=True)
    parser.add_argument("--kernels", type=Path, required=True)
    parser.add_argument("--rows", type=int, nargs="+", default=[4096, 3718, 984, 700, 65, 5, 4])
    parser.add_argument("--history", type=int, nargs="+", default=[0, 4096])
    parser.add_argument("--rank", type=int, choices=range(4), nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--bench", action="store_true")
    a = parser.parse_args()
    if any(n < 4 or n > 4096 for n in a.rows):
        parser.error("a four-way test needs 4 to 4096 rows")
    card = Card(0)
    lib, layer = Kind(card, a.kernels, "attention"), Layer(a.recorded)
    print(card.name)
    fold = folded(card, lib, layer)
    for history in a.history:
        for rows in a.rows:
            for rank in a.rank:
                check(card, lib, layer, fold, rows, history, rank, a.bench)


if __name__ == "__main__":
    main()
