# SPDX-License-Identifier: Apache-2.0
"""Four queues on one card. Compare Qwen4's n-gram update with FP64 and with the full-row door."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "links"))
from qwen_stripes_check import Card, Gate, Kind, Room, read_weights, together

H, F, D = np.float16, np.float32, np.float64
WIDTH, STREAMS, TAIL = 2048, 8192, 9


def rms(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-6) * (1 + w.reshape(4, WIDTH))


def errors(x: np.ndarray, truth: np.ndarray) -> tuple[float, float]:
    assert x.shape == truth.shape and np.isfinite(x).all() and np.count_nonzero(truth)
    diff = x.astype(D) - truth
    return float(np.linalg.norm(diff) / np.linalg.norm(truth)), float(np.max(np.abs(diff)))


class Rows:
    def __init__(self, root: Path) -> None:
        cap = root / "capture-129"
        meta = json.loads((cap / "state_lexical.json").read_bytes())
        self.weights = read_weights(root / "cut/rank0.hpk", meta)
        self.scale = meta["args"]["scale"]
        self.features = np.fromfile(cap / "state_lexical.features.in", np.uint8).reshape(-1, WIDTH)
        self.wide = np.fromfile(cap / "state_inject.wide.in", F).reshape(-1, STREAMS)
        self.gains = np.fromfile(cap / "state_inject.gains.in", F).reshape(-1, 4)
        self.past = np.fromfile(cap / "state_lexical.history.out", H).reshape(TAIL, STREAMS)
        self.hidden = np.fromfile(cap / "state_mix.hidden.out", H).reshape(-1, WIDTH)
        with np.load(root.parent / "qwen-rows/expert64.npz") as saved:
            self.shares = saved["routed"].astype(H)
        self.n = len(self.features)
        assert self.shares.shape == (4, self.n, WIDTH) and self.n == 129 and self.scale == 21 / 4096
        assert np.isfinite(self.shares).all() and self.past.any()
        # These are the four FP16 operands at the new door. The previous
        # projection is compared on the same FP32 residuals, including the FMA.
        self.incoming = self.wide.reshape(-1, 4, WIDTH) + self.gains.astype(D)[..., None] * self.shares.astype(D).sum(0)[:, None]
        w = {k: v.astype(D) for k, v in self.weights.items()}
        f = self.features
        exponent = (f >> 3 & 15).astype(int)
        x = np.ldexp((f & 7) / 8 + (exponent > 0), np.maximum(exponent, 1) - 7) * np.where(f < 128, self.scale, -self.scale)
        np.testing.assert_array_equal(x, x.astype(H))
        key = (x @ w["key"].reshape(-1, WIDTH).T).reshape(-1, 4, WIDTH)
        value = x @ w["value"].reshape(-1, WIDTH).T
        dot = (rms(key, w["nk"]) * rms(self.incoming, w["nq"])).sum(-1) / np.sqrt(WIDTH)
        gain = 1 / (1 + np.exp(-np.sign(dot) * np.sqrt(np.maximum(np.abs(dot), 1e-6))))
        g = gain[..., None] * value[:, None]
        self.gated = g.reshape(-1, STREAMS)
        self.norm = rms(g, w["nc"]).reshape(-1, STREAMS)
        self.conv = w["conv"].reshape(-1, 4).T

    def old(self, api: Kind, ids: np.ndarray, past: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = len(ids)
        keep = n if n <= 8 else 1
        data = self.weights | dict(wide=self.incoming[ids].astype(F).reshape(-1, STREAMS), features=self.features[ids], past=past,
                                   history=np.full((keep, TAIL, STREAMS), np.nan, H), scratch=np.empty((n, 26624), F))
        rooms = {k: Room(api.card, v) for k, v in data.items()}
        api.door("lexical", rows=n, keep=keep, scale=self.scale, **rooms)()
        api.card.wait()
        work = rooms["scratch"].get()
        gated = work[:, 12288:20480].copy()
        norm = work[:, 2048:10240].astype(H)
        wide = rooms["wide"].get()
        tape = np.vstack((past, norm))
        np.testing.assert_array_equal(rooms["history"].get(), [tape[j:j + TAIL] for j in range(n - keep + 1, n + 1)])
        for room in rooms.values():
            room.free()
        return gated, norm, wide

    def finish(self, wide: np.ndarray, gated: np.ndarray, norm: np.ndarray, past: np.ndarray) -> np.ndarray:
        tail = np.vstack((past, norm))
        c = sum(tail[j:j + len(norm)].astype(D) * w for j, w in zip(range(0, 10, 3), self.conv, strict=True))
        return wide + gated + c / (1 + np.exp(-c))


class Rank:
    def __init__(self, lib: Path, rank: int, rows: Rows) -> None:
        self.card = Card(0)
        self.rank, self.gate = rank, Gate(self.card)
        self.api = Kind(self.card, lib, "state")
        self.state = Room(self.card, np.zeros(256, np.uint8))
        self.mail = Room(self.card, np.zeros(768, np.uint8))
        self.weights = {k: Room(self.card, v) for k, v in rows.weights.items()}

    def here(self) -> None:
        # All four queues belong to the same primary context.
        pass

    def hold(self, rows: Rows, ids: np.ndarray, chats: list[int], pasts: list[np.ndarray]) -> None:
        n = len(ids)
        width = (n + 3) // 4
        self.start = self.rank * width
        mine = ids[self.start:self.start + width]
        self.common = dict(rank=self.rank, rows=n, stripe=width, owned=len(mine), state=self.state)
        share = np.full((4, width, WIDTH), np.nan, H)
        share[:, :len(mine)] = rows.shares[:, mine]
        self.b = {k: Room(self.card, v) for k, v in dict(
            share=share, gains=rows.gains[mine], wide=rows.wide[mine], features=rows.features[mine],
            gated=np.full((len(mine), STREAMS), np.nan, F), scratch=np.empty((len(mine), 12288), F),
            local=rows.hidden[mine], hidden=np.full((n, WIDTH), np.nan, H)).items()}
        self.past = [Room(self.card, past) for past in pasts]
        self.history = [Room(self.card, np.full((n if n <= 8 else 1, TAIL, STREAMS), np.nan, H)) for n in chats]

    def plan(self, rows: Rows, ranks: list[Rank], chats: list[int]) -> None:
        mail = {f"mail{i}": p.mail for i, p in enumerate(ranks)}
        other = [p.b["hidden"].at + self.start * WIDTH * 2 for p in ranks if p is not self]
        self.gather = self.api.door("qwen_gather", **self.common, **mail, local=self.b["local"], hidden=self.b["hidden"],
                                    **{f"peer{i}": at for i, at in enumerate(other)})
        args = {k: v for k, v in self.b.items() if k not in ("hidden", "local")}
        self.ngram = self.api.door("qwen_ngram", **self.common, **mail, **args, scale=rows.scale,
                                   **{k: v for k, v in self.weights.items() if k != "conv"})
        shares = {f"share{i}": r.b["share"] for i, r in enumerate(ranks)}
        at = 0
        self.ends = []
        for i, n in enumerate(chats):
            self.ends.append(self.api.door("qwen_convolve", **self.common, **shares, start=at, count=n, keep=n if n <= 8 else 1,
                                           conv=self.weights["conv"], past=self.past[i], history=self.history[i],
                                           wide=self.b["wide"], gated=self.b["gated"]))
            at += n

    def finish(self) -> None:
        for launch in self.ends:
            launch()

    def free(self) -> None:
        for room in [*self.b.values(), *self.past, *self.history]:
            room.get()
            room.free()


def check(rows: Rows, ranks: list[Rank], chats: list[int], offset: int, spoil: str,
          pasts: list[np.ndarray]) -> tuple[np.ndarray, list[np.ndarray]]:
    assert len(chats) == len(pasts)
    n = sum(chats)
    ids = (np.arange(n) + offset) % rows.n
    for r in ranks:
        r.hold(rows, ids, chats, pasts)
    for r in ranks:
        r.plan(rows, ranks, chats)
    if spoil:
        room = ranks[-1].b[spoil]
        room.put(np.zeros_like(room.get()))
    together(ranks, ["gather", "ngram", "finish"])
    for r in ranks:
        assert not r.state.get().view(np.uint32)[0] and not r.mail.get().view(np.uint32)[0]
        np.testing.assert_array_equal(r.b["hidden"].get().view("H"), rows.hidden[ids].view("H"))
    norm = np.concatenate([r.b["share"].get().reshape(-1, STREAMS)[:r.common["owned"]] for r in ranks])
    gated = np.concatenate([r.b["gated"].get() for r in ranks])
    wide = np.concatenate([r.b["wide"].get() for r in ranks])
    ok = True

    def compare(name: str, x: np.ndarray, old: np.ndarray, truth: np.ndarray) -> None:
        nonlocal ok
        now, before = errors(x, truth), errors(old, truth)
        print(f"{name} {x.size} values, relative norm and max error, old {before}, new {now}", flush=True)
        ok &= all(a <= b for a, b in zip(now, before, strict=True))

    print("chats", chats, flush=True)
    compare("gated", gated, rows.old_gated[ids], rows.gated[ids])
    compare("normalized", norm, rows.old_norm[ids], rows.norm[ids])
    at = 0
    for i, count in enumerate(chats):
        sl = slice(at, at + count)
        which = ids[sl]
        past = pasts[i]
        tape = np.vstack((past, norm[sl]))
        expected = np.stack([tape[j:j + TAIL] for j in (range(1, count + 1) if count <= 8 else [count])])
        for r in ranks:
            np.testing.assert_array_equal(r.history[i].get().view("H"), expected.view("H"))
        base = rows.incoming.reshape(-1, STREAMS)[which]
        truth = rows.finish(base, rows.gated[which], rows.norm[which].astype(H), past)
        old = rows.finish(base.astype(F), rows.old_gated[which].astype(D), rows.old_norm[which], past).astype(F)
        compare("wide (FP64 convolution on old projection)", wide[sl], old, truth)
        # Also run the old CUDA convolution with these exact chat boundaries.
        _, _, previous = rows.old(ranks[0].api, which, past)
        compare("wide", wide[sl], previous, truth)
        at += count
    assert ok, "worse than the previous projection against FP64"
    histories = [room.get()[-1] for room in ranks[0].history]
    for r in ranks:
        r.free()
    return wide, histories


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lib", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--spoil", choices=("local", "wide", "share", "gains", "features"), default="")
    args = parser.parse_args()
    capture = Rows(args.root)
    peers = [Rank(args.lib, k, capture) for k in range(4)]
    capture.old_gated, capture.old_norm, _ = capture.old(peers[0].api, np.arange(capture.n), capture.past)
    for i, batch in enumerate(([512], [513], [1024], [1025], [4095], [4096], [125, 8, 1, 9, 370], [3070, 1026],
                               [17], [18], [20], [31], [8, 1, 8], [32], [33], [64], [65], [115], [128], [256], [384], [511], [8, 1, 9, 15])):
        pasts = [np.roll(capture.past, j, axis=0) for j in range(len(batch))]
        wide, histories = check(capture, peers, batch, 17 * i, args.spoil, pasts)
        if batch == [4096]:
            # Change every stripe boundary. The second pass starts from the
            # actual half rows saved on the first pass.
            cut = 2106
            first, saved = check(capture, peers, [cut], 17 * i, args.spoil, pasts)
            rest, final = check(capture, peers, [4096 - cut], 17 * i + cut, args.spoil, saved)
            np.testing.assert_array_equal(first.view("I"), wide[:cut].view("I"))
            np.testing.assert_array_equal(rest.view("I"), wide[cut:].view("I"))
            np.testing.assert_array_equal(final[0].view("H"), histories[0].view("H"))
            print("resume after 2106 rows, wide and history bit exact", flush=True)
    print("four ranks, all histories exact")
