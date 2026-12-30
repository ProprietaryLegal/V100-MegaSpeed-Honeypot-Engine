# SPDX-License-Identifier: Apache-2.0
"""Check the ends of the three stages against FP64 and golden-near.

ink_exit_test.py CAPTURES [LIBRARY_DIR]. CAPTURES contains rank-zero
L{16,17,32,33,47}r0.dense, the corresponding .w00038.safetensors and
head.r0. The input contains all four cards' expert contributions.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / "test"), str(root / "multiply")]
from card import Card, Kind, Room
from ink_test import field


def norm(x: np.ndarray) -> np.ndarray:
    return x / np.sqrt((x * x).mean(axis=-1, keepdims=True) + 1e-6)


class Mix:
    def __init__(self, taps: np.ndarray, query: np.ndarray, gain: np.ndarray):
        self.taps = taps
        self.query = query.reshape(-1, 4608)
        self.gain = gain.reshape(-1, 4608)
        self.asks = self.query.shape[0]
        self.folded = taps.astype("f8").copy()
        self.folded[0] += 1
        self.folded /= np.sqrt(5)
        self.keys = self.query.astype("f8") / np.sqrt(4608)
        pairs = [*self.folded]
        for q, g in zip(self.keys, self.gain, strict=True):
            pairs.extend([q, g])
        self.table = np.array(pairs, "f4").reshape(-1, 2, 72, 32, 2).transpose(2, 0, 3, 1, 4).copy()

    def scores(self, blocks: np.ndarray) -> np.ndarray:
        return np.einsum("qh,brh->qrb", self.keys, blocks.astype("f8"))


def check_mix(got: np.ndarray, expected: np.ndarray, live: int):
    if not np.isnan(got[:, live:]).all():
        raise ValueError("inactive mix written")
    delta = np.abs(got[:, :live] - expected[:, :live])
    if not np.isfinite(delta).all() or (delta > .001 + .001 * np.abs(expected[:, :live])).any():
        raise ValueError(f"mixed element error {delta.max()}")
    ratio = np.linalg.norm(delta, axis=2) / np.linalg.norm(expected[:, :live], axis=2)
    if not np.isfinite(ratio).all() or (ratio > .001).any():
        raise ValueError(f"mixed row relative error {ratio.max()}")
    return ratio.max(initial=0.)


class Exit:
    def __init__(self, root: Path, layer: int):
        self.layer = layer
        def take(name):
            return field(root / f"L{layer:02}.w00038.safetensors", name, "F32")
        def dense(n, name):
            return field(root / f"L{n:02}r0.dense", name, "F32")
        taps = dense(layer, "mlp_taps")
        self.next = None
        if layer == 47:
            self.mix = Mix(taps, field(root / "head.r0", "output_query", "F32"), field(root / "head.r0", "norm", "F32"))
        else:
            self.mix = Mix(taps, dense(layer + 1, "attn_query"), dense(layer + 1, "attn_norm"))
            self.next = Mix(*[dense(layer + 1, n) for n in ("attn_taps", "mlp_query", "mlp_norm")])
        self.partial = take("partial_mid")[:8].copy()
        self.parts = take("exp_part")[:8].transpose(1, 0, 2).astype("f2").copy()
        self.before = take("before.exp_out").astype("f2")
        self.blocks = np.zeros((8, 8, 4608), "f2")
        done = {16: 3, 32: 6, 47: 8}[layer]
        self.blocks[:done] = take("n_mlp")[:8, :-1].transpose(1, 0, 2)
        self.scores = self.mix.scores(self.blocks).astype("f4")
        # Mail arrives in rank order, each add rounded to FP32. The current
        # sum enters the convolution in float. Prior sums travel in halves.
        a, b, c, d = self.parts.astype("f4")
        self.total = a + b + c + d
        self.sum, self.x = self.reference(self.total, done)
        check_mix(self.x.astype("f2"), self.x, 8)
        spoiled = self.reference(a + b + c, done)[1].astype("f2")
        try:
            check_mix(spoiled, self.x, 8)
        except ValueError:
            pass
        else:
            raise ValueError("missed a dropped rank")
        print(f"L{layer}: {self.x.size} mixed outputs, {np.count_nonzero(self.sum)} nonzero partials, dropped rank caught")

    def reference(self, current: np.ndarray, done: int):
        lines = np.concatenate([self.before, current.astype("f2")]).astype("f8")
        partial = self.partial.astype("f8") + self.mix.folded[0] * current
        for lag in (1, 2, 3):
            partial += self.mix.folded[lag] * lines[3 - lag:11 - lag]
        source = np.concatenate([self.blocks[:done].astype("f8"), norm(partial)[None]])
        scores = self.mix.scores(source)
        weights = np.exp(scores - scores.max(axis=2, keepdims=True))
        weights /= weights.sum(axis=2, keepdims=True)
        product = np.einsum("qrb,brh->qrh", weights, source)
        return partial, norm(product) * self.mix.gain[:, None]


def test(case: Exit, lib: Kind):
    tile = 8, 4608
    objects = []
    def room(x):
        r = Room(lib.card, np.ascontiguousarray(x))
        objects.append(r)
        return r
    def prepare(mix):
        table = room(np.full_like(mix.table, np.nan))
        lib.door("ink_mix", asks=mix.asks, taps=room(mix.taps), query=room(mix.query),
                 gain=room(mix.gain), table=table)()
        lib.card.wait()
        if not np.array_equal(table.get(), mix.table):
            raise ValueError("folded constants differ")
        return table

    table = prepare(case.mix)
    extras = {}
    mark = np.full(tile, np.nan, "f2")
    if case.layer == 16:
        extras["tap"] = room(mark)
    empty_scores = np.full((8, 8), np.nan, "f4")
    if case.next:
        extras["next_table"] = prepare(case.next)
        extras["next_scores"] = room(empty_scores)
    h = np.zeros(16, "i4")
    h[:4] = [1, 1, 38, 8]
    head, partial, blocks = room(h), room(case.partial), room(case.blocks)
    mail, part = room(case.parts), room(case.parts[0])
    history = np.zeros((2, 32, 4608), "f2")
    history[1, 3:6] = case.before
    past = room(history)
    poison = np.full(case.x.shape, np.nan, "f2")
    out, status = room(poison), room(np.zeros(1, "u4"))
    meet = room(np.full(166272, 0x7f, "u1"))
    scores, before = room(case.scores), room(case.before)
    worst = 0.
    reference = None
    for rank in range(4):
        call = lib.door(f"ink_exit_{case.layer}", card=rank, slots=2, slot_bytes=history[0].nbytes,
                        limit=5500000000, head=head, mail=mail, part=part, table=table, before=before,
                        history=past, partial=partial, blocks=blocks, scores=scores, x=out,
                        meet=meet, status=status, **extras)
        for live in [*range(8, -1, -1), *([8] * 19 if rank == 0 else [])]:
            h[3] = live
            head.put(h)
            letters = case.parts.copy()
            letters[rank].view("u2")[:] = 0x7f7f
            mail.put(letters)
            part.put(case.parts[rank].copy())
            partial.put(case.partial)
            past.put(history)
            out.put(poison)
            if case.next:
                extras["next_scores"].put(empty_scores)
            if case.layer == 16:
                extras["tap"].put(mark)
            call()
            lib.card.wait()
            if status.get()[0] or not np.array_equal(head.get(), h):
                raise ValueError(f"exit header changed or status {status.get()[0]:#x}")
            got = out.get()
            worst = max(worst, check_mix(got, case.x, live))
            if reference is None:
                reference = got
            np.testing.assert_array_equal(got[:, :live].view("u2"), reference[:, :live].view("u2"))
            delta = partial.get()
            np.testing.assert_array_equal(delta[live:], case.partial[live:])
            np.testing.assert_allclose(delta[:live], case.sum[:live], rtol=3e-6, atol=3e-5)
            expected = history.copy()
            expected[1, 6:6 + live] = case.total[:live]
            np.testing.assert_array_equal(past.get().view("u2"), expected.view("u2"))
            letters[:, :live].view("u2")[:] = 0x7f7f
            np.testing.assert_array_equal(mail.get().view("u2"), letters.view("u2"))
            own = case.parts[rank].copy()
            own[:live].view("u2")[:] = 0x7f7f
            np.testing.assert_array_equal(part.get().view("u2"), own.view("u2"))
            if case.next:
                expect = empty_scores.copy()
                expect[:live] = case.next.scores(case.blocks)[0, :live]
                np.testing.assert_allclose(extras["next_scores"].get(), expect, rtol=2e-5, atol=2e-5)
            if case.layer == 16:
                tap = mark.copy()
                tap[:live] = delta[:live]
                np.testing.assert_array_equal(extras["tap"].get().view("u2"), tap.view("u2"))
    np.testing.assert_array_equal(blocks.get(), case.blocks)
    for r in objects:
        r.free()
    print(f"all ranks and rows, maximum FP64 relative error {worst:.6g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", type=Path)
    parser.add_argument("library", nargs="?", type=Path)
    args = parser.parse_args()
    library = Kind(Card(0), args.library, "links") if args.library else None
    for layer in (16, 32, 47):
        case = Exit(args.captures, layer)
        if library:
            test(case, library)
    print("PASS", "device" if library else "host judges only")
