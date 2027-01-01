# SPDX-License-Identifier: Apache-2.0
"""Actual Nano inputs and weights. Check complete products and untouched tails."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import ctypes as C
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "crates/nano/tests"), str(ROOT / "kernels/state")]
from compare import rows
from cut import Card, Image, Kind, Room
from nano_read_nemo import Gemm, I, P
from older import Older
from proof import read


def sources(pack: Path, data: Path, rank: int) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    hp = Image(pack, rank)

    def weights(prefix: str, *names: str) -> np.ndarray:
        return np.concatenate([hp.get(prefix + s + ".weight").reshape(-1, 3072) for s in names])

    def feed(i: int) -> np.ndarray:
        prefix = f"layers.{min(i, 5)}."
        with np.load(data / "hf" / f"layer{i}.npz") as hf:
            return read(hf["before"].astype(np.float16), hp.get(prefix + "ffn_connection.reader.read_logit"),
                        hp.get(prefix + "ffn_norm.weight"))

    root = data / "vectors"
    with np.load(root / "state_read_three.npz") as state, np.load(root / "attention_index_keys.npz") as keys:
        values = {
            4632: (state["output"], weights("layers.0.attention.", "wq", "wk", "wv", "wo_gate", "w_decay", "w_beta")),
            1024: (feed(6), weights("layers.5.shared_experts.", "w1")),
            3072: (feed(1), weights("layers.1.ffn.ffn.", "w1")),
            512: (keys["input"], weights("layers.5.attention.", "wk", "wv")),
        }
    for part, name in ((1024, "layers.5.shared_experts.w1.weight"), (3072, "layers.1.ffn.ffn.w1.weight")):
        stripes = [Image(pack, i).get(name).reshape(part, 3072) for i in range(4)]
        values[4 * part] = (values[part][0], np.concatenate(stripes))
    with np.load(root / "experts_choose_ten.npz") as gate:
        values[768] = (gate["shortcut"], weights("layers.5.", "routed_expert_down_proj"))
    for n, (x, w) in values.items():
        assert w.shape == (n, 3072) and x.shape[1] == 3072 and x.dtype == w.dtype == np.float16
    return values


def exact(actual: np.ndarray, expected: np.ndarray, n: int, spoil: bool) -> None:
    assert actual.shape == expected.shape and np.isfinite(expected[:n]).all()
    if spoil:
        actual.view(np.uint16)[n - 1, -1] ^= 1
    np.testing.assert_array_equal(actual[:n].view(np.uint16), expected[:n].view(np.uint16))
    assert np.isnan(actual[n:]).all()


def trial(kernels: Path, data: Path, pack: Path, library: Path, rank: int,
          sizes: list[int], widths: list[int], bench: bool, spoil: bool, previous: Path | None,
          down: bool = False) -> None:
    if down:
        assert widths == [768] and set(sizes) <= {256, 1024} and previous is None
    assert all(65 <= n <= 4096 for n in sizes) and C.sizeof(Gemm) == 56
    inputs = sources(pack, data, rank)
    card = Card(rank)
    prior = Kind(card, kernels, "multiply") if previous is None else Kind(card, previous, "experts")
    prompt = Kind(card, kernels, "experts")
    older = Older(library)
    compute_stream = older.fn("session_compute_stream")
    compute_stream.restype = P

    def call(symbol: str, *args: object) -> None:
        if older.fn(symbol)(*args):
            raise RuntimeError((symbol, older.why()))

    with ExitStack() as outer:
        sess = P()
        call("session_create", rank, C.byref(sess))
        outer.callback(older.fn("session_destroy"), sess)
        stream = P(compute_stream(sess))
        assert stream.value
        for columns in widths:
            x, w = inputs[columns]
            reference = (x.astype(np.float64) @ w.astype(np.float64).T).astype(np.float16)
            with ExitStack() as scope:
                room = {}
                blank = np.full((max(sizes) + 1, columns), np.nan, np.float16)
                for key, src in (("input", x[np.arange(max(sizes)) % len(x)]), ("matrix", w), ("output", blank)):
                    room[key] = Room(card, src)
                    scope.callback(room[key].free)
                dst = room["output"]
                for n in sizes:
                    args = dict(rows=n, columns=columns, **room)
                    old = (prior.door("half_rows", **args, width=3072) if previous is None else
                           prior.door("nano_read_linear", **args))
                    new = (prompt.door("nano_read_down", rows=n, **room) if down else
                           prompt.door("nano_read_linear", **args))
                    desc = Gemm((P * 4)(room["input"].at, room["matrix"].at, None, dst.at),
                                (I * 3)(n, columns, 3072), 1, 0, False, True)
                    dst.put(blank)
                    card("cuCtxSynchronize")
                    call("gemm_fp16", sess, C.byref(desc), stream)
                    call("stream_sync", stream)
                    expected = dst.get()
                    assert np.isnan(expected[n:]).all()
                    rows("installed", expected[:len(x)], reference)
                    # Down feeds the routed experts. The reference here is the
                    # engine's ordered sum of 16 partial products.
                    if down:
                        dst.put(blank)
                        old()
                        card.wait()
                        expected = dst.get()
                        rows("half_rows", expected[:len(x)], reference)
                    dst.put(blank)
                    new()
                    card.wait()
                    exact(dst.get(), expected, n, spoil)
                    source = "half_rows" if down else "reference"
                    print(f"rank {rank} {n} x {columns} exact with {source}", flush=True)
                    if bench:
                        if previous is not None:
                            assert n * columns >= 256 * 1024
                            # Leave 512 KiB of real dirty output before each multiply.
                            write = prior.door("squared", rows=256, width=1024, hidden=dst)

                        def timed() -> None:
                            if previous is not None:
                                write()
                            (old, new)[side]()

                        times: list[list[float]] = [[], []]
                        for lap in range(4):
                            for side in (lap % 2, 1 - lap % 2):
                                dst.put(blank if previous is None else expected)
                                times[side].append(card.microseconds(timed, 8))
                                result = dst.get()
                                if side or down or previous is not None:
                                    exact(result, expected, n, False)
                                else:
                                    rows("prior", result[:len(x)], reference)
                        gain = min(times[0]) - np.ptp(times[0]) - max(times[1])
                        verdict = "faster" if gain > 0 else "INCONCLUSIVE"
                        print(f"rank {rank} {n} x {columns} us x8 prior {times[0]} new {times[1]} {verdict}", flush=True)
                        if down and gain <= 0:
                            raise ValueError("INCONCLUSIVE: gain within prior spread")
                for value in room.values():
                    value.get()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("kernels", "data", "pack"):
        parser.add_argument(name, type=Path)
    parser.add_argument("library", type=Path, help="folder with the older build's library")
    parser.add_argument("--rank", type=int, choices=range(4), required=True)
    parser.add_argument("--sizes", type=int, nargs="+", default=[65, 513, 1024, 4095, 4096])
    parser.add_argument("--widths", type=int, nargs="+", default=[4632, 1024, 3072, 512])
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--down", action="store_true", help="compare --widths 768 --sizes 256 1024 with half_rows")
    parser.add_argument("--previous", type=Path, help="pair TN builds after the same 512 KiB device write")
    parser.add_argument("--spoil", action="store_true")
    trial(**vars(parser.parse_args()))
