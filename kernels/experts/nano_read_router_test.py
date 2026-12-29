# SPDX-License-Identifier: Apache-2.0
"""Check the prompt router against the reference, including every FP32 product and gain."""
from __future__ import annotations

import argparse
import ctypes as C
from contextlib import ExitStack
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "crates/nano/tests"))
from nemo import Card, Float, Int, Kind, Ptr, Room


class Gemm(C.Structure):
    _fields_ = [("data", Ptr * 4), ("shape", Int * 3), ("alpha", Float), ("beta", Float),
                ("out", C.c_bool), ("acc", C.c_bool)]


class Choose(C.Structure):
    _fields_ = [("data", Ptr * 7), ("shape", Int * 4), ("scale", Float), ("bias_logits", C.c_bool)]


def replay(kernels: Path, vectors: Path, library: Path | None, sizes: list[int],
           baseline: bool, bench: bool, spoil: bool) -> None:
    assert (C.sizeof(Gemm), C.sizeof(Choose)) == (56, 80)
    assert all(65 <= n <= 4096 for n in sizes)
    card = Card(0)
    hp = Kind(card, kernels, "experts")
    with ExitStack() as scope, np.load(vectors / "experts_choose_ten.npz") as sample:
        rooms: list[Room] = []

        def store(x: np.ndarray) -> Room:
            room = Room(card, x)
            rooms.append(room)
            scope.callback(room.free)
            return room

        repeat = np.arange(4096) % len(sample["shortcut"])
        shortcut = store(sample["shortcut"][repeat])
        gate = store(sample["gate"])
        bias = store(sample["bias"])
        ids = store(np.full((4096, 10), -1, np.int32))
        gains = store(np.full((4096, 10), np.nan, np.float32))
        logits = store(np.full((4096, 512), np.nan, np.float32))
        if library is not None:
            lib = C.CDLL(str(library.resolve(strict=True)))
            lib.onecat_last_error.restype = C.c_char_p
            lib.onecat_session_compute_stream.restype = Ptr

            def checked(name: str, *args: object) -> None:
                code = getattr(lib, "onecat_" + name)(*args)
                if code:
                    raise RuntimeError((name, code, lib.onecat_last_error()))

            session = Ptr()
            checked("session_create", 0, C.byref(session))
            scope.callback(lib.onecat_session_destroy, session)
            stream = Ptr(lib.onecat_session_compute_stream(session))
            assert stream.value
            product = Gemm((Ptr*4)(shortcut.at, gate.at, None, logits.at), (Int*3)(4096, 512, 3072),
                           1, 0, True, True)
            choice = Choose((Ptr*7)(None, None, logits.at, bias.at, None, ids.at, gains.at),
                            (Int*4)(4096, 3072, 512, 10), 3.16, False)
            card("cuCtxSynchronize")
            checked("gemm_fp16_prompt_router", session, C.byref(product), stream)
            checked("moe_sigmoid_bias_topk_fp32", C.byref(choice), stream)
            checked("stream_sync", stream)
            expected, weights, scores = ids.get(), gains.get(), logits.get()
            assert np.isfinite(scores).all() and np.isfinite(weights).all()
            np.testing.assert_array_equal(expected, sample["ids"][repeat])
            np.testing.assert_allclose(weights, sample["gains"][repeat], atol=2e-6, rtol=1e-5)
        else:
            expected, weights = sample["ids"][repeat], sample["gains"][repeat]
        for n in sizes:
            params = dict(rows=n, shortcut=shortcut, gate=gate, bias=bias, ids=ids, gains=gains)
            prior = hp.door("choose_ten", **params)
            run = prior if baseline else hp.door("nano_read_router", logits=logits, **params)
            ids.put(np.full_like(expected, -1))
            gains.put(np.full_like(weights, np.nan))
            logits.put(np.full((4096, 512), np.nan, np.float32))
            run()
            card.wait()
            picked, actual = ids.get(), gains.get()
            if spoil:
                actual.view(np.uint32)[n-1, -1] ^= 0x80000000
            np.testing.assert_array_equal(picked[:n], expected[:n])
            assert np.all(picked[n:] == -1) and np.isnan(actual[n:]).all() and np.isnan(logits.get()[n:]).all()
            if library is None:
                np.testing.assert_allclose(actual[:n], weights[:n], atol=2e-6, rtol=1e-5)
            else:
                np.testing.assert_array_equal(actual[:n].view(np.uint32), weights[:n].view(np.uint32))
                if not baseline:
                    np.testing.assert_array_equal(logits.get()[:n].view(np.uint32), scores[:n].view(np.uint32))
            print(n, "reference exact" if library else "FP32 vectors passed", flush=True)
            if bench:
                assert library is not None and not baseline
                times: list[list[float]] = [[], []]
                for lap in range(4):
                    for side in (lap % 2, 1 - lap % 2):
                        times[side].append(card.microseconds((prior, run)[side], 4))
                        if side:
                            np.testing.assert_array_equal(ids.get()[:n], expected[:n])
                            np.testing.assert_array_equal(gains.get()[:n], weights[:n])
                print(f"{n} rows x4 us prior {times[0]} prompt {times[1]}", flush=True)
                if max(times[1]) >= min(times[0]) - np.ptp(times[0]):
                    raise ValueError("INCONCLUSIVE: gain within prior spread")
        for room in rooms:
            room.get()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kernels", type=Path)
    parser.add_argument("vectors", type=Path)
    parser.add_argument("--library", type=Path, help="the reference library on V100. Omit for the FP32 vector test on 3090.")
    parser.add_argument("--sizes", type=int, nargs="+", default=[65, 127, 256, 1024, 4095, 4096])
    for option in ("spoil", "baseline", "bench"):
        parser.add_argument("--" + option, action="store_true")
    replay(**vars(parser.parse_args()))
