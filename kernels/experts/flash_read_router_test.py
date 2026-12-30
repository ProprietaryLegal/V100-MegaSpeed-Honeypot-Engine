# SPDX-License-Identifier: Apache-2.0
"""flash_read_router_test.py LIBS DATA CUBLAS [--times] [--against LIBS] [--spoil] [--spoil-logits].

GATE_ROWS splits the installed prompt's FP32 linear projection across
cards. Use SGEMM only as a test oracle. Check every rank's posted IDs
and gains against both observed routes and a double precision score.
"""
import ctypes as C
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "test"))
from six import Card, Kind, Room, good, same  # noqa: E402
from product_pairs import pairs  # noqa: E402


def check(card, gate, blas, handle, data, n, tie=False, prior: Kind | None = None):
    keep = []
    def make(v):
        buf = Room(card, np.ascontiguousarray(v))
        keep.append(buf)
        return buf

    part = (n+3)//4
    rows = np.resize(data["hidden"], (n, 5120))
    x = make(rows)
    f = make(rows.astype(np.float32))
    raw = data["gate"]
    bias = data["bias"]
    if tie:
        raw, bias = np.zeros_like(raw), np.zeros_like(bias)
    weight = make(raw)
    expanded = (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    bf = make(expanded)
    # A half times a BF16 has at most 19 significant bits. For these
    # captures its FP32 product is exact, so an ordered FP32 cumulative
    # sum gives the bits of the scalar FMA chain for every expert.
    ordered = np.stack([np.cumsum(expanded * row, axis=1, dtype=np.float32)[:, -1]
                        for row in data["hidden"]])
    b = make(bias)
    logits = make(np.zeros((part, 384), np.float32))
    expected = make(np.zeros((part, 384), np.float32))
    outputs = [make(np.full((n*12,), -77, np.float32)) for _ in range(4)]
    ids, gains = [], []
    one, zero = C.c_float(1), C.c_float(0)
    worst = 0
    for rank in range(4):
        start = part*rank
        length = min(n-start, part)
        base = dict(rows=n, rank=rank, logits=logits)
        solve = gate.door("flash_logits", hidden=x, router=weight, **base)
        select = gate.door("flash_choose", bias=b, kinds=None, picture_bias=None, **base, **{f"dst{i}": v for i, v in enumerate(outputs)})
        solve()
        select()
        card.wait()
        if length <= 0:
            continue
        def stock():
            good(blas.cublasSgemm_v2(handle, 1, 0, 384, length, 5120, C.byref(one), C.c_void_p(bf.at), 5120,
                                    C.c_void_p(f.at + start*5120*4), 5120, C.byref(zero), C.c_void_p(expected.at), 384))
        stock()
        card.wait()
        ref = expected.get()[:length]
        scores = logits.get()[:length]
        assert np.isfinite(scores).all()
        if "--spoil-logits" in sys.argv:
            scores.view(np.uint32)[-1, -1] ^= 1
        same("ordered logits", scores, ordered[np.arange(start, start+length) % len(ordered)])
        worst = max(worst, float(np.max(abs(ref-scores))))
        score = np.sqrt(np.logaddexp(0., ref.astype(float)))
        choice = np.argsort(-(score + bias), kind="stable")[:, :6]
        gain = np.take_along_axis(score, choice, axis=1)
        ids.append(choice.astype(np.int32))
        gains.append(gain*1.5 / (gain.sum(-1, keepdims=True)+1.e-20))
        if "--times" in sys.argv and rank == 0 and n == 4092:
            assert "V100" in card.name
            pairs(card, "FP32 per rank", stock, solve, 4)
            if prior is not None:
                before = prior.door("flash_logits", hidden=x, router=weight, **base)
                before()
                card.wait()
                same("previous ordered logits", logits.get()[:length], scores)
                pairs(card, "prior vs new ordered logits", before, solve, 4)
            print("choose and post to local buffers us", card.microseconds(select, 10))
    ids = np.concatenate(ids)
    gains = np.concatenate(gains)
    if not tie:
        same("served picks", ids, np.resize(data["ids"].astype(np.int32), ids.shape))
    for out in outputs:
        result = out.get().reshape(2, n, 6)
        if "--spoil" in sys.argv:
            result[1].view(np.int32)[-1, -1] ^= 1
        same("expert IDs", result[1].view(np.int32), ids)
        error = np.max(abs(result[0]-gains))
        assert error < 2.e-6, error
    print("rows", n, "tie", tie, "picks identical, max logit and gain error", worst, error)
    for buf in keep:
        buf.free()


if __name__ == "__main__":
    card = Card(0)
    gate = Kind(card, Path(sys.argv[1]), "experts")
    prior = None
    if "--against" in sys.argv:
        prior = Kind(card, Path(sys.argv[sys.argv.index("--against")+1]), "experts")
    blas = C.CDLL(sys.argv[3])
    handle = C.c_void_p()
    good(blas.cublasCreate_v2(C.byref(handle)))
    good(blas.cublasSetStream_v2(handle, card.queue))
    names = sorted(Path(sys.argv[2]).glob("layer*.npz"))
    assert names, "no route captures"
    for name in names:
        print(name.stem)
        with np.load(name) as data:
            for rows in (7, 9, 127, 129, 257, 4092):
                check(card, gate, blas, handle, data, rows, prior=prior)
            check(card, gate, blas, handle, data, 31, True)
    good(blas.cublasDestroy_v2(handle))
