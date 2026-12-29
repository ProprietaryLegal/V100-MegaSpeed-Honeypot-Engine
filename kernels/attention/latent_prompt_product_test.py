# SPDX-License-Identifier: Apache-2.0
"""latent_prompt_product_test.py LIBS CUT_SO DATA [--times] [--spoil] [--spoil-pad] [--blas LIB].

Use recorded activation and weight values at each dense shape. Compare the
FP16 x FP16 programs of CUT_SO with native row-row and row-column. Use
program 3 for this comparison. The serving table uses 2
for full OA and 3 for each quarter of QA + KV. With --blas, also check
the V100 library choices for joined gate/up, full QA + KV and shared down.
"""
import ctypes as C
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "state"))
from flash_read_test import Call, Card, Kind, Room, good, same  # noqa: E402
from product_pairs import pairs  # noqa: E402


def blas_product(blas, handle, arg: Call, down: Room | None):
    # fixed_blas.py uses column-major w[n,k] x x[k,m] with FP32 sums.
    # The restored down matrix already lies in [n,k] row order.
    one, zero = C.c_float(1), C.c_float(0)
    matrix = arg.w if down is None else down.at
    def call() -> None:
        good(blas.cublasGemmEx(handle, int(down is not None), 0, arg.n, arg.m, arg.k,
                              C.byref(one), C.c_void_p(matrix), 2, arg.n if down is None else arg.k,
                              C.c_void_p(arg.x), 2, arg.k, C.byref(zero), C.c_void_p(arg.out), 2, arg.n, 68, 99))
    return call


def main():
    card = Card(0)
    gate = Kind(card, Path(sys.argv[1]), "attention")
    cut = C.CDLL(sys.argv[2]).cut_launch
    inputs = np.load(Path(sys.argv[3]) / "input.npz")
    if "--blas" in sys.argv:
        blas = C.CDLL(sys.argv[sys.argv.index("--blas")+1])
        handle = C.c_void_p()
        good(blas.cublasCreate_v2(C.byref(handle)))
        good(blas.cublasSetStream_v2(handle, card.queue))
        good(blas.cublasSetMathMode(handle, 1 | 16))
    for k, c, g in ((5120, 1792, 1), (1280, 8192, 1), (4096, 1024, 2), (2048, 5120, 1),
                    (5120, 1152, 1), (576, 5120, 1), (32, 32, 2), (96, 288, 1)):
        matrix = np.resize(inputs["oa"], (k, g*c))
        assert matrix.dtype == np.float16
        w = Room(card, matrix)
        transposed = Room(card, matrix.T.copy()) if k == 576 else None
        for n in ((7, 129, 257) if k < 128 else (7, 127, 129, 1023, 4092)):
            x = Room(card, np.resize(inputs["query"], (n, g*k)))
            # Both doors promise @4. Offset the clipped 129-row case
            # by one half pair and protect the uncovered part at each end.
            pad = 2 if n == 129 else 0
            got = Room(card, np.full(n*g*c + 2*pad, -1, np.float16))
            result = got.at + pad*2
            want = Room(card, np.ones((n, g*c), np.float16))
            arg = Call(x.at, w.at, want.at, k*g, c*g, c*g, n, c, k, g)

            def stock(tile: int = 3) -> None:
                good(cut(C.byref(arg), tile, card.queue))

            if transposed is None:
                run = gate.door("latent_prompt_product", rows=n, groups=g, inner=k, columns=c,
                                input=x, matrix=w, output=result)
            else:
                run = gate.door("latent_prompt_down", rows=n, input=x, matrix=transposed, output=result)
            stock()
            run()
            card.wait()
            a, storage = want.get(), got.get()
            if pad:
                if "--spoil-pad" in sys.argv:
                    storage[-1] = 0
                assert (storage[:pad] == -1).all() and (storage[-pad:] == -1).all(), "outside product"
            b = storage[pad:pad+n*g*c].reshape(n, g*c)
            if "--spoil" in sys.argv:
                b.view(np.uint16)[-1, -1] ^= 1
            assert np.isfinite(a).all() and np.ptp(a) > 0
            label = f"{n}x{k}x{c}x{g}"
            same(label, b, a)
            print(label, "equal")
            if "--times" in sys.argv and (n == 4092 or (n, c) == (1023, 1792)):
                pairs(card, label + " tile 3", stock, run, 3)
            if n == 4092 and (g == 2 or ("--blas" in sys.argv and k in (5120, 576))):
                if g == 2:
                    served = lambda: stock(2)
                else:
                    served = blas_product(blas, handle, arg, transposed)
                want.put(np.full((n, g*c), np.nan, np.float16))
                served()
                card.wait()
                same(label + " serving program", b, want.get())
                if "--times" in sys.argv:
                    pairs(card, label + (" tile 2" if g == 2 else " cuBLAS"), served, run, 3)
            for block in (x, got, want):
                block.free()
        w.free()
        if transposed is not None:
            transposed.free()
    if "--blas" in sys.argv:
        good(blas.cublasDestroy_v2(handle))


if __name__ == "__main__":
    main()
