# SPDX-License-Identifier: Apache-2.0
"""mixer.py LIB CAPTURE-129 PACK [--spoil]. Check gains, hidden and the residual."""
import json
from pathlib import Path
import sys

import numpy as np
from doors import Card, Kind, Room, compare


def check(lib, capture, pack, spoil):
    card = Card(0)
    abi = Kind(card, lib, "state")
    meta = json.loads((capture / "state_mix.json").read_text())
    n = meta["args"]["rows"]
    wide = np.fromfile(capture / "state_mix.wide.in", np.float32).reshape(n, -1)
    gains = np.fromfile(capture / "state_inject.gains.in", np.float32).reshape(n, -1)
    result = np.fromfile(capture / "state_inject.result.in", np.float16).reshape(n, -1)
    expected = {k: np.fromfile(capture / f"state_mix.{k}.out", ty).reshape(n, -1)[:64].ravel()
                for k, ty in (("hidden", np.float16), ("gains", np.float32))}
    weights = {k: Room(card, np.memmap(pack / "rank0.hpk", np.uint8, "r", at, (size,)))
               for k, (at, size) in meta["weights"].items()}

    def run(first, rows, inject=False, fused=False):
        view = slice(first, first + rows)
        b = {k: Room(card, np.empty(size // n * rows, np.uint8)) for k, (_, size) in meta["buffers"].items()}
        residual = Room(card, result[view].copy())
        try:
            b["wide"].put(wide[view].copy())
            b["gains"].put(gains[view].copy())
            if inject:
                abi.door("inject", rows=rows, wide=b["wide"], gains=b["gains"], result=residual)()
            if fused:
                launch = abi.door("add_mix", rows=rows, **b, **weights, result=residual)
            else:
                launch = abi.door("mix", rows=rows, **b, **weights)
            launch()
            card.wait()
            got = {k: b[k].get() for k in ("wide", "hidden", "gains")}
            if rows > 1 and not (inject or fused):
                print(rows, "mix us", *(round(card.microseconds(launch, 101), 2) for _ in range(3)), flush=True)
            return got
        finally:
            residual.free()
            for buf in b.values():
                buf.free()

    try:
        solo = [run(i, 1) for i in range(64)]
        reference = {k: np.concatenate([item[k] for item in solo]) for k in solo[0]}
        compare("state_mix", reference, expected, 64)
        for rows in (8, 9, 16, 17, 24, 32, 33, 48, 63, 64):
            batch = run(0, rows)
            separate = run(0, rows, inject=True)
            joined = run(0, rows, fused=True)
            if spoil and rows == 9:
                batch["hidden"][-1] ^= 1
            for k, values in reference.items():
                np.testing.assert_array_equal(batch[k], values[:rows * (values.size // 64)], err_msg=k)
                np.testing.assert_array_equal(joined[k], separate[k], err_msg=k)
    finally:
        for buf in weights.values():
            buf.free()


if __name__ == "__main__":
    check(*map(Path, sys.argv[1:4]), sys.argv[4:] == ["--spoil"])
