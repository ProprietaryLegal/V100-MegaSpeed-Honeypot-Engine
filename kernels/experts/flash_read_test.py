# SPDX-License-Identifier: Apache-2.0
"""flash_read_test.py OURS NATIVE_SO layer5.npz [--times] [--spoil].

Repeat the six rows and their routes captured by test/six_inputs.py, including
the partial tile on either side of the native change of geometry. These times
apply to those routes only. The installed library shifts scales per expert.
"""
import ctypes as C
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "test"))
from six import Bank, Card, Kind, Room, good, laps, same  # noqa: E402


class Native(C.Structure):
    _fields_ = [(k, C.c_void_p * 2) for k in ("codes", "scales", "globals")] + [("slot", C.c_void_p), ("count", C.c_int)]


def main() -> None:
    card = Card(0)
    print(card.name)
    ours = Kind(card, Path(sys.argv[1]), "experts")
    old = C.CDLL(sys.argv[2])
    old.v41_native_prompt_side.restype = C.c_size_t
    old.v41_native_prompt_rows.argtypes = [C.c_void_p, C.POINTER(Native)] + [C.c_void_p] * 4 + [C.c_int]
    data = dict(np.load(sys.argv[3]))
    bank = Bank(card, data)
    slot = Room(card, np.arange(384, dtype=np.int32))
    native = Native(*[(C.c_void_p * 2)(*(bank.old[p][j].at for p in ("up", "down"))) for j in range(3)], slot.at, 384)
    for rows in (7, 31, 64, 1535, 1536, 4092):
        x = Room(card, np.resize(data["hidden"], (rows, 5120)))
        ids = Room(card, np.resize(data["ids"], (rows, 6)).astype(np.int32))
        side = Room(card, np.zeros(old.v41_native_prompt_side(rows), np.uint8))
        expected, got = (Room(card, np.full((rows * 6, 5120), v, np.float16)) for v in (77, -77))
        plan = Room(card, np.empty(18448, np.uint8))
        order = Room(card, np.empty(rows * 6, np.uint16))
        mid, fault = Room(card, np.empty((rows * 6, 576), np.float16)), Room(card, np.zeros(1, np.uint32))

        def stock() -> None:
            good(old.v41_native_prompt_rows(card.queue, C.byref(native), x.at, ids.at, side.at, expected.at, rows))

        stock()
        card.wait()
        want = expected.get()
        assert np.isfinite(want).all() and np.ptp(want) > 0.01
        new = ours.door("flash_read", status=fault, rows=rows, hidden=x, ids=ids, gate=bank.new["up"][0], gate_scale=bank.new["up"][1],
                        down=bank.new["down"][0], down_scale=bank.new["down"][1], plan=plan, order=order, mid=mid, output=got)
        new()
        card.wait()
        result = got.get()
        if "--spoil" in sys.argv:
            result.view(np.uint16)[-1, -1] ^= 1
        same(f"routes {rows}", result, want)
        for buf in (plan, order, mid, side):
            buf.get()
        print(f"{rows} rows: {result.nbytes} bytes equal")
        if "--times" in sys.argv and rows in (7, 1535, 4092):
            assert "V100" in card.name
            laps(card, f"experts {rows}", stock, new, 4 if rows >= 1535 else 20)
        for buf in (x, ids, side, expected, got, plan, order, mid):
            buf.free()


if __name__ == "__main__":
    main()
