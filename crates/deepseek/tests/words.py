# SPDX-License-Identifier: Apache-2.0
"""words.py LIB: state.seed with the words' table in the host's memory, as a board has it whose experts lie there. LIB holds libhoneypot_state.so for the card.

The table is as large as the model's and holds every finite BF16 number."""
from __future__ import annotations

import ctypes as C
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "kernels/test"))
from card import Card, Kind, Room  # noqa: E402

WORDS, WIDTH = 129_280, 5120


def main() -> None:
    card = Card(0)
    print(card.name, flush=True)
    state = Kind(card, Path(sys.argv[1]), "state")
    host, device = C.c_void_p(), C.c_uint64()
    card("cuMemHostAlloc", C.byref(host), C.c_size_t(WORDS * WIDTH * 2), 2)
    card("cuMemHostGetDevicePointer_v2", C.byref(device), host, 0)
    table = np.ctypeslib.as_array((C.c_uint16 * (WORDS * WIDTH)).from_address(host.value)).reshape(WORDS, WIDTH)
    numbers = np.arange(65536, dtype=np.uint16)
    numbers = numbers[(numbers & 0x7F80) != 0x7F80]
    table[:] = np.resize(numbers, WORDS * WIDTH).reshape(WORDS, WIDTH)
    rng = np.random.default_rng(12)
    for rows in (1, 5, 6, 37, 2048):
        ids = rng.integers(0, WORDS, rows, dtype=np.int32)
        ids[-1], ids[0] = 0, WORDS - 1
        want = (table[ids].astype(np.uint32) << 16).view(np.float32)
        wide, pre, mix = (Room(card, np.full((rows, *shape), 77, np.float32)) for shape in ((4, WIDTH), (4,), (20,)))
        launch = state.door("seed", rows=rows, ids=Room(card, ids), table=device.value, wide=wide, pre=pre, mix=mix)
        launch()
        got = wide.get()
        assert all(np.array_equal(got[:, s].view(np.uint32), want.view(np.uint32)) for s in range(4)), rows
        assert np.array_equal(pre.get(), np.tile(np.float32([1, 0, 0, 0]), (rows, 1)))
        # The streams stay as they are: no gains, and one in every place of the diagonal.
        assert np.array_equal(mix.get(), np.tile(np.concatenate((np.zeros(4), np.eye(4).ravel())).astype(np.float32), (rows, 1)))
        # One other bit in the table is seen in all four streams.
        table[ids[0], 4097] ^= 0x100
        launch()
        assert (wide.get()[0, :, 4097] != want[0, 4097]).all()
        table[ids[0], 4097] ^= 0x100
        print(rows, "rows right,", f"{card.microseconds(launch, 50):.1f} us", flush=True)


if __name__ == "__main__":
    main()
