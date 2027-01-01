# SPDX-License-Identifier: Apache-2.0
"""Standalone check for links_shuttle on both 8-card (0..3 <-> 4..7) and 12-card (0..3 <-> 8..11)."""
import ctypes as C
from pathlib import Path
import sys
import numpy as np

# Allow importing `card` from `kernels/test` or `kernels/links`.
root = Path(__file__).resolve().parent.parent
for extra in (root / "test", root / "links", root.parent / "crates" / "deepseek" / "tests"):
    if extra.is_dir() and str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from card import Card, Kind, Room  # noqa: E402

card = Card(0)
links = Kind(card, Path(sys.argv[1]), "links")
assert "links_shuttle" in links.forms, "no checked X-P rail"
rng = np.random.default_rng(20261231)

for xor_mask in (4, 8):
    for lane in (0, 3):
        x_rank = lane
        p_rank = lane ^ xor_mask
        for size, damage in [
            (16, None),
            (3666432, None),
            (4460280, None),
            (10475520, None),
            (793848, "byte"),
            (728376, "layer"),
            (728376, "origin"),
            (3407872, "generation"),
        ]:
            data = rng.integers(0, 256, size=size, dtype=np.uint8)
            source = Room(card, data)
            dest = Room(card, np.zeros_like(data))
            host, there = C.c_void_p(), C.c_uint64()
            card("cuMemHostAlloc", C.byref(host), C.c_size_t(64 + size), 2)
            card("cuMemHostGetDevicePointer_v2", C.byref(there), host, 0)
            wire = np.ctypeslib.as_array((C.c_uint8 * (64 + size)).from_address(host.value))
            wire.fill(0)
            flags = Room(card, np.zeros(4, np.uint32))
            meta = Room(card, np.array([1, 4092, 3, 7, 9, 0, 1, 4092], np.uint32))
            sums = Room(card, np.zeros(3000, np.uint32))
            for returning in (False, True):
                for send in (True, False):
                    if not send:
                        if damage == "byte":
                            wire[-1] ^= 1
                        elif damage == "generation":
                            meta.put(np.array([1, 4092, 3, 8, 9, 0, 1, 4092], np.uint32))
                    if send != returning:
                        my_rank, my_peer = x_rank, p_rank
                    else:
                        my_rank, my_peer = p_rank, x_rank
                    if not send and damage == "origin":
                        # Spoof wrong partner board (e.g. expect 12-card peer when 8-card sent).
                        my_peer = my_peer ^ 12
                    links.door(
                        "shuttle",
                        send=send,
                        rank=my_rank,
                        peer=my_peer,
                        tag=3 if not send and damage == "layer" else 2,
                        length=size,
                        meta=meta,
                        status=flags,
                        checks=sums,
                        rail=there.value,
                        input=source if send else None,
                        output=None if send else dest,
                    )()
                    card.wait()
                    if send:
                        assert wire[0] == 1 and np.array_equal(wire[64:], data)
                if damage:
                    want = 258 if damage == "byte" else 257
                    assert flags.get()[0] == want and wire[0] == 2, f"xor={xor_mask} {damage}: flags={flags.get()} wire0={wire[0]}"
                    break
                assert not flags.get().any() and wire[0] == 0
                assert np.array_equal(dest.get(), data)
            for block in [source, dest, flags, meta, sums]:
                block.get()
                block.free()
            card("cuMemFreeHost", host)
    print(f"xor={xor_mask} (lanes 0, 3) all cases ok")
