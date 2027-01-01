# SPDX-License-Identifier: Apache-2.0
"""Run both directions through real mapped memory. Only values are spoiled."""
import ctypes as C
from pathlib import Path
import sys
import numpy as np
from card import Card, Kind, Room

card = Card(0)
links = Kind(card, Path(sys.argv[1]), "links")
assert "links_shuttle" in links.forms, "no checked X-P rail"
sample = np.load(Path(sys.argv[2]) / "input.npz")["query"].view(np.uint8)
for size, damage in [(16, None), (3666432, None), (4460280, None), (10475520, None),
                     (793848, "byte"), (728376, "layer"), (3407872, "generation")]:
    data = np.resize(sample, size)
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
                if damage == "generation":
                    meta.put(np.array([1, 4092, 3, 8, 9, 0, 1, 4092], np.uint32))
            peer = 8 if send != returning else 0
            links.door("shuttle", send=send, rank=peer ^ 8, peer=peer,
                       tag=3 if not send and damage == "layer" else 2,
                       length=size, meta=meta, status=flags, checks=sums, rail=there.value,
                       input=source if send else None, output=None if send else dest)()
            card.wait()
            if send:
                assert wire[0] == 1 and np.array_equal(wire[64:], data)
        if damage:
            assert flags.get()[0] == (258 if damage == "byte" else 257) and wire[0] == 2
            break
        assert not flags.get().any() and wire[0] == 0
        assert np.array_equal(dest.get(), data)
    for block in [source, dest, flags, meta, sums]:
        block.get()
        block.free()
    card("cuMemFreeHost", host)
    print(size, damage, "ok")
