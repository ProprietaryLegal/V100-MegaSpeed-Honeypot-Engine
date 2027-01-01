# SPDX-License-Identifier: Apache-2.0
"""paired_packets.py LIBS PACK. Check a returned window, a key update and lane order on one card."""
import ctypes as C
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "kernels/test"))
from card import Card, Kind, Room

card = Card(0)
links = Kind(card, Path(sys.argv[1]), "links")
reply = 256 * 512 * 2
choices = 4092 * 2048
keys = (32736 // 2) * 356
# The transfer treats each payload as bytes. Use bytes of the served rank.
sample = np.fromfile(Path(sys.argv[2]) / "rank0.hpk", np.uint8, choices, offset=1 << 20)
assert sample.size == choices and sample.any()


def check(from_p: bool, size: int, tag: int, damage: str | None) -> None:
    source = Room(card, sample[:size])
    dest = Room(card, np.zeros(size, np.uint8))
    host, address = C.c_void_p(), C.c_uint64()
    card("cuMemHostAlloc", C.byref(host), C.c_size_t(64 + size), 2)
    card("cuMemHostGetDevicePointer_v2", C.byref(address), host, 0)
    wire = np.ctypeslib.as_array((C.c_uint8 * (64 + size)).from_address(host.value))
    wire.fill(0)
    flags = Room(card, np.zeros(4, np.uint32))
    meta = Room(card, np.array([1, 4092, 3, 7, 9, 0, 1, 4092], np.uint32))
    sums = Room(card, np.zeros(3000, np.uint32))
    for send in (True, False):
        peer = 8 if send != from_p else 0
        if not send:
            assert wire[0] == 1 and np.array_equal(wire[64:], sample[:size])
            if damage == "row":
                wire[64 + 255 * 1024] ^= 1
            if damage == "key":
                wire[64 + size - keys + 1023 * 356] ^= 1
            if damage == "group":
                meta.put(np.array([1, 8184, 3, 7, 9, 0, 1, 4092], np.uint32))
            if damage == "order":
                # One lane expects the next layer of this same group.
                tag += 1
            if damage == "lane":
                peer += 1
        links.door("shuttle", send=send, peer=peer, tag=tag, length=size, meta=meta,
                   status=flags, checks=sums, rail=address.value,
                   input=source if send else None, output=None if send else dest)()
        card.wait()
    code = int(flags.get()[0])
    expected = {None: 0, "row": 258, "key": 258, "order": 257, "group": 257, "lane": 257}[damage]
    assert code == expected and wire[0] == (2 if damage else 0), (damage, code, wire[0])
    if not damage:
        assert np.array_equal(dest.get(), sample[:size])
    for block in [source, dest, flags, meta, sums]:
        block.get()
        block.free()
    card("cuMemFreeHost", host)
    print(size, damage or "intact", "status", code, flush=True)


# P returns layer 9's window and layer 14's newly compressed keys.
for fault in ("row", "order", "group", "lane", None):
    check(True, reply, 73, fault)
for fault in ("key", None):
    check(True, keys, 85, fault)
# X sends layer 8's choices for two consecutive pieces.
check(False, choices, 1, None)
check(False, choices, 2, None)
