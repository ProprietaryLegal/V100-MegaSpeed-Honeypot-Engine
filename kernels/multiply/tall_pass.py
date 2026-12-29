# SPDX-License-Identifier: Apache-2.0
"""Check the row count seen by a peer, including a stale pre-8192 message."""
import argparse
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "test"))
from beside import Rooms
from card import Card, Kind

WIDTH = 6656


def check(card: Card, links: Kind, rows: int, key: int, fault: int) -> None:
    # Replay rank one's two messages into rank zero's box. With both stamps
    # current, a refusal has to be about the shape, not a missing rank.
    header = np.zeros(256 + 2 * 16, np.uint8)
    for bank, generation, phase in [(1, 1, 3), (0, 2, 4)]:
        index = 4 * bank + 1
        struct.pack_into("<Q", header, 16 + 8 * index, generation)
        struct.pack_into("<4I", header, 80 + 16 * index, key, phase, 0, 16)
    with Rooms(card) as room:
        here, there = room(header), room(np.zeros_like(header))
        local = room(np.ones((rows, WIDTH), np.float16))
        sent = room(np.zeros((rows, WIDTH), np.float16))
        links.door("spread", rank=0, cards=2, stride=16, box0=here, box1=there, box2=None, box3=None,
                   rows=rows, first=0, local=local, peer0=sent, peer1=None, peer2=None)()
        card.wait()
        result, _, count = struct.unpack_from("<IIQ", here.get())
        assert (result, count) == (fault, 0 if fault else 2), (rows, hex(key), result, count)
        expected = (np.arange(rows) // 128 % 2 == 0) & (fault == 0)
        np.testing.assert_array_equal(sent.get(), np.broadcast_to(expected[:, None], (rows, WIDTH)))
        print(rows, hex(key), "fault", result, "publications", count, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    gpu = Card(0)
    library = Kind(gpu, folder, "links")
    check(gpu, library, 4096, 0x0FFF1A00, 0)
    check(gpu, library, 8192, 0x1FFF1A00, 9)  # former encoder spilled into the job
    check(gpu, library, 8192, 0x0FFF1A00, 9)  # preceding 4096-row pass
    check(gpu, library, 8192, 0x8FFF1A00, 0)
