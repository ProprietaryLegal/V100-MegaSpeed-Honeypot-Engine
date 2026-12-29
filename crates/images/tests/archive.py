# SPDX-License-Identifier: Apache-2.0
"""Find each independently computed Meta patch digest in the actual restart index."""
from pathlib import Path
import struct
import sys


def field(f):
    crc, length, body_crc = struct.unpack("<III", f.read(12))
    assert 0 < length <= 64 << 20
    data = f.read(length)
    assert len(data) == length
    return data


def check(index, ids):
    assert len(ids) == 96
    for i, n in enumerate([24, 48, 35]):
        digest = ids[32*i:32*i+32]
        expected = b"".join(struct.pack("<I", 2**31 + cell) + digest for cell in range(n))
        assert expected in index, (i, n, digest.hex())
        print(n, "saved cells with digest", digest.hex())


if __name__ == "__main__":
    with (Path(sys.argv[1]) / "honeypot.pages").open("rb") as f:
        assert f.read(8) == b"HPKV0001"
        field(f)
        index = field(f)
    ids = (Path(sys.argv[2]) / "mixed/ids").read_bytes()
    check(index, ids)
    try:
        check(index, bytes([ids[0] ^ 1]) + ids[1:])
    except AssertionError:
        print("caught a changed photograph digest")
    else:
        raise AssertionError("accepted a changed digest")
