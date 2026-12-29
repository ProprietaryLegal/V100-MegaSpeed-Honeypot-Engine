# SPDX-License-Identifier: Apache-2.0
"""Send the independent draw cases to the CPU implementation. The peer is tests/draw.rs."""
import sys
from pathlib import Path

import numpy as np

wire = sys.stdout.buffer
sys.stdout = sys.stderr
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "kernels/draw"))
import check


class Buffer:
    """A region of the test Card. check.Memory releases regions in reverse."""
    def __init__(self, card, array):
        self.card = card
        self.at = card.end
        self.size = array.nbytes
        self.shape = array.shape
        self.dtype = array.dtype
        card.end += (self.size + 15) // 16 * 16
        self.put(array)

    def put(self, array):
        assert array.nbytes == self.size
        wire.write(f"put {self.at} {self.size}\n".encode())
        wire.write(array.tobytes())

    def get(self):
        wire.write(f"get {self.at} {self.size}\n".encode())
        wire.flush()
        data = sys.stdin.buffer.read(self.size)
        return np.frombuffer(data, self.dtype).reshape(self.shape)

    def free(self):
        self.card.end = self.at


class Paper:
    end = 0

    @property
    def card(self):
        return self

    def wait(self):
        wire.flush()

    def door(self, name, **fields):
        def command():
            args = [f"{k}={v.at if isinstance(v, Buffer) else v}" for k, v in fields.items()]
            wire.write((" ".join([name, *args]) + "\n").encode())
        return command


check.Room = Buffer
check.verify()
check.probe(Paper())
check.cases(Paper(), options=True, quick=False)
wire.write(b"end\n")
wire.flush()
