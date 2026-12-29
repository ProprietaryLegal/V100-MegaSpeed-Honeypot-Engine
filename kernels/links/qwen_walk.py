# SPDX-License-Identifier: Apache-2.0
"""Check a walk against the tested doors, including replay and a late writer.

nvcc -x cu -std=c++20 -O3 -arch=sm_70 --cubin -Wno-deprecated-gpu-targets \
  -Xptxas=-warn-lmem-usage,-Werror kernels/links/qwen_trial.cuh -o qwen_walk.cubin
python3 kernels/links/qwen_walk.py LIB QWEN_TEST_ROOT CARDS qwen_walk.cubin
Use -arch=compute_70 --ptx for the 3090.
"""
from __future__ import annotations

import ctypes as C
import json
from pathlib import Path
import struct
import sys
import time

import numpy as np
from qwen_check import matrix, read_weights
from qwen_peers import Peer
from doors import Kind, Room


class Writer(Peer):
    def load(self, module: Path, image: Path, lib: Path) -> None:
        self.select()
        self.experts = Kind(self.card, lib, "experts")
        self.pin = Room(self.card, matrix(image, "layers.1.linear_attn.in_proj_qkv.weight", (12352, 2048)))
        self.module, self.kernel = C.c_void_p(), C.c_void_p()
        self.card("cuModuleLoad", C.byref(self.module), bytes(module))
        self.card("cuModuleGetFunction", C.byref(self.kernel), self.module, b"pair" if self.count == 2 else b"board")

    def plan(self, n: int, shared: dict[str, np.ndarray]) -> None:
        self.select()
        b = self.buffers
        b["projected"] = Room(self.card, np.empty((n, 12352 // self.count), np.float16))
        b.update({k: Room(self.card, v) for k, v in shared.items()})
        self.outputs = ("wide", "hidden", "gains", "projected", "middle", "gain", "scores", "weights", "perm", "ids", "offsets")
        self.steps = []
        records = np.zeros((6, 192), np.uint8)
        need = 0

        def add(abi: Kind, name: str, kind: int, blocks: int, shares: int, **fields: object) -> None:
            nonlocal need
            if kind not in (64, 65, 66, 67, 68):
                raise ValueError(f"unknown Qwen trial step {kind}")
            form = abi.forms[f"{abi.name}_{name}"]
            payload = form(**{k: v.at if isinstance(v, Room) else v for k, v in fields.items()})
            row = records[len(self.steps)]
            struct.pack_into("<8i", row, 0, kind, 0, blocks, n, need, 0, 0, 0)
            row[32:32+C.sizeof(form)] = np.frombuffer(bytes(payload), np.uint8)
            self.steps.append(abi.door(name, **fields))
            need += shares

        def mix() -> None:
            add(self.state, "qwen_mix", 65, 160, 288 + 9*n, **self.fields, rows=n, **self.weights,
                **{k: b[k] for k in ("wide", "gains", "hidden", "scratch")})

        panels = 128 if self.count == 4 else 64
        add(self.links, "qwen_out", 64, panels, panels, **self.fields, rows=n, input=b["input"], matrix=self.matrix)
        mix()
        add(self.state, "delta_project", 66, 160, 160, rank=self.rank, cards=self.count,
            rows=n, hidden=b["hidden"], matrix=self.pin, projected=b["projected"])
        blocks = (64 if n > 4 else 32) + 64 // self.count + 1
        add(self.experts, "qwen_route", 68, blocks, blocks+n, rows=n, rank=self.rank, cards=self.count,
            hidden=b["hidden"], **{k: b[k] for k in shared if k not in ("down", "routed")})
        add(self.experts, "qwen_send", 67, 32, 32, **self.fields, rows=n,
            **{k: b[k] for k in ("middle", "gain", "routed", "down")})
        mix()
        b["steps"] = Room(self.card, records)
        b["counts"] = Room(self.card, np.zeros(256, np.uint32))

    def launch(self, walk: bool, wide: np.ndarray, gains: np.ndarray) -> None:
        self.select()
        b = self.buffers
        b["wide"].put(wide)
        b["gains"].put(gains)
        if not walk:
            for step in self.steps:
                step()
            return
        for k in self.outputs:
            if k not in ("wide", "gains"):
                invalid = -1 if b[k].kind == np.int32 else np.nan
                b[k].put(np.full(b[k].shape, invalid, b[k].kind))
        values = [C.c_uint64(b["steps"].at), C.c_uint64(b["counts"].at), C.c_int(len(self.steps))]
        args = (C.c_void_p * 3)(*[C.addressof(i) for i in values])
        self.card("cuLaunchCooperativeKernel", self.kernel, 160, 1, 1, 256, 1, 1, 0, self.card.queue, args)

    def get(self) -> list[np.ndarray]:
        self.select()
        self.card.wait()
        assert not self.box.get().view(np.uint32)[0]
        assert not np.any(self.buffers["counts"].get())
        return [self.buffers[k].get() for k in self.outputs]


def check(lib: Path, data: Path, count: int, module: Path) -> None:
    assert count in (2, 4)
    capture, image = data / "capture", data / "cut/rank0.hpk"
    peers = [Writer(i, count, lib, image, capture) for i in range(count)]
    for p in peers:
        p.connect(peers)
        p.load(module, image, lib)

    def read(file: str, kind: type) -> np.ndarray:
        return np.fromfile(capture / file, kind).reshape(8, -1)

    x = read("state_delta.output.out", np.float16)
    wide = read("state_inject.wide.in", np.float32)
    gains = read("state_inject.gains.in", np.float32)
    weights = read_weights(image, json.loads((capture / "experts_shared.json").read_text()))
    weights.update(read_weights(image, json.loads((capture / "experts_route.json").read_text())))
    routed = read("experts_shared.routed.in", np.float32) / count
    for n in (1, 2, 4, 7, 8):
        for p in peers:
            p.prepare(x[:n], wide[:n], gains[:n])
            local = {k: np.split(v, count)[p.rank] if k in ("gate", "up") else v for k, v in weights.items()}
            p.plan(n, dict(**local, routed=routed[:n], gain=np.empty(n, np.float32), middle=np.empty((n, 512 // count), np.float16),
                           scores=np.empty((n, 256), np.float32), weights=np.empty(8*n, np.float32),
                           ids=np.empty(8*n, np.int32), perm=np.empty(8*n, np.int32), offsets=np.empty(8*n+1, np.int32)))
        for p in peers:
            p.launch(False, wide[:n], gains[:n])
        expected = [p.get() for p in peers]
        assert all(np.isfinite(v).all() for row in expected for v in row)
        for late in (False, True):
            for p in peers:
                if late and p is peers[-1]:
                    time.sleep(.01)
                p.launch(True, wide[:n], gains[:n])
            for p in peers:
                for got, want in zip(p.get(), expected[p.rank], strict=True):
                    np.testing.assert_array_equal(got.view(np.uint8), want.view(np.uint8))
        for p in peers:
            p.select()
            for buf in p.buffers.values():
                buf.get()
                buf.free()
        print(count, "cards,", n, "rows, six steps, replay and late writer exact, counts reset", flush=True)


if __name__ == "__main__":
    lib = Path(sys.argv[1])
    check(lib, Path(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4]))
