# SPDX-License-Identifier: Apache-2.0
"""Check a panel pack against the one-card 1CW and its load-time CUDA packers.

Run with one visible card. Only one projection lives on the card at a time.
"""
import argparse
import ctypes as C
import json
from pathlib import Path
import struct
import sys
from typing import Iterator

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "kernels/test"))
from card import Card, Room
from older import Older


class Image:
    def __init__(self, path: Path, ref: bool):
        self.path = path
        with path.open("rb") as f:
            if ref:
                prefix = f.read(80)
                assert prefix[:8] == b"1CW00001"
                at, size, self.base = struct.unpack_from("<QQQ", prefix, 16)
                f.seek(at)
            else:
                prefix = f.read(24)
                assert prefix[:8] == b"HONEYPK\0"
                size = struct.unpack_from("<I", prefix, 12)[0]
                self.base = (size + 24 + 2097151) // 2097152 * 2097152
            self.head = json.loads(f.read(size))
        self.items = {w["name"]: w for w in self.head["tensors"]}
        self.size = "nbytes" if ref else "bytes"

    def data(self, key: str) -> np.ndarray:
        t = self.items[key]
        return np.memmap(self.path, np.uint8, "r", self.base + t["offset"], (t[self.size],))

    def half(self, key: str) -> np.ndarray:
        t = self.items[key]
        assert t["dtype"] == "fp16", key
        return self.data(key).view(np.float16).reshape(t["shape"])


def compare(name: str, got: np.ndarray, want: np.ndarray) -> None:
    want = np.ascontiguousarray(want).view(np.uint8).reshape(-1)
    if len(got) != len(want):
        raise ValueError(f"{name}: got {len(got)} bytes, expected {len(want)}")
    for start in range(0, len(got), 4 << 20):
        piece = slice(start, start + (4 << 20))
        diff = got[piece] != want[piece]
        if diff.any():
            i = start + int(diff.argmax())
            raise ValueError(f"{name}: byte {i}, got {got[i]}, expected {want[i]}")


class Reference:
    def __init__(self, folder: Path):
        self.card = Card(0)
        self.older = Older(folder)

    def run(self, op: str, inputs: list[np.ndarray], sizes: tuple[int, ...]) -> list[np.ndarray]:
        src = [Room(self.card, x) for x in inputs]
        out = [Room(self.card, np.full(n, 0xa5, np.uint8)) for n in sizes]
        try:
            args = [C.c_void_p(t.at) for t in src]
            a, b = (C.c_void_p(t.at) for t in out)
            if op == "m8":
                rc = self.older.fn("hc_pack_m8_weights")(args[0], args[2] if len(args) == 3 else None,
                                                         a, args[1], b, None)
            elif op == "qpn8":
                width = inputs[0].shape[1]
                assert all(t.ndim == 2 and t.shape[1] == width for t in inputs)
                n = len(args)
                ptrs = (C.c_void_p * n)(*args)
                counts = (C.c_int32 * n)(*(len(t) for t in inputs))
                rc = self.older.fn("int8_qpn8_quant_pack_fp16")(ptrs, counts, n, a, b, width, None)
            else:
                assert op == "qpn4" and len(args) == 1
                rc = self.older.fn("int4_qpn4_quant_pack_fp16")(args[0], a, b, *inputs[0].shape, None)
            if rc:
                raise RuntimeError(f"{op} returned {rc}")
            self.card("cuCtxSynchronize")
            return [x.get() for x in out]
        finally:
            for x in src + out:
                x.free()

    def quant(self, bits: int, matrices: list[np.ndarray]) -> np.ndarray:
        values = sum(x.size for x in matrices)
        codes = values * bits // 8
        scales = values // (128 if bits == 8 else 64) * 2
        return np.concatenate(self.run(f"qpn{bits}", matrices, (codes, scales)))


def checks(ref: Image, h: Image, gpu: Reference) -> Iterator[tuple[str, np.ndarray]]:
    rank, count = h.head["rank"], h.head["cards"]

    def local(mat: np.ndarray) -> np.ndarray:
        return np.split(mat, count)[rank]

    def mix(prefix: str, inject: bool) -> Iterator[tuple[str, np.ndarray]]:
        inputs = [ref.half(prefix + ".input_mix_weight_" + key + ".weight") for key in ("down", "up")]
        if inject:
            inputs.append(ref.half(prefix + ".block_inject_weight.weight"))
        down, up = gpu.run("m8", inputs, ((32 + int(inject)) * 131072, 4194304))
        yield prefix + ".down.m8", down
        yield prefix + ".up.m8", up

    for i in range(40):
        layer = f"layers.{i}."
        delta = i % 4 != 3
        prefix = layer + ("linear_attn." if delta else "self_attn.")
        parts = ["in_proj_qkv", "in_proj_z"] if delta else [
            "q_proj", "k_proj", "v_proj", "q_gate_proj", "indexer.index_qk_proj"]
        yield prefix + "in_proj.qpn8", gpu.quant(8, [ref.half(prefix + p + ".weight") for p in parts])
        out = prefix + ("out_proj" if delta else "o_proj")
        yield out + ".qpn8", gpu.quant(8, [ref.half(out + ".weight")])
        for key in ("attn", "mlp"):
            yield from mix(layer + key + "_hyper_connection", True)
    yield from mix("hyper_connection_mixer", False)
    yield "lm_head.qpn4", gpu.quant(4, [local(ref.half("lm_head.weight"))])
    if h.head["drafter"] is not None:
        yield "dflash2.fc.qpn8", gpu.quant(8, [ref.half("dflash2.fc.weight")])
        for i in range(5):
            pre = f"dflash2.layers.{i}."
            for key in ["attention_conv.kernel_projection", "mlp_conv.kernel_projection",
                        "self_attn.k_proj", "self_attn.v_proj", "self_attn.q_proj",
                        "self_attn.o_proj", "mlp.down_proj"]:
                src = ref.half(pre + key + ".weight")
                if key in ("self_attn.q_proj", "self_attn.o_proj", "mlp.down_proj"):
                    src = local(src)
                yield pre + key + ".qpn8", gpu.quant(8, [src])
            for key, src in zip(["gate", "up"], np.split(ref.half(pre + "mlp.gate_up_proj.weight"), 2)):
                yield pre + "mlp." + key + "_proj.qpn8", gpu.quant(8, [local(src)])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("library", type=Path, help="folder with the older build's library")
    args = parser.parse_args()
    h, ref = Image(args.image, False), Image(args.reference, True)
    first = "layers.0.linear_attn.in_proj.qpn8"
    if first not in h.items:
        raise ValueError(f"missing {first}")
    damaged = h.data(first)[:512].copy()
    damaged[256] ^= 1
    try:
        compare(first, damaged, h.data(first)[:512])
    except ValueError as e:
        if "byte 256," not in str(e):
            raise
        print("caught changed panel byte 256", flush=True)
    else:
        raise AssertionError("missed a changed code")
    remaining = {name for name, w in h.items.items() if w["layout"] == "native"}
    n = len(remaining)
    for name, value in checks(ref, h, Reference(args.library)):
        remaining.remove(name)
        compare(name, h.data(name), value)
    if remaining:
        raise ValueError(f"unverified planes {remaining}")
    exact = 0
    for name, w in h.items.items():
        if w["layout"] != "fp16":
            continue
        if name.endswith(("A_log", "dt_bias")):
            src = ref.data(name).view(np.float32).astype(np.float16)
        elif name.startswith("layers.") and name.endswith(".self_attn.q_proj.weight"):
            queries = ref.half(name).reshape(16, 256, 2048)
            gates = ref.half(name.replace(".q_proj.", ".q_gate_proj.")).reshape(16, 256, 2048)
            src = np.stack((queries, gates), axis=1)
        elif name.endswith(("shared_expert.gate_proj.weight", "shared_expert.up_proj.weight")):
            gate = name.endswith(".gate_proj.weight")
            src = np.split(ref.half(name.rsplit(".", 2)[0] + ".gate_up_proj.weight"), 2)[int(not gate)]
        else:
            src = ref.half(name)
            if name == "lm_head.weight" or name.endswith("_codebook"):
                src = np.split(src, h.head["cards"])[h.head["rank"]]
        compare(name, h.data(name), src)
        exact += 1
    print(f"verified {n} packed and {exact} FP16 planes on rank {h.head['rank']}")


if __name__ == "__main__":
    main()
