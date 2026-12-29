# SPDX-License-Identifier: Apache-2.0
"""Qwen4 real four-layer captures. qwen_check.py LIB QWEN_TEST_ROOT"""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "crates/qwen4/tests"))
from doors import Card, Kind, Room, TYPES, compare, sparse


def read_weights(image: Path, meta: dict) -> dict[str, np.ndarray]:
    return {k: np.fromfile(image, np.float16, n // 2, offset=at) for k, (at, n) in meta["weights"].items()}


def matrix(image: Path, key: str, shape: tuple[int, int]) -> np.ndarray:
    with image.open("rb") as file:
        size, = struct.unpack_from("<I", file.read(24), 12)
        head = json.loads(file.read(size))
    base = (24 + size + 2097151) // 2097152 * 2097152
    t, = [t for t in head["tensors"] if t["name"] == key]
    return np.fromfile(image, np.float16, shape[0] * shape[1], offset=base + t["offset"]).reshape(shape)


def columns(indexed: bool, rank: int, count: int) -> np.ndarray:
    if indexed:
        q, k, v, ix = np.split(np.arange(9856), (8192, 8704, 9216))
        kv = rank // (count // 2)
        return np.concatenate((np.split(q, count)[rank], np.split(k, 2)[kv], np.split(v, 2)[kv], ix))
    parts = np.split(np.arange(12352), (2048, 4096, 8192, 12288, 12320))
    return np.concatenate([np.split(p, count)[rank] for p in parts])


def sparse_heads(card: Card, api: Kind, args: dict, inputs: dict, expected: dict, count: int) -> None:
    # Reuse the CPU sparse reference and its reversed, read-only pages.
    # Assemble only the result on the host. Every rank must pick exactly
    # the same groups, including the ties across the cutoff.
    keys = ("table", "first", "places", "keys", "values", "index", "qnorm", "iqnorm", "chosen")
    full = {k: Room(card, inputs[k]) for k in keys}

    def run() -> dict[str, np.ndarray]:
        data = inputs | {k: buf.get() for k, buf in full.items()}
        output = []
        for rank in range(count):
            local = data.copy()
            for name in ("keys", "values"):
                page = data[name].view(np.float16).reshape(-1, 512)
                local[name] = np.split(page, 2, axis=1)[rank // (count // 2)]
            projection = inputs["projected"].view(np.float16).reshape(8, 9856)
            local["projected"] = projection[:, columns(True, rank, count)]
            local["output"] = np.empty((8, 4096 // count), np.float16)
            work = {k: Room(card, np.ascontiguousarray(x)) for k, x in local.items()}
            try:
                api.door("indexed_part", cards=count, keep=8, **args, **work)()
                card.wait()
                chosen = work["chosen"].get()
                if rank == 0:
                    full["chosen"].put(chosen)
                else:
                    np.testing.assert_array_equal(chosen, full["chosen"].get())
                output.append(work["output"].get())
            finally:
                for buf in work.values():
                    buf.free()
        return {"output": np.concatenate(output, axis=1).ravel()}

    try:
        sparse(run, full, inputs, expected)
    finally:
        for buf in full.values():
            buf.free()


def heads(card: Card, lib: Path, path: Path, image: Path, indexed: bool) -> None:
    op = "attention_indexed" if indexed else "state_delta"
    kind, door = op.split("_")
    api = Kind(card, lib, kind)
    meta = json.loads((path / (op + ".json")).read_text())
    args = meta["args"]
    rows = args["rows"]
    name = "layers.3.self_attn.q_proj.weight" if indexed else "layers.1.linear_attn.in_proj_qkv.weight"
    w = matrix(image, name, (9856 if indexed else 12352, 2048))
    hidden = np.fromfile(path / "multiply_half_rows.input.in", np.float16).reshape(rows, 2048)
    product = hidden.astype(np.float32) @ w.astype(np.float32).T
    inputs = read_weights(image, meta)
    for k, (mode, size) in meta["buffers"].items():
        inputs[k] = np.fromfile(path / f"{op}.{k}.in", np.uint8) if mode in ("in", "inout") else np.zeros(size, np.uint8)
    expected = {k: np.fromfile(path / f"{op}.{k}.out", TYPES[t]) for k, t in meta["results"].items()}

    for count in (2, 4):
        if indexed and rows == 8:
            sparse_heads(card, api, args, inputs, expected, count)
        for rank in range(count):
            ids = columns(indexed, rank, count)
            def cut(k: str, data: np.ndarray) -> np.ndarray:
                if k == "projected":
                    return data.view(np.float16).reshape(rows, -1)[:, ids]
                if k in ("keys", "values"):
                    return np.split(data.view(np.float16).reshape(-1, 512), 2, axis=1)[rank // (count // 2)]
                if not indexed and k in ("past", "history"):
                    return data.view(np.float16).reshape(-1, 8192)[:, ids[:8192 // count]]
                if k == "output" or (not indexed and k in ("decay", "bias", "before", "matrices", "scratch")):
                    width = {"output": 4096, "decay": 32, "bias": 32, "before": 524288, "matrices": 524288, "scratch": 8192}[k]
                    dtype = np.float32 if k in ("before", "matrices", "scratch") else np.float16
                    return np.split(data.view(dtype).reshape(-1, width), count, axis=1)[rank]
                return data

            places = {k: Room(card, np.ascontiguousarray(cut(k, v))) for k, v in inputs.items()}
            weights, left = Room(card, w), Room(card, hidden)
            try:
                api.door(door + "_project", cards=count, rank=rank, rows=rows, hidden=left, matrix=weights, projected=places["projected"])()
                card.wait()
                got = places["projected"].get()
                compare(op, {"projected": got.ravel()}, {"projected": product[:, ids].astype(np.float16).ravel()}, rows)
                places["projected"].put(cut("projected", inputs["projected"]))
                params = dict(args, cards=count, keep=rows if rows <= 8 else 1)
                if not indexed:
                    params["rank"] = rank
                api.door(door + "_part", **params, **places)()
                card.wait()
                want = {k: cut(k, v).ravel() for k, v in expected.items()}
                compare(op, {k: places[k].get().ravel() for k in want}, want, rows)
                for p in places.values():
                    p.get()
                # A long pass has storage for just one snapshot. Compare
                # its first row to the short kernel, including every bit.
                whole = places["output"].get().reshape(rows, -1).view(np.uint8)
                for n in ((1, 3, 5) if rows == 8 else (1, 9, 64)):
                    for name, buf in places.items():
                        buf.put(cut(name, inputs[name]))
                    small = params | dict(rows=n, keep=n if n <= 8 else 1)
                    api.door(door + "_part", **small, **places)()
                    card.wait()
                    got = places["output"].get().reshape(rows, -1).view(np.uint8)
                    np.testing.assert_array_equal(got[:n], whole[:n], err_msg=f"{op} {rank}/{count} {n} vs {rows}")
            finally:
                for p in [weights, left, *places.values()]:
                    p.free()
    print(op, rows, "all 2 and 4 rank slices passed", flush=True)


if __name__ == "__main__":
    folder, data = map(Path, sys.argv[1:3])
    device = Card(0)
    for capture in ("capture", "capture-129"):
        for is_indexed in (False, True):
            heads(device, folder, data / capture, data / "cut/rank0.hpk", is_indexed)
