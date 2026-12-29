# SPDX-License-Identifier: Apache-2.0
"""Compare the draft INT8 cache to independent rounding and an expanded FP16 search."""
from __future__ import annotations

import argparse
import ctypes
from pathlib import Path
import sys

import numpy as np

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "kernels/test"))
from card import Card, Kind, Room
sys.path.insert(0, str(root / "crates/nano/tests"))
from proof import picked_keys


def check(card: Card, lib: Path, vectors: Path) -> None:
    attention, draft = (Kind(card, lib, kind) for kind in ("attention", "draft"))
    with np.load(vectors / "attention_index_keys.npz") as data:
        inp = {k: data[k] for k in ("input", "kv", "raw", "qw", "qb", "kw", "kb")}
    n = len(inp["input"])
    inp["places"] = np.arange(n, dtype=np.int32)[::-1].copy()
    mem = {k: Room(card, v) for k, v in inp.items()}
    mem["normalized"] = Room(card, np.full_like(inp["input"], np.nan))
    baseline = Room(card, np.zeros((16, 640), np.float16))
    compact = Room(card, np.zeros((16, 1160), np.uint8))
    try:
        attention.door("index_keys", rows=n, slots=16, **mem, cache=baseline)()
        card.wait()
        normalized = mem["normalized"].get()
        full = baseline.get()
        mem["normalized"].put(np.full_like(normalized, np.nan))
        draft.door("nano_keys", rows=n, slots=16, **mem, cache=compact)()
        card.wait()
        got = compact.get()
        np.testing.assert_array_equal(mem["normalized"].get().view(np.uint16), normalized.view(np.uint16))
        np.testing.assert_array_equal(got[:, :1024], full[:, :512].view(np.uint8))
        keys = full[:n, 512:].astype(np.float32).reshape(n, 2, 64)
        scales = np.max(np.abs(keys), axis=-1) / np.float32(127)
        assert (scales > 0).all()
        codes = np.rint(keys / scales[..., None]).astype(np.int8)
        np.testing.assert_array_equal(got[:n, 1024:1152].view(np.int8).reshape(n, 2, 64), codes)
        np.testing.assert_array_equal(got[:n, 1152:].view(np.float32), scales)
        np.testing.assert_array_equal(got[n:], 0)
        full[:n, 512:] = (codes * scales[..., None]).reshape(n, 128)
        print(f"{n} real index keys, KV, codes, scales and untouched slots exact", flush=True)
    finally:
        for room in [baseline, compact, *mem.values()]:
            room.free()

    for count, start in ((1, 1000), (4, 2046), (8, 8000), (24, 4095), (4, 120000)):
        take = np.arange(count) % n
        with np.load(vectors / "attention_sparse_mqa.npz") as data:
            params = {k: data[k][take] for k in ("q", "iq", "raw")}
        pages = (start + count + 15) // 16
        length = pages * 16
        table = np.arange(pages, dtype=np.int32)[::-1].copy()
        logical = np.arange(length) % n
        physical = logical.reshape(pages, 16)[table].ravel()
        pos = np.arange(count, dtype=np.int32) + start
        want = np.full((count, 2048), -1, np.int32)
        for i, p in enumerate(pos):
            keep = picked_keys(params["iq"][i], params["raw"][i], full[logical[:p+1], 512:])
            want[i, :len(keep)] = keep
        params.update(table=table, where_at=np.stack((np.zeros_like(pos), pos), axis=1))
        outs = dict(output=np.full_like(params["q"], np.nan), picked=np.full_like(want, -2),
                    scores=np.full(want.shape, np.nan, np.float32))
        mem = {k: Room(card, v) for k, v in (params | outs).items()}
        try:
            answers = []
            for kind, name, cache in ((attention, "sparse_mqa", full), (draft, "nano_search", got)):
                for k, v in outs.items():
                    mem[k].put(v)
                buf = Room(card, cache[physical])
                try:
                    call = kind.door(name, rows=count, heads=4, chats=1, slots=length, pages=pages, cache=buf, **mem)
                    call()
                    card.wait()
                    np.testing.assert_array_equal(buf.get(), cache[physical])
                    np.testing.assert_array_equal(mem["picked"].get(), want)
                    scores = mem["scores"].get()[pos >= 2048]
                    out = mem["output"].get()
                    assert np.isfinite(scores).all() and np.isfinite(out).all()
                    answers.append((scores.view(np.uint32), out.view(np.uint16)))
                finally:
                    buf.free()
            for a, b in zip(*answers, strict=True):
                np.testing.assert_array_equal(a, b)
            print(f"{start} prior, {count} rows, exact picks, scores and outputs vs expanded INT8", flush=True)
        finally:
            for room in mem.values():
                room.free()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("library", type=Path)
    cli.add_argument("--replay", type=Path)
    args = cli.parse_args()
    getattr(ctypes.CDLL(str(args.library / "libhoneypot_draft.so")), "draft_nano_keys")
    if args.replay:
        check(Card(0), args.library, args.replay)
