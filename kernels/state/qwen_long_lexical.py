# SPDX-License-Identifier: Apache-2.0
"""Replay the full lexical pass and the distributed one on captured Qwen4 inputs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "links"))
from qwen_long_check import Rank, launch, read_weights
from doors import Room


def check(lib: Path, root: Path, count: int, spoil: bool) -> None:
    cap = root / "capture-129"
    image = root / "cut/rank0.hpk"
    meta = json.loads((cap / "state_lexical.json").read_bytes())
    weights = read_weights(image, meta)
    past = np.fromfile(cap / "state_lexical.past.in", np.float16)
    features = np.fromfile(cap / "state_lexical.features.in", np.uint8).reshape(-1, 2048)
    inputs = np.fromfile(cap / "state_delta.output.out", np.float16).reshape(-1, 4096)
    wide = np.fromfile(cap / "state_inject.wide.in", np.float32).reshape(-1, 8192)
    gains = np.fromfile(cap / "state_inject.gains.in", np.float32).reshape(-1, 4)
    scale = meta["args"]["scale"]
    peers = [Rank(i, count, lib, image, cap) for i in range(count)]
    for p in peers:
        p.select()
        p.mail.free()
        p.most = 4096 * 8
        p.mail = Room(p.card, np.zeros(p.most * (768 + 4096 * count), np.uint8))
        p.lex = {k: Room(p.card, x) for k, x in dict(weights, past=past).items()}
    for p in peers:
        p.connect(peers)
    turns = np.zeros(4096 * 8, np.uint32)
    for n in (611, 512, 513, 900, 986, 987, 1023, 1024, 1025, 1028, 2048, 4095, 4096):
        which = np.arange(n) % len(features)
        for p in peers:
            p.select()
            data = dict(input=np.split(inputs[which], count, axis=1)[p.rank], wide=wide[which],
                        gains=gains[which], features=features[which], history=np.empty_like(past),
                        scratch=np.empty((n, 26624), np.float32))
            b = p.buffers = {k: Room(p.card, v) for k, v in data.items()}
            p.post = p.links.door("qwen_out", **p.fields, rows=n, input=b["input"], matrix=p.matrix)
            args = dict(p.fields, **p.lex, rows=n, start=0, keep=1, scale=scale,
                        **{k: v for k, v in b.items() if k != "input"})
            b["hidden"] = Room(p.card, np.empty((n, 2048), np.float16))
            p.old = p.state.door("qwen_lexical", **args)
            p.new = p.state.door("qwen_turn_lexical" if n < 1024 else "qwen_long_lexical", **args)
        width = (n + count - 1) // count
        for p in peers:
            p.select()
            p.broadcast(peers, "qwen_lexical_gather", n)
            b = p.buffers
            first = p.rank * width
            p.full = p.state.door("mix", **p.weights, rows=n, wide=b["wide"], hidden=b["hidden"],
                                  gains=b["gains"], scratch=b["scratch"])
            p.piece = p.state.door("mix", **p.weights, rows=min(width, n - first),
                                   wide=b["wide"].at + first * 32768, hidden=b["hidden"].at + first * 4096,
                                   gains=b["gains"].at + first * 16, scratch=b["scratch"])
        times: dict[bool, list[float]] = {False: [], True: []}
        for split in (False, True, False, True, True, False, False, True):
            for p in peers:
                p.select()
                def take(lex=p.new if split else p.old, mix=p.piece if split else p.full) -> None:
                    lex()
                    mix()
                p.take = take
                p.buffers["gains"].put(gains[which])
                p.buffers["hidden"].put(np.full((n, 2048), np.nan, np.float16))
                p.buffers["wide"].put(wide[which])
                p.buffers["history"].put(np.full_like(past, np.nan))
                if spoil and split and not p.rank:
                    p.buffers["features"].put(np.roll(features[which], 1, axis=0))
            times[split].append(launch(peers, split, late=split and len(times[True]) == 0))
            turns[:8*n] += 1
            if len(times[split]) == 1:
                for p in peers:
                    p.select()
                    assert p.box.get().view(np.uint32)[0] == 0
                    # The lexical receive consumes eight MailHead turns per row on every rank.
                    headers = p.mail._down(p.mail.at, np.empty((8 * n, 768 // 4), np.uint32))
                    np.testing.assert_array_equal(headers[:, 0], turns[:8*n], err_msg=f"rank {p.rank} turns")
                    got = p.buffers["wide"].get()
                    hidden = p.buffers["hidden"].get()
                    update = p.buffers["gains"].get()
                    history = p.buffers["history"].get()
                    if not split and not p.rank:
                        ref = got
                        tail = history
                        want_hidden, want_gain = hidden, update
                    lo = p.rank * width if split else 0
                    hi = min(n, lo + width) if split else n
                    np.testing.assert_array_equal(got[lo:hi].view(np.uint32), ref[lo:hi].view(np.uint32))
                    np.testing.assert_array_equal(hidden.view(np.uint16), want_hidden.view(np.uint16))
                    np.testing.assert_array_equal(update[lo:hi].view(np.uint32), want_gain[lo:hi].view(np.uint32))
                    np.testing.assert_array_equal(history.view(np.uint16), tail.view(np.uint16))
        print(count, "ranks", n, "rows, lexical and mixer ms full", times[False][1:], "split", times[True][1:], flush=True)
        for p in peers:
            p.select()
            for room in p.buffers.values():
                room.get()
                room.free()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lib", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("count", type=int, choices=(2, 4))
    parser.add_argument("--spoil", action="store_true")
    check(**vars(parser.parse_args()))
