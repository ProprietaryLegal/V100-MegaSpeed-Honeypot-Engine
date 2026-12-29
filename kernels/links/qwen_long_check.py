# SPDX-License-Identifier: Apache-2.0
"""qwen_long_check.py LIB QWEN_TEST_ROOT CARDS [--original | --spoil].

Replay real projection and shared expert inputs. Check the ordered sum
against FP64 and each finished row against the full, replicated mixer.
"""
from __future__ import annotations

import argparse
import ctypes as C
import json
from pathlib import Path
import time

import numpy as np

from qwen_check import matrix, read_weights
from qwen_peers import Peer
from doors import Kind, Room, compare


def captured(folder: Path, image: Path) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    def load(name: str, width: int, dtype: type) -> np.ndarray:
        return np.fromfile(folder / name, dtype).reshape(-1, width)

    x = load("state_delta.output.out", 4096, np.float16)
    proj = matrix(image, "layers.1.linear_attn.out_proj.weight", (2048, 4096))
    hidden = load("experts_shared.hidden.in", 2048, np.float16).astype(np.float64)
    shared = read_weights(image, json.loads((folder / "experts_shared.json").read_text()))
    gate, up = (hidden @ shared[k].reshape(512, 2048).astype(np.float64).T for k in ("gate", "up"))
    middle = (gate / (1 + np.exp(-gate)) * up).astype(np.float16)
    gain = (1 / (1 + np.exp(-(hidden @ shared["bypass"])))).astype(np.float32)
    routed = load("experts_shared.routed.in", 2048, np.float32)
    inputs = dict(input=x, middle=middle, gain=gain, routed=routed,
                  wide=load("state_inject.wide.in", 8192, np.float32),
                  gains=load("state_inject.gains.in", 4, np.float32))
    return inputs, x.astype(np.float64) @ proj.astype(np.float64).T, shared["down"]


class Rank(Peer):
    def setup(self, lib: Path, down: np.ndarray, rows: int) -> None:
        self.select()
        self.mail.free()
        self.most = rows * 8
        self.mail = Room(self.card, np.zeros(self.most * (768 + self.count * 4096), np.uint8))
        self.down = Room(self.card, down)
        self.experts = Kind(self.card, lib, "experts")

    def broadcast(self, peers: list[Rank], name: str, n: int) -> None:
        other = [p.buffers["hidden"] for p in peers if p != self]
        self.gather = self.links.door(name, **self.fields, rows=n, hidden=self.buffers["hidden"],
                                      peer0=other[0], peer1=other[1] if self.count == 4 else None,
                                      peer2=other[2] if self.count == 4 else None)

    def plan(self, peers: list[Rank], n: int, expert: bool, split: bool, joined: bool = False) -> None:
        self.select()
        b = self.buffers
        prefix = "qwen_long_" if n >= 1024 else "qwen_turn_"
        if expert:
            kind, name = (self.links, prefix + "send") if split else (self.experts, "qwen_send")
            self.post = kind.door(name, rows=n, **self.fields, middle=b["middle"], down=self.down,
                                  routed=b["routed"], gain=b["gain"])
        else:
            self.post = self.links.door(prefix + "out" if split else "qwen_out", rows=n, **self.fields,
                                        input=b["input"], matrix=self.matrix)
        width = (n + self.count - 1) // self.count if split else n
        first = self.rank * width if split else 0
        self.owned = slice(first, min(first + width, n))
        rows = self.owned.stop - first
        params = dict(self.weights, rows=rows, wide=b["wide"].at + first * 32768,
                      hidden=b["hidden"].at + first * 4096, gains=b["gains"].at + first * 16, scratch=b["scratch"])
        # Exercise the final read with no gain logits and an uneven stripe.
        if n == 1027:
            params["block"] = None
        if joined:
            assert split
            params.pop("rows")
            self.take = self.links.door("qwen_long_mix", **self.fields, rows=n, owned=rows, **params)
            self.broadcast(peers, prefix + "gather", n)
        elif split:
            result = b["scratch"].at + rows * 8448 * 4
            reduce = self.links.door("qwen_long_reduce", **self.fields, rows=n, owned=rows, result=result)
            blend = self.state.door("add_mix", **params, result=result)
            def take() -> None:
                reduce()
                blend()
            self.take = take
            self.broadcast(peers, prefix + "gather", n)
        else:
            self.take = self.state.door("qwen_mix", **self.fields, **params)


def launch(peers: list[Rank], split: bool, late: bool = False) -> float:
    for p in peers:
        p.select()
        p.gate.close()
    try:
        for p in peers:
            p.select()
            p.card("cuEventRecord", p.card.start, p.card.queue)
            p.post()
            p.take()
            if split:
                p.gather()
            p.card("cuEventRecord", p.card.stop, p.card.queue)
    finally:
        for p in peers[:-1]:
            p.gate.open()
        if late:
            time.sleep(.01)
        peers[-1].gate.open()
    times = []
    for p in peers:
        p.select()
        p.card.wait()
        ms = C.c_float()
        p.card("cuEventElapsedTime", C.byref(ms), p.card.start, p.card.stop)
        times.append(ms.value)
    return max(times)


def replay(peers: list[Rank], data: dict[str, np.ndarray], n: int, expert: bool, split: bool,
           late: bool = False, timing: bool = False, joined: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    for p in peers:
        p.select()
        work = {k: x[np.arange(n) % len(x)] for k, x in data.items()}
        for key in ("input", "middle"):
            work[key] = np.split(work[key], p.count, axis=1)[p.rank]
        work["routed"] /= p.count
        work["hidden"] = np.full((n, 2048), np.nan, np.float16)
        work["scratch"] = np.empty((n, 8448), np.float32)
        p.buffers = {k: Room(p.card, v) for k, v in work.items()}
    if timing:
        plans = (False, True, False, True, True, False, False, True)
        times: dict[bool, list[float]] = {False: [], True: []}
        for mode in plans:
            for p in peers:
                p.plan(peers, n, expert, n >= 1024 or mode, mode)
                for k in ("wide", "gains"):
                    p.buffers[k].put(data[k][np.arange(n) % len(data[k])])
            times[mode].append(launch(peers, n >= 1024 or mode))
        print(f"{n} {'expert' if expert else 'attention'} ms, after warmup",
              "split" if n >= 1024 else "full", times[False][1:], "joined", times[True][1:], flush=True)
    else:
        for p in peers:
            p.plan(peers, n, expert, split, joined)
        launch(peers, split, late)
    results = [p.result() for p in peers]
    for wide, hidden, gains in results[1:]:
        np.testing.assert_array_equal(hidden.view(np.uint16), results[0][1].view(np.uint16))
        if not split:
            np.testing.assert_array_equal(wide.view(np.uint32), results[0][0].view(np.uint32))
            np.testing.assert_array_equal(gains.view(np.uint32), results[0][2].view(np.uint32))
    if not split:
        return tuple(results[0])
    return (np.concatenate([r[0][p.owned] for r, p in zip(results, peers, strict=True)]), results[0][1],
            np.concatenate([r[2][p.owned] for r, p in zip(results, peers, strict=True)]))


def check(lib: Path, root: Path, count: int, original: bool, spoil: bool, timing: bool, missing_sum: bool) -> None:
    folder, image = root / "capture-129", root / "cut/rank0.hpk"
    data, product, down = captured(folder, image)
    expected = np.fromfile(folder / "experts_shared.result.out", np.float16).reshape(-1, 2048)
    peers = [Rank(i, count, lib, image, folder) for i in range(count)]
    for p in peers:
        p.setup(lib, down, 4096)
    for p in peers:
        p.connect(peers)
    for n in (512, 513, 900, 1023, 1024, 1025, 2048, 4096, 1027, 1024):
        for expert in (False, True):
            ref = replay(peers, data, n, expert, False)
            want = expected if expert else product
            if spoil:
                broken = data | {"input": np.zeros_like(data["input"])}
                ref = replay(peers, broken, n, expert, False)
            target = data["wide"].reshape(-1, 4, 2048) + data["gains"][:, :, None] * want[:, None]
            compare("residual", {"wide": ref[0][:len(target)].ravel()},
                    {"wide": target.astype(np.float32).ravel()}, len(target))
            if original:
                continue
            for joined in ((False, True) if n >= 1024 else (True,)):
                got = replay(peers, data, n, expert, True, late=n == 1025, joined=joined,
                             timing=joined and timing and n in (900, 1024, 2048, 4096))
                for a, b in zip(got, ref, strict=True):
                    np.testing.assert_array_equal(a.view(np.uint8), b.view(np.uint8))
        print(f"{count} cards, {n} rows, both projections checked", flush=True)
    if original:
        return
    for p in peers:
        p.select()
        p.buffers = {"hidden": Room(p.card, np.tile(data["input"][:1, :2048], (1024, 1)))}
    last = peers[-1]
    start = time.monotonic()
    for p in peers[:-1]:
        p.select()
        if missing_sum:
            p.links.door("qwen_long_reduce", **p.fields, rows=1024, owned=1024 // count,
                         result=p.buffers["hidden"])()
        else:
            p.broadcast(peers, "qwen_long_gather", 1024)
            p.gather()
    for p in peers[:-1]:
        p.select()
        p.card.wait()
        assert p.box.get().view(np.uint32)[0] == 4 + last.rank
    elapsed = time.monotonic() - start
    assert .09 <= elapsed < .5, elapsed
    print(f"Absent writer faulted in {elapsed:.4f} s")
    for p in peers:
        p.select()
        p.buffers["hidden"].get()
        p.mail.get()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lib", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("count", type=int, choices=(2, 4))
    parser.add_argument("--original", action="store_true")
    parser.add_argument("--spoil", action="store_true")
    parser.add_argument("--timing", action="store_true")
    parser.add_argument("--missing-sum", action="store_true")
    check(**vars(parser.parse_args()))
