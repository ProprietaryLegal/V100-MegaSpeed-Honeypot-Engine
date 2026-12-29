# SPDX-License-Identifier: Apache-2.0
"""Check the routed slots and sharded shared expert on real captured rows."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "links"))
from qwen_check import read_weights
from qwen_peers import Peer
from doors import Kind, Room, compare, prefix


def test(lib: Path, data: Path, count: int) -> None:
    path = data / "capture-129"
    image = data / "cut/rank0.hpk"
    peers = [Peer(i, count, lib, image, path) for i in range(count)]
    for p in peers:
        p.connect(peers)
        p.experts = Kind(p.card, lib, "experts")
    route = json.loads((path / "experts_route.json").read_text())
    shared = json.loads((path / "experts_shared.json").read_text())
    values = read_weights(image, shared) | read_weights(image, route)
    hidden = np.fromfile(path / "experts_shared.hidden.in", np.float16).reshape(-1, 2048)
    np.testing.assert_array_equal(hidden.ravel(), np.fromfile(path / "experts_route.hidden.in", np.float16))
    routed = np.fromfile(path / "experts_shared.routed.in", np.float32).reshape(-1, 2048)
    expected = np.fromfile(path / "experts_shared.result.out", np.float16).reshape(-1, 2048)
    outputs = {k: np.fromfile(path / f"experts_route.{k}.out", np.uint8) for k in route["results"]}
    baseline = prefix(outputs, "experts_route", len(hidden), 64)
    previous = []
    for n in (64, *range(1, 64)):
        for p in peers:
            p.select()
            weights = {k: np.split(v, count)[p.rank] if k in ("gate", "up") else v for k, v in values.items()}
            args = dict(hidden=hidden[:n], middle=np.zeros((n, 512 // count), np.float16), gain=np.zeros(n, np.float32),
                        scores=np.zeros((n, 256), np.float32), weights=np.zeros(8 * n, np.float32),
                        ids=np.zeros(8 * n, np.int32), perm=np.zeros(8 * n, np.int32), offsets=np.zeros(8 * n + 1, np.int32),
                        routed=routed[:n] / count)
            work = {k: Room(p.card, v) for k, v in (weights | args).items()}
            p.buffers = work
            p.experts.door("qwen_route", rows=n, rank=p.rank, cards=count,
                           **{k: v for k, v in work.items() if k not in ("down", "routed")})()
            p.experts.door("qwen_send", rows=n, **p.fields, **{k: work[k] for k in ("middle", "gain", "down", "routed")})()
        for p in peers:
            p.select()
            p.card.wait()
        for p in peers:
            p.select()
            got = {k: p.buffers[k].get().view(np.uint8) for k in route["results"]}
            choices = prefix(got, "experts_route", n, n)
            np.testing.assert_array_equal(choices["choices"], baseline["choices"][:8*n])
            np.testing.assert_allclose(choices["weights"].view(np.float32), baseline["weights"].view(np.float32)[:8*n], atol=2e-6)
            # The producer has no consumer here. Inspect each stamped bank
            # before clearing it for the next standalone producer trial.
            mail = p.mail.get()[768*p.most:].view(np.uint64).reshape(2, count, -1)[0, :, :n*2048]
            np.testing.assert_array_equal(mail >> 32, 1)
            parts = mail.astype(np.uint32).view(np.float32)
            result = np.add.accumulate(parts, axis=0)[-1].astype(np.float16)
            compare("shared", {"result": result}, {"result": expected[:n].ravel()}, n)
            actual = [parts, choices["weights"].view(np.float32)]
            if not previous:
                previous = actual
            for a, b in zip(actual, previous, strict=True):
                np.testing.assert_array_equal(a.view(np.uint8), np.ascontiguousarray(b[..., :a.shape[-1]]).view(np.uint8))
            for buf in p.buffers.values():
                buf.get()
                buf.free()
            p.mail.put(np.zeros(p.mail.bytes, np.uint8))
    print(f"{count} ranks, routes, shared contributions and CPU answers through 64 rows pass")


if __name__ == "__main__":
    test(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
