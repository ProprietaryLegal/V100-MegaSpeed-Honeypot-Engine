# SPDX-License-Identifier: Apache-2.0
"""Project Qwen4 activations on real shards. Check both sides of every transfer."""
from pathlib import Path
import sys
import numpy as np

from incoai_layers import Kind, Planes, Room, inputs
from incoai_rank import Rank

STRIDE = 16 * 12288 * 2


def separate(rank: Rank, products: Kind, matrix: np.ndarray, x: np.ndarray) -> np.ndarray:
    columns, width = matrix.shape
    group = 8 if width == 2048 and columns <= 1024 else len(x)
    w = Room(rank.card, matrix)
    results = []
    for first in range(0, len(x), group):
        rows = min(len(x) - first, group)
        a = Room(rank.card, x[first:first+rows])
        b = Room(rank.card, np.empty((rows, columns), np.float16))
        products.door("half_rows", rows=rows, width=width, columns=columns, matrix=w, input=a, output=b)()
        rank.card.wait()
        results.append(b.get())
        a.free()
        b.free()
    w.free()
    original = np.vstack(results)
    reference = x.astype("f") @ matrix.astype("f").T
    error = np.linalg.norm(original - reference) / np.linalg.norm(reference)
    if not error < .002:
        raise ValueError(("old projection disagrees with NumPy", error))
    return original


def layout(kind: str, shards: list[np.ndarray]) -> tuple[int, np.ndarray, np.ndarray]:
    cards = len(shards)
    rows, columns = shards[0].shape
    if kind == "kvq":
        # Q is split, but every rank carries both full K and V matrices.
        for other in shards[1:]:
            np.testing.assert_array_equal(other[:, :512], shards[0][:, :512])
        queries = np.hstack([s[:, 512:] for s in shards])
        k, v = np.hsplit(shards[0][:, :512], 2)
        result = np.concatenate([a.ravel() for a in (queries, k, v)])
        stripe = 256
        codes = np.arange(cards * rows * (columns // stripe)).reshape(cards, rows, -1)
        order = np.concatenate([codes[:, :, 2:].transpose(1, 0, 2).ravel(),
                                codes[np.arange(rows) % cards, np.arange(rows), :2].T.ravel()])
    else:
        parts = 2 if kind == "gate_up" else 1
        stripe = columns // parts
        result = np.concatenate([np.hstack(group).ravel() for group in zip(*(np.hsplit(s, parts) for s in shards), strict=True)])
        codes = np.arange(cards * rows * parts).reshape(cards, rows, parts)
        order = codes.transpose(2, 1, 0).ravel()
    return stripe, order.astype(np.int32), result


def run(pack: Path, kernels: Path, damaged: Path, capture: Path) -> None:
    planes = [Planes(path) for path in sorted(pack.glob("rank*.hpk"))]
    cards = len(planes)
    if cards not in (2, 4) or any(p.cards != cards for p in planes):
        raise ValueError("expected two or four real Qwen4 shards")
    ranks = [Rank(i, cards, kernels, damaged, STRIDE) for i in range(cards)]
    products = []
    for rank in ranks:
        rank.select()
        products.append(Kind(rank.card, kernels, "multiply"))
        for peer in ranks:
            if peer is not rank:
                rank.card("cuCtxEnablePeerAccess", peer.context, 0)
    boxes = {f"box{i}": ranks[i].box if i < cards else None for i in range(4)}
    hidden = inputs(capture)
    def captured(name: str) -> np.ndarray:
        return np.fromfile(capture / name, np.float16).reshape(8, 2048)

    shared = captured("experts_shared.hidden.in")
    routed = captured("experts_route.hidden.in")
    skinny = captured("experts_skinny.hidden.in")
    wide = np.hstack([hidden, np.vstack([shared, routed]), np.vstack([routed, skinny])])
    epoch = 0
    for kind, names in (("kvq", ["self_attn.k", "self_attn.v", "self_attn.q"]),
                        ("attention", ["self_attn.o"]), ("gate_up", ["mlp.gate", "mlp.up"]), ("down", ["mlp.down"])):
        matrices = [np.vstack([p.weight(f"dflash2.layers.0.{name}_proj") for name in names]) for p in planes]
        columns, width = matrices[0].shape
        for rows in (2, 4, 7, 8, 9, 12, 16):
            x = (wide if width == 6144 else hidden)[:rows]
            original = []
            for rank, lib, matrix in zip(ranks, products, matrices, strict=True):
                rank.select()
                original.append(separate(rank, lib, matrix, x))
            stripe, order, expected = layout(kind, original)
            for broken in (True, False):
                calls = []
                for i, (rank, matrix) in enumerate(zip(ranks, matrices, strict=True)):
                    rank.select()
                    fields = dict(input=Room(rank.card, x), matrix=Room(rank.card, matrix),
                                  local=Room(rank.card, np.empty_like(original[i])), order=Room(rank.card, order),
                                  output=Room(rank.card, np.empty_like(expected)))
                    door = rank.bad if broken else rank.good
                    calls.append((door.door("qwen_project", rank=i, cards=cards, stride=STRIDE, rows=rows, width=width,
                                            columns=columns, pieces=len(order), stripe=stripe, **fields, **boxes), fields))
                for rank, (launch, _) in zip(ranks, calls, strict=True):
                    rank.select()
                    launch()
                epoch += 1
                for i, (rank, (_, fields)) in enumerate(zip(ranks, calls, strict=True)):
                    rank.select()
                    rank.card.wait()
                    status = rank.box.get()[:16].view("<u4")
                    if tuple(status) != (0, 0, epoch, 0):
                        raise ValueError(("failed exchange", status))
                    actual = fields["output"].get().view("<u2")
                    local = fields["local"].get().view("<u2")
                    np.testing.assert_array_equal(local, original[i].view("<u2"))
                    # The broken build changes just the sign of the first
                    # half in each pair sent to a different card.
                    want = expected.view("<u2").copy().reshape(-1, stripe)
                    if broken:
                        remote = order // (rows * columns // stripe) != i
                        want[remote, ::2] ^= 0x8000
                    np.testing.assert_array_equal(actual, want.ravel())
                    for room in fields.values():
                        room.get()
                        room.free()
            print(cards, kind, rows, "identical halves, caught wrong peer values", flush=True)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
