# SPDX-License-Identifier: Apache-2.0
"""Compare every row of the four-card Delta update against direct FP64.

record ROOT FILE runs the CPU paper driver on the long prompt. check FILE
LIB CARDS runs all four shards on each visible test card and checks the
returned half rows, unrounded outputs, recurrent state and exact history.

The bar comes from the arithmetic: a number rounded to a half is off by
1.9e-4 of itself (root of the mean square, 2**-11 / sqrt(3) for a number
just above a power of two and half that just below the next), and a result passes at most ten such roundings that
know nothing of each other: keys, queries, T, M, the state's halves, r
and d, each with a scale of its own.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "links"))
from qwen_check import columns
from doors import Card, Kind, Room


Bar = 1.9e-4 * 10 ** .5


def projected(root: Path, ids: np.ndarray) -> dict[str, np.ndarray]:
    from paper import Card as Paper, line

    folder = root / "cut"
    with subprocess.Popen([root / "long-driver", folder, "--capture"],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as driver:
        driver.stdin.write(len(ids).to_bytes(4, "little") + ids.tobytes())
        driver.stdin.flush()
        card = Paper(folder, driver.stdout)
        request = line(driver.stdout)
        card.put(driver.stdout, request["puts"])
        assert driver.wait() == 0
    assert request["rows"] == len(ids) and request["prompt"] == 0
    for transfer in request["copies"]:
        card.copy(*transfer)
    for step in request["steps"]:
        if "copy" in step:
            card.copy(*step["copy"])
            continue
        card.fields = step["fields"]
        if step["op"] == "state_delta":
            return {key: card.bytes(*card.fields[key]).copy().view(np.float32 if key == "before" else np.float16)
                    for key in ("projected", "past", "before", "bias", "decay", "conv", "norm")}
        getattr(card, step["op"])(**step["constants"])
    raise AssertionError("missing Delta layer")


def reference(data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    # Transformers recurrence in key-major order. No block products.
    n = len(data["projected"])
    x = data["projected"].astype(np.float64)
    past = data["past"].reshape(3, 8192)
    series = np.vstack((past, x[:, :8192]))
    conv = data["conv"].reshape(8192, 4)
    y = sum(series[j:j+n] * conv[:, j] for j in range(4))
    y /= 1 + np.exp(-y)
    q, k = np.split(y[:, :4096].reshape(n, 32, 128), 2, axis=1)
    q, k = [np.repeat(z / np.sqrt((z*z).sum(axis=2, keepdims=True) + 1e-6), 2, axis=1) for z in (q, k)]
    v = y[:, 4096:].reshape(n, 32, 128)
    b = 1 / (1 + np.exp(-x[:, 12288:12320]))
    g = np.exp(-np.exp(data["decay"].astype(np.float64)) * np.logaddexp(0., x[:, 12320:] + data["bias"]))
    state = data["before"].astype(np.float64).reshape(32, 128, 128)
    raw = np.empty_like(v)
    for i in range(n):
        state *= g[i, :, None, None]
        delta = b[i, :, None] * (v[i] - np.einsum("hk,hkv->hv", k[i], state))
        state += k[i, :, :, None] * delta[:, None, :]
        raw[i] = np.einsum("hk,hkv->hv", q[i], state) / np.sqrt(128.)
    z = x[:, 8192:12288].reshape(n, 32, 128)
    normed = raw / np.sqrt((raw*raw).mean(axis=2, keepdims=True) + 1e-6)
    return dict(raw=raw, matrices=state, output=normed * data["norm"] / (1 + np.exp(-z)))


def record(root: Path, file: Path) -> None:
    ids = np.array(json.loads((root / "pass-cases/long.json").read_bytes())["prompt"][:4096], "<u4")
    assert len(ids) == 4096
    # The paper driver accepts up to 4000 words. The first layer has
    # only the embedding, mixer and projection before the recurrent input.
    left = projected(root, ids[:2064])
    right = projected(root, ids[-2064:])
    x, y = [side["projected"].reshape(2064, 12352) for side in (left, right)]
    np.testing.assert_array_equal(x[-32:], y[:32])
    left["projected"] = np.concatenate((x, y[32:]))
    with file.open("xb") as stream:
        np.savez(stream, **left, **reference(left))


def unrounded(scratch: np.ndarray, rows: int) -> np.ndarray:
    """The outputs before their norm, as qwen_tensor.cuh lays them: [head][32 rows][16 values each][row][value]."""
    blocks = (rows + 31) // 32
    halves = blocks * 4 * 64 * 128 + blocks * 8 * 64 * 32
    values = scratch.reshape(-1)[halves // 2:][:blocks * 8 * 32 * 128].reshape(8, blocks, 8, 32, 16)
    return values.transpose(1, 3, 0, 2, 4).reshape(blocks * 32, 1024)[:rows]


def apart(card: Card, api: Kind, rank: int, rows: int, buffers: dict[str, Room]) -> None:
    """The door that hands every row to its own card leaves the same bits there, in this card's place, and touches nothing else."""
    want = {k: buffers[k].get() for k in ("output", "matrices", "history")}
    stripe = (rows + 3) // 4
    homes = [Room(card, np.full((stripe, 4096), np.nan, np.float16)) for _ in range(4)]
    api.door("qwen_block_inner", rows=rows, stripe=stripe, keep=1, cards=4, rank=rank, **{k: v for k, v in buffers.items() if k != "output"},
             **{f"inner{i}": home for i, home in enumerate(homes)})()
    card.wait()
    whole = np.concatenate([home.get() for home in homes])
    mine = whole[:rows, rank * 1024:(rank + 1) * 1024]
    np.testing.assert_array_equal(mine.view(np.uint16), want["output"].view(np.uint16))
    mine[:] = np.nan
    assert np.isnan(whole).all(), "a number beside this card's place"
    for k in ("matrices", "history"):
        np.testing.assert_array_equal(buffers[k].get().view(np.uint8), want[k].view(np.uint8))
    for home in homes:
        home.free()


def evaluate(card: Card, api: Kind, data: dict[str, np.ndarray], name: str,
             sizes: tuple[int, ...], spoil: bool) -> dict[str, np.ndarray]:
    assert sum(sizes) == 4096
    shards = []
    for rank in range(4):
        ix = columns(False, rank, 4)
        rows = data["projected"][:, ix]
        past = data["past"].reshape(3, 8192)[:, ix[:2048]]
        state = data["before"].reshape(4, 8, 128, 128)[rank]
        weights = {k: data[k].reshape(4, 8)[rank] for k in ("bias", "decay")}
        norm = np.zeros_like(data["norm"]) if spoil else data["norm"]
        outputs, raw = [], []
        start = 0
        for n in sizes:
            inputs = rows[start:start+n]
            arrays = dict(**weights, norm=norm, conv=data["conv"], projected=inputs, past=past, before=state,
                          history=np.empty((3, 2048), np.float16), matrices=np.empty_like(state),
                          output=np.full((n, 1024), np.nan, np.float16), scratch=np.empty((n, 2048), np.float32))
            buffers = {k: Room(card, x) for k, x in arrays.items()}
            api.door(name, rows=n, keep=1, cards=4, rank=rank, **buffers)()
            card.wait()
            if name == "qwen_block_delta":
                apart(card, api, rank, n, buffers)
            past = buffers["history"].get()
            np.testing.assert_array_equal(past.view(np.uint16), inputs[-3:, :2048].view(np.uint16))
            state = buffers["matrices"].get()
            outputs.append(buffers["output"].get())
            raw.append(unrounded(buffers["scratch"].get(), n) if name == "qwen_block_delta" else buffers["scratch"].get()[:, 1024:])
            for buf in buffers.values():
                buf.get()
                buf.free()
            start += n
        shards.append((np.concatenate(raw), state, np.concatenate(outputs)))
    return {key: np.concatenate(items, axis=0 if key == "matrices" else 1)
            for key, items in zip(("raw", "matrices", "output"), zip(*shards, strict=True), strict=True)}


def check(file: Path, lib: Path, cards: int, spoil: bool) -> None:
    with np.load(file) as archive:
        data = dict(archive)
    first = {}
    for index in range(cards):
        card = Card(index)
        api = Kind(card, lib, "state")
        serial = evaluate(card, api, data, "qwen_long_delta", (4096,), False)
        for sizes in ((4096,), (1031, 2041, 1024), (300, 700, 257, 511, 1000, 256, 1072)):
            block = evaluate(card, api, data, "qwen_block_delta", sizes, spoil)
            for key, rows in block.items():
                if index == 0:
                    first[sizes, key] = rows
                else:
                    np.testing.assert_array_equal(rows.view(np.uint8), first[sizes, key].view(np.uint8))
                truth = data[key].reshape(rows.shape)
                assert np.isfinite(serial[key]).all() and np.isfinite(rows).all()
                old, new = (np.sqrt(np.mean((x - truth) ** 2) / np.mean(truth ** 2)) for x in (serial[key], rows))
                print(index, sizes, key, "error of the whole, single numbers and halves", old, new, flush=True)
                assert new <= Bar, (index, sizes, key)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    capture = commands.add_parser("record")
    capture.set_defaults(run=record)
    capture.add_argument("root", type=Path)
    capture.add_argument("file", type=Path)
    trial = commands.add_parser("check")
    trial.set_defaults(run=check)
    trial.add_argument("file", type=Path)
    trial.add_argument("lib", type=Path)
    trial.add_argument("cards", type=int, choices=(1, 2, 4))
    trial.add_argument("--spoil", action="store_true")
    args = vars(parser.parse_args())
    args.pop("run")(**args)
