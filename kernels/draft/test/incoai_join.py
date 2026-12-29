# SPDX-License-Identifier: Apache-2.0
"""Compare each grouped update to the separate calls on real single-chat layers."""
from pathlib import Path
import argparse

import numpy as np

from incoai_layers import Kind, Room
from incoai_replay import Replay, check_block, read


def bf16(x: np.ndarray) -> np.ndarray:
    bits = x.astype("<f4").view("<u4")
    return ((bits + 32767 + ((bits >> 16) & 1)) & 0xffff0000).view("<f4")


def update(raw: dict[str, np.ndarray], base: np.ndarray, block: int) -> tuple[np.ndarray, np.ndarray]:
    x = raw["input"]
    mlp = "restore" in raw
    if mlp:
        x = (x * (raw["restore"][:, None] / 256.)).astype("<f2")
    delta = raw["delta"].reshape(len(x), 2, 2, 128)[:, 1].repeat(16, axis=-1)
    coeff = base.reshape(2, 2, 2048)[1].astype("<f4") + delta
    y = coeff[:, 0] * x
    # Fused second tap. The first row of each chat has no predecessor.
    prev = np.roll(x, 1, axis=0)
    prev[::block] = 0
    y = (y + coeff[:, 1].astype(float) * prev).astype("<f4").astype("<f2")
    return y, bf16(raw["past"] + y.astype("<f4") * (256. if mlp else 1.))


def test(kernels: Path, damaged: Path, pack: Path, checkpoint: Path, questions: Path, answers: Path, taps: Path) -> None:
    check_block(checkpoint, [7])
    model = Replay(kernels, pack, checkpoint)
    bad = Kind(model.card, damaged, "draft")
    states: dict[tuple[int, bool], list[dict[str, np.ndarray]]] = {}

    def record(layer: int, attention: bool) -> None:
        model.card.wait()
        data = dict(input=model.hidden.get()[:8], delta=model.delta.get()[:8], past=model.past.get()[:8])
        if not attention:
            data["restore"] = model.scale.get()[:8]
        states.setdefault((layer, attention), []).append(data)

    chats = read(questions, answers, taps)
    if len(chats) != 64:
        raise ValueError("need the recorded public and page transcripts at both temperatures")
    for chat in chats[::4]:
        model.history(chat)
        positions = list(chat.proposals)
        model.block(chat, 7, {}, record)(positions[len(positions)//2] - chat.start)
    assert len(states) == 10 and all(len(s) == 16 for s in states.values())

    def trial(layer: int, attention: bool, count: int, block: int) -> None:
        sources = states[layer, attention][:count]
        rows = block * count
        raw = {key: np.vstack([s[key][:block] for s in sources]).reshape(rows, *sources[0][key].shape[1:])
               for key in sources[0]}
        data = {k: Room(model.card, v) for k, v in raw.items()}
        data["output"] = Room(model.card, np.empty_like(raw["input"]))
        tmp = Room(model.card, np.empty_like(raw["input"]))
        base = model.w[f"layers.{layer}.{'attention' if attention else 'mlp'}_conv.base_kernel"]
        norm = (f"layers.{layer}.post_attention_layernorm.weight" if attention else
                f"layers.{layer+1}.input_layernorm.weight" if layer < 4 else "norm.weight")
        weight = model.w[norm]
        for j in range(count):
            i = j * block
            model.draft.door("sized_filter", chats=1, block=block, side=1, hidden=2048, scale=1.,
                             input=data["input"].at+4096*i, delta=data["delta"].at+1024*i, base=base,
                             restore=None if attention else data["restore"].at+4*i, output=tmp.at+4096*i)()
            model.draft.door("dense_join", rows=block, scale=1. if attention else 256., weight=weight,
                             input=tmp.at+4096*i, past=data["past"].at+8192*i, output=data["output"].at+4096*i)()
        model.card.wait()
        expected = {k: data[k].get() for k in ("past", "output")}
        y, updated = update(raw, base.get(), block)
        if not np.array_equal(y, tmp.get()) or not np.array_equal(updated, expected["past"]):
            raise ValueError(("single-chat filter and residual", layer, attention, block, count))
        residual = updated.astype(float)
        normed = bf16(residual * weight.get() / np.sqrt(np.mean(residual**2, axis=1, keepdims=True) + 1.e-6))
        if not np.linalg.norm(expected["output"] - normed) < .002 * np.linalg.norm(normed):
            raise ValueError(("single-chat RMS", layer, attention, block, count))
        for library in (bad, model.draft):
            data["past"].put(raw["past"])
            data["output"].put(raw["input"])
            library.door("qwen_join", rows=rows, block=block, weight=weight, base=base,
                         **{"restore": None, **data})()
            model.card.wait()
            for k, value in expected.items():
                exact = data[k].get().tobytes() == value.tobytes()
                if exact != (library is model.draft):
                    raise ValueError((layer, attention, block, count, k, "missed damage" if exact else "wrong bits"))
        for room in [tmp, *data.values()]:
            room.get()
            room.free()

    groups = [(count, block) for block in range(2, 9) for count in range(1, 32//block+1)]
    for layer, attention in states:
        for count, block in groups:
            trial(layer, attention, count, block)
        print(layer, "attention" if attention else "MLP", len(groups), "shapes exact, wrong values caught", flush=True)
    model.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("kernels", "damaged", "pack", "checkpoint", "questions", "answers", "taps"):
        parser.add_argument(field, type=Path)
    test(**vars(parser.parse_args()))
