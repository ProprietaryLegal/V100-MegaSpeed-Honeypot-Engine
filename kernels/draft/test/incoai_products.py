# SPDX-License-Identifier: Apache-2.0
"""Time the actual TP4 projections, checking the halves against captured rows and NumPy."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "test"))
from card import Card, Kind, Room


def run(pack: Path, capture: Path, kernels: Path, damaged: Path | None, time: bool) -> None:
    card = Card(0)
    products = Kind(card, kernels, "multiply")
    draft = Kind(card, kernels, "draft")
    bad = Kind(card, damaged, "draft") if damaged else None
    file = pack / "rank0.hpk"
    with file.open("rb") as f:
        header = f.read(24)
        info = json.loads(f.read(int.from_bytes(header[12:16], "little")))
    if info["cards"] != 4:
        raise ValueError("expected Qwen4 TP4")
    weights = {w["name"]: w for w in info["tensors"]}

    def weight(name: str) -> np.ndarray:
        w = weights["dflash2." + name + ".weight"]
        return np.memmap(file, "<f2", "r", file.stat().st_size - info["data_bytes"] + w["offset"], tuple(w["shape"]))

    files = ["state_mix.hidden.out", "experts_route.hidden.in", "experts_skinny.hidden.in",
             "experts_shared.hidden.in", "head_greedy_half.input.in"]
    inputs = [np.fromfile(capture / name, np.float16).reshape(8, 2048) for name in files]

    def check(label: str, matrix: np.ndarray, x: np.ndarray) -> None:
        rows = len(x)
        columns, width = matrix.shape
        ref = x.astype(np.float32) @ matrix.astype(np.float32).T
        w = Room(card, matrix)
        observed = []
        for variant, group in enumerate((rows, 8)):
            pieces = []
            for start in range(0, rows, group):
                count = min(group, rows - start)
                a = Room(card, x[start:start+count])
                b = Room(card, np.empty((count, columns), np.float16))
                if variant == 0 and label == "taps":
                    args = dict(hidden=columns, rows=rows, weight=w, taps=a, output=b)
                    if bad:
                        bad.door("half_features", **args)()
                        card.wait()
                        if np.linalg.norm(b.get() - ref) / np.linalg.norm(ref) < .002:
                            raise ValueError("missed swapped feature halves")
                    call = draft.door("half_features", **args)
                else:
                    call = products.door("half_rows", rows=count, width=width, columns=columns, matrix=w, input=a, output=b)
                pieces.append((a, b, call))

            def launch() -> None:
                for _, _, call in pieces:
                    call()

            launch()
            card.wait()
            got = np.concatenate([b.get() for _, b, _ in pieces])
            error = np.linalg.norm(got - ref) / np.linalg.norm(ref)
            if not error < .002:
                raise ValueError((label, group, error))
            observed.append(got)
            if time:
                print(label, rows, "by", group, [round(card.microseconds(launch, 21), 2) for _ in range(3)], "us", flush=True)
            for a, b, _ in pieces:
                a.free()
                b.free()
        if not np.array_equal(observed[0].view(np.uint16), observed[1].view(np.uint16)):
            raise ValueError((label, "row group changed score bits"))
        w.free()
        print(label, rows, "matched NumPy and identical halves", flush=True)

    for name in ["self_attn.k_proj", "self_attn.o_proj", "mlp.down_proj"]:
        w = weight("layers.0." + name)
        check(name, w, np.tile(np.hstack(inputs[:w.shape[1] // 2048]), (2, 1)))
    for name, planes in [("kvq", ["self_attn.k_proj", "self_attn.v_proj", "self_attn.q_proj"]),
                         ("gate_up", ["mlp.gate_proj", "mlp.up_proj"])]:
        check(name, np.vstack([weight("layers.0." + p) for p in planes]), np.vstack(inputs[:2]))
    taps = np.vstack((np.hstack(inputs), np.hstack(inputs[::-1])))
    for rows in ((8, 16) if time else range(16, 7, -1)):
        check("taps", weight("fc"), taps[:rows])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path)
    parser.add_argument("capture", type=Path)
    parser.add_argument("kernels", type=Path)
    parser.add_argument("--damaged", type=Path)
    parser.add_argument("--time", action="store_true")
    run(**vars(parser.parse_args()))
