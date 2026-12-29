# SPDX-License-Identifier: Apache-2.0
"""Compare every TP1 expert to the reference 1CW pack's raw codes, FP8 scales and global scales."""
import argparse
from pathlib import Path
import sys

import numpy as np
from weights import image, unpack

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pack/tests"))
from qwen4_panels import Image, compare


def verify(reference: Path, file: Path, spoiled: bool) -> None:
    ref = Image(reference, True)
    head, raw = image(file)
    if ref.head["tp_size"] != 1 or head["cards"] != 1 or head["family"] != "qwen4_moe":
        raise ValueError("expected two one-card Qwen4 packs")
    items = {w["name"]: w for w in head["tensors"] if ".experts." in w["name"]}
    if len(items) != 61440:
        raise ValueError(f"expected 61440 expert planes, found {len(items)}")
    for layer in range(40):
        prefix = f"layers.{layer}.mlp.experts."
        for name, projs in (("w13", ["gate", "up"]), ("w2", ["down"])):
            w = prefix + name + ".weight"
            globals_ = ref.data(w + "_scale_2").view("<f4")
            for codes in (True, False):
                full = w + ("_packed" if codes else "_scale")
                if ref.items[full]["layout"] != "nvfp4_raw":
                    raise ValueError(f"unknown 1CW expert layout at {full}")
                data = ref.data(full).reshape(256, len(projs), -1)
                for e in range(256):
                    for side, proj in enumerate(projs):
                        key = f"{prefix}{e}.{proj}_proj.weight" + ("" if codes else "_scale")
                        t = items.pop(key)
                        rows, width = t["shape"]
                        values = raw[t["offset"]:t["offset"] + t["bytes"]]
                        decoded = unpack(values, rows, width // 16 if codes else width, codes)
                        if spoiled:
                            decoded.flat[0] ^= 1
                        compare(key, decoded.reshape(-1), data[e, side])
                        if codes:
                            compare(key + "_scale_2", np.array([t["global_scale"]], "<f4").view("u1"),
                                    globals_[e:e + 1])
        print("1CW expert layer", layer, "exact", flush=True)
    if spoiled or items:
        raise AssertionError("missed a changed byte or an expert")
    print("all 61440 expert planes and 30720 global scales match the TP1 1CW")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("rank", type=Path)
    parser.add_argument("--spoiled", action="store_true")
    args = parser.parse_args()
    verify(args.reference, args.rank, args.spoiled)
