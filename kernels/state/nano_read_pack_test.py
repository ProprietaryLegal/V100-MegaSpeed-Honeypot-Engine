# SPDX-License-Identifier: Apache-2.0
"""Compare every whole matrix to the independently sliced original four HPKs."""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "crates/nano/tests"))
from cut import Image


def check(source: Path, pack: Path, spoil: bool) -> None:
    original = [Image(source, i) for i in range(4)]
    expanded = [Image(pack, i) for i in range(4)]
    keys = [k for k in original[0].planes if k.startswith("layers.") and
            k.endswith(("attention.wo.weight", "shared_experts.w1.weight", "shared_experts.w2.weight",
                        "ffn.ffn.w1.weight", "ffn.ffn.w2.weight"))]
    assert len(keys) == 104
    for k in keys:
        w1 = k.endswith(".w1.weight")
        stripes = [r.get(k, np.uint16).reshape((-1, 3072) if w1 else (3072, -1)) for r in original]
        expected = np.concatenate(stripes, axis=0 if w1 else 1)
        for i, r in enumerate(expanded):
            actual = r.get("rows." + k, np.uint16).reshape(expected.shape)
            if spoil and i == 3:
                actual = actual.copy()
                actual[-1, -1] ^= 1
            np.testing.assert_array_equal(actual, expected, err_msg=f"rank {i} {k}")
            np.testing.assert_array_equal(r.get(k, np.uint16), stripes[i].ravel(), err_msg=k)
    print("104 whole matrices and 104 writing stripes exact on all four ranks")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("pack", type=Path)
    cli.add_argument("--spoil", action="store_true")
    check(**vars(cli.parse_args()))
