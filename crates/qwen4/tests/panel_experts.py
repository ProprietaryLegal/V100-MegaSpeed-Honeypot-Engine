# SPDX-License-Identifier: Apache-2.0
"""Check every unchanged expert byte and scale in a panel profile."""
from pathlib import Path
import sys

import numpy as np
from weights import PREFIX, Source, check, image, unpack


def experts(source: Source, file: Path) -> None:
    h, raw = image(file)
    rank, count = h["rank"], h["cards"]
    assert h["family"] == "qwen4_moe" and h["sizes"]["qwen_panels"] in (1, 2)
    remaining = {k for k in source.fields if ".experts." in k and k.endswith((".weight", ".weight_scale"))}
    assert len(remaining) == 40 * 256 * 6
    for t in h["tensors"]:
        if ".experts." not in t["name"]:
            continue
        key = PREFIX + t["name"]
        remaining.remove(key)
        codes = key.endswith(".weight")
        assert t["layout"] == ("qpn2" if codes else "qpn2_scales")
        axis = 1 if ".down_proj." in key else 0
        want = np.split(source.get(key), count, axis=axis)[rank]
        rows, width = want.shape
        assert t["shape"] == [rows, width * (2 if codes else 1)]
        data = raw[t["offset"]:t["offset"] + t["bytes"]]
        check(key, unpack(data, rows, width // 8 if codes else width, codes), want)
        if codes:
            check(key, np.float32(t["global_scale"]), source.get(key + "_scale_2"))
    if remaining:
        raise ValueError(f"missing {len(remaining)} planes, first {min(remaining)}")
    print(file, "61440 expert planes and 30720 global scales exact", flush=True)


if __name__ == "__main__":
    model, first, *others = map(Path, sys.argv[1:])
    source = Source(model)
    for path in [first, *others]:
        experts(source, path)
