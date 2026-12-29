# SPDX-License-Identifier: Apache-2.0
"""Judge every row. Report the lowest cosine and absolute error separately."""
import numpy as np


def rows(name: str, got: np.ndarray, want: np.ndarray, limit: float = .999) -> None:
    assert got.shape == want.shape and got.size, (name, got.shape, want.shape)
    x, y = [a.astype(np.float64).reshape(len(a), -1) for a in (got, want)]
    error = np.abs(x - y).max(1)
    denom = np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
    cosine = np.divide((x*y).sum(1), denom, where=denom != 0, out=(error == 0).astype(np.float64))
    print(f"{name} rows={len(x)} min_cosine={cosine.min():.9f} max_error={error.max():.9g}", flush=True)
    if not np.isfinite(error).all() or not (cosine >= limit).all():
        raise AssertionError(f"{name} row {cosine.argmin()} below {limit}")


if __name__ == "__main__":
    import sys
    from pathlib import Path
    import json
    # Spoil an actual wq row before accepting the comparison.
    p = Path(sys.argv[1])
    m = next(w for w in json.loads((p / "rank0.json").read_text()) if w["name"] == "layers.0.attention.wq.weight")
    a = np.memmap(p / "rank0.bin", mode="r", dtype=np.float16, shape=(8,3072), offset=m["start"])
    b = a.copy()
    b[-1] *= -1
    rows("spoiled-wq", b, a)
