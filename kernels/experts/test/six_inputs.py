# SPDX-License-Identifier: Apache-2.0
"""six_inputs.py CAPTURES PACKS OUT LAYER...: what rounds of the serving twelve-card build gave its router and experts, as OUT/layer<N>.npz.

Needs torch and no card. CAPTURES/dec-<N>.pt has a round's six rows, the router and what it chose. PACKS has the published experts, row by
row, as one record an expert (`expert_pack576.py` of that build): gate codes and scales, up, down."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

HIDDEN, MIDDLE = 5120, 576
PARTS = [(MIDDLE, HIDDEN // 2), (MIDDLE, HIDDEN // 32)] * 2 + [(HIDDEN, MIDDLE // 2), (HIDDEN, MIDDLE // 32)]
RECORD = sum(a * b for a, b in PARTS)


def record(packs: Path, layer: int, rank: int, expert: int) -> np.ndarray:
    for tier in ("hot", "cold"):
        name = packs / f"L{layer:02d}-r{rank}-{tier}.bin"
        ids = json.loads(name.with_suffix(".bin.receipt").read_text())["expert_ids"]
        if expert in ids:
            return np.fromfile(name, np.uint8, RECORD, offset=ids.index(expert) * RECORD)
    raise ValueError(f"no expert {expert} in layer {layer}")


def main() -> None:
    captures, packs, out = map(Path, sys.argv[1:4])
    for layer in map(int, sys.argv[4:]):
        said = torch.load(captures / f"dec-{layer}.pt", weights_only=True, map_location="cpu")
        ids = said["ids"].numpy()
        chosen = np.unique(ids)
        records = np.stack([record(packs, layer, 0, e) for e in chosen])
        np.savez(out / f"layer{layer}.npz", hidden=said["x"].numpy(), ids=ids, weights=said["p"].numpy(), gate=said["w"].view(torch.int16).numpy(),
                 bias=said["bias"].numpy(), chosen=chosen, records=records)
        print(layer, len(chosen), "experts")


if __name__ == "__main__":
    main()
