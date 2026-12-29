# SPDX-License-Identifier: Apache-2.0
"""streams_inputs.py CAPTURES OUT LAYER...: the four streams around the attention of a round, as the serving twelve-card build had them, as
OUT/half<N>.npz. Needs torch and no card. CAPTURES/dec-<N>.pt: before the exchange, what the cards' sum was, and all that came out."""
import sys
from pathlib import Path

import numpy as np
import torch


def main() -> None:
    captures, out = map(Path, sys.argv[1:3])
    for layer in map(int, sys.argv[3:]):
        said = torch.load(captures / f"dec-{layer}.pt", weights_only=True, map_location="cpu")
        names = ("residual", "y", "post", "comb", "collapse", "norm", "fn", "scale", "base", "mixed", "x", "pre", "after_post", "after_comb")
        np.savez(out / f"half{layer}.npz", **{n: said[n].numpy() for n in names})
        print(layer, "the streams before and after the attention's sum")


if __name__ == "__main__":
    main()
