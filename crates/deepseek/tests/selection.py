# SPDX-License-Identifier: Apache-2.0
"""1214 causal index selection on one already-reachable score row."""
import torch
from torch.nn import functional as F


def shortlist(scores, layer, blocks):
    if layer == 20:
        peaks = F.pad(scores, (0, -len(scores) % 8), value=-torch.inf).view(-1, 8).amax(1)
        peaks[-1] = torch.inf
        blocks = peaks.argsort(descending=True, stable=True)[:2048]
    if layer > 20:
        eligible = torch.isin(torch.arange(len(scores))//8, blocks)
        scores = scores.masked_fill(~eligible, -torch.inf)
    return scores.argsort(descending=True, stable=True)[:512].sort().values, blocks
