# SPDX-License-Identifier: Apache-2.0
"""Print V-12's actual graph cuts, copy dependencies and writing launches.
Run with the published checkout as the working directory and -B.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path.cwd()))
from models.inkling2.chunk import plan
from models.inkling2.engine.halves import plan as halves
from models.inkling2.shape import CHUNKS

stages = [range(17), range(17, 33), range(33, 48)]
for i, stage in enumerate(stages):
    first = 0
    for item in halves(stage):
        if isinstance(item, list):
            print(i, "run", first, *(f"{what}{layer}" for what, layer in item))
            first += len(item)
        else:
            print(i, item[1], item[0])
for rows in CHUNKS:
    for piece, what in plan.pieces(rows, stages):
        if isinstance(what, plan.Layers):
            layers = plan.cut(stages[piece.stage], rows)[what.index]
            action = f"layers {layers.start} {layers.stop}"
        elif isinstance(what, plan.Copies):
            p = what.parcel
            content = p.rest.value if p.rest else f"{p.blocks.start} {p.blocks.stop} {p.features.start} {p.features.stop}"
            action = f"copy {p.number} {p.behind} {content}"
        elif isinstance(what, plan.Last):
            action = "last"
        else:
            raise ValueError(what)
        print(rows, piece.stage, piece.queue, piece.name if piece.name is not None else "-", action,
              *(f"{key}:{back}" for key, back in piece.needs))
