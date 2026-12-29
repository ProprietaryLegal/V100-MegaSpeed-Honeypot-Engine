# SPDX-License-Identifier: Apache-2.0
"""Draw on the post-cap scores of the cut12 model, independently of its letter."""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "kernels/draw"))
from reference import Dice, draw

prompt = json.loads(Path(__file__).with_name("questions.json").read_bytes())["forty"]
print(*prompt, flush=True)
words = int(sys.argv[1])
for i in range(8):
    scores = np.frombuffer(sys.stdin.buffer.read(2 * words), "<f2", count=words)
    print(draw(scores, Dice(place=len(prompt)+i)), flush=True)
