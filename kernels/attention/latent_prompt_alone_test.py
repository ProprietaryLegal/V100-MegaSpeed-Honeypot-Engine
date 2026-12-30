# SPDX-License-Identifier: Apache-2.0
"""latent_prompt_alone_test.py OURS: attention over a chunk whose rows see no row before it.

Without a ring a chunk at place S has to give what the same chunk gives at place 0, where no row can lie before it: there the ring is
present and full of other numbers. The turns, the keys and the picks are the same, so scores and answers are equal bit for bit. With the
ring at S only the first 127 rows change."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "experts/test"))
from six import Card, Kind, Room, same  # noqa: E402


def main() -> None:
    card = Card(0)
    print(card.name)
    attn = Kind(card, Path(sys.argv[1]), "attention")
    rng = np.random.default_rng(20)
    half = lambda *shape: rng.normal(0, 0.7, shape).astype(np.float16)  # noqa: E731
    for rows, start, ratio in ((512, 4096, 1), (515, 129_001, 1), (513, 700, None), (1024, 262_144, 1)):
        groups = 2048
        phase = rng.uniform(-np.pi, np.pi, (rows, 32))
        cache = np.zeros((groups, 356), np.uint8)
        cache[:, :256] = rng.integers(0, 256, (groups, 256), np.uint8)
        cache[:, 256:288] = rng.integers(0x38, 0x48, (groups, 32), np.uint8)  # e4m3 from 1/16 to 1/4
        # Row t may pick places 0 to t at either start. Others are none.
        picks = np.floor(rng.uniform(0, 1, (rows, 512)) * np.arange(1, rows + 1)[:, None]).astype(np.int32)
        picks[rng.uniform(size=picks.shape) < 0.1] = -1
        rooms = dict(valid=np.ones(rows, np.uint8), angles=np.concatenate((np.cos(phase), np.sin(phase)), 1).astype(np.float32),
                     window=half(rows, 512), query=half(rows, 16, 512), sink=rng.normal(0, 1, 16).astype(np.float32))
        if ratio:
            rooms |= dict(chosen=picks, cache=cache)
        given = {name: Room(card, value) for name, value in rooms.items()} | ({} if ratio else dict(chosen=None, cache=None))
        full = Room(card, half(256, 512) * np.float16(8))
        found = {}
        for name, at, ring in (("first in the chat", 0, full), ("by itself", start, None), ("behind others", start, full)):
            scores, output = Room(card, np.full((rows, 16, 640), 7, np.float32)), Room(card, np.full((rows, 16, 512), 7, np.float16))
            attn.door("latent_prompt_read", rows=rows, keep=rows, groups=groups, ratio=ratio or 1, ring=ring, scores=scores, output=output,
                      positions=Room(card, np.arange(at, at + rows, dtype=np.uint64)), **given)()
            card.wait()
            found[name] = scores.get(), output.get()
        (score, value), alone, behind = found.values()
        assert np.isfinite(value).all() and np.ptp(value) > 0
        same("scores", alone[0], score)
        same("answers", alone[1], value)
        same("answers from row 127 on", behind[1][127:], value[127:])
        changed = (behind[1][:127] != value[:127]).any((1, 2))
        assert changed.all(), f"{(~changed).sum()} of the first rows never looked at the ring"
        print(f"{rows} rows at {start}, {'with' if ratio else 'without'} picks: equal to the last bit")


if __name__ == "__main__":
    main()
