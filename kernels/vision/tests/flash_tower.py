# SPDX-License-Identifier: Apache-2.0
"""flash_tower.py LIBS PICTURES.HPK REFERENCES [NAME...] [--spoil cells|turn|norm|line] [--times]: DeepSeek's tower on one card, against the maker's code.

REFERENCES is what deepseek_reference.py wrote: of each picture the rows of its cells as the maker's code has them in FP32 and in the BF16 it is run in. The tower runs here twice, once with
all patches on one card and once shared out as on the four cards of a board, one share after the other: both must give the same bits. Then, row by row, the distance to FP32 by the row's own
length: in the mean and in the worst row it may be no larger than BF16's. --spoil breaks one thing, and the comparison has to fail: two cells changed about, lines and columns changed about
in the turning, a missing last norm, a missing new line. --times: how long the tower takes, only on a V100."""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[2] / "test"))
from card import Card, Kind, Room  # noqa: E402

BLOCKS, WIDTH, TEXT = 32, 1024, 5120
SPOIL = sys.argv[sys.argv.index("--spoil") + 1] if "--spoil" in sys.argv else None


def same(what: str, got: np.ndarray, want: np.ndarray) -> None:
    differ = np.flatnonzero((got != want).any(axis=1))
    if len(differ):
        raise AssertionError(f"{what}: {len(differ)} of {len(got)} rows differ, the first is {differ[0]}")


class Weights:
    """The tensors of a pack's file for pictures, on the card."""

    def __init__(self, card: Card, path: Path) -> None:
        self.file = np.memmap(path, np.uint8, "r")
        assert bytes(self.file[:8]) == b"HONEYPK\0"
        size = int.from_bytes(bytes(self.file[12:16]), "little")
        self.head = json.loads(bytes(self.file[24 : 24 + size]))
        begin = (size + 24 + (1 << 21) - 1) & -(1 << 21)
        self.rooms = {t["name"]: Room(card, np.array(self.file[begin + t["offset"] : begin + t["offset"] + t["bytes"]]).view(np.float16).reshape(t["shape"]))
                      for t in self.head["tensors"] if t["layout"] == "fp16"}

    def __getitem__(self, name: str) -> Room:
        return self.rooms[name]


def angles(places: int) -> np.ndarray:
    turns = np.arange(places, dtype=np.float32)[:, None] * (1.0 / 10000.0 ** (np.arange(0, 32, 2, dtype=np.float32) / 32)).astype(np.float32)
    return np.stack([np.cos(turns), np.sin(turns)], 1).astype(np.float32)


class Tower:
    """One picture on `cards` cards, all of whose memories are in this one."""

    def __init__(self, card: Card, doors: Kind, weights: Weights, patches: np.ndarray, lines: int, columns: int, cards: int) -> None:
        self.card, self.cards = card, cards
        n, down, across = lines * columns, (lines + 2) // 3, (columns + 2) // 3
        self.taken = down * (across + 1) + 2
        self.rooms: list[Room] = []
        w, steps = weights, []
        turned = angles(max(lines, columns))
        if SPOIL == "turn":
            turned = turned[:, :, ::-1].copy()

        def room(shape: tuple[int, ...], kind: type, value: float = np.nan) -> Room:
            self.rooms.append(Room(card, np.full(shape, value, kind)))
            return self.rooms[-1]

        def given(values: np.ndarray) -> Room:
            self.rooms.append(Room(card, np.ascontiguousarray(values)))
            return self.rooms[-1]

        def door(name: str, **fields: object) -> None:
            steps.append((name, doors.door(name, **fields)))

        parts = [(n * r // cards, n * (r + 1) // cards) for r in range(cards)]
        cells = [(down * across * r // cards, down * across * (r + 1) // cards) for r in range(cards)]
        angle = given(turned)
        ranks = []
        for first, end in parts:
            own = end - first
            ranks.append(dict(rows=own, first=first, input=given(patches[first:end]), past=room((own, WIDTH), np.float32), row=room((own, WIDTH), np.float16), q=room((own, 16, 64), np.float16),
                              seen=room((own, WIDTH), np.float16), mid=room((own, 2816), np.float16)))
        kv = [room((n, 2, 16, 64), np.float16) for _ in ranks]
        last = [room((n, WIDTH), np.float16) for _ in ranks]
        self.kept = [room((self.taken, TEXT), np.float16) for _ in ranks]

        def all_of(name: str, copies: list[Room]) -> dict[str, Room | None]:
            return {f"{name}{i}": copies[i] if i < cards else None for i in range(4)}

        def per_rank():
            return ((r, x["rows"], x["first"], x) for r, x in enumerate(ranks) if x["rows"])

        for r, own, first, x in per_rank():
            door("flash_patch", rows=own, input=x["input"], weight=w["vision.patch_embed.proj.weight"], bias=w["vision.patch_embed.proj.bias"], past=x["past"])
        for i in range(BLOCKS):
            b = f"vision.blocks.{i}."
            for r, own, first, x in per_rank():
                door("flash_center", rows=own, first=0, all=own, past=x["past"], weight=w[b + "norm1.weight"], out0=x["row"], out1=None, out2=None, out3=None)
                door("flash_split", rows=own, first=first, all=n, columns=columns, places=max(lines, columns), input=x["row"], weight=w[b + "attn.wqkv.weight"], bias=w[b + "attn.wqkv.bias"],
                     angles=angle, q=x["q"], **all_of("kv", kv))
            for r, own, first, x in per_rank():
                door("flash_attend", rows=own, all=n, q=x["q"], kv=kv[r], output=x["seen"])
                door("flash_add", rows=own, width=WIDTH, factor=1.0, input=x["seen"], weight=w[b + "attn.wo.weight"], bias=w[b + "attn.wo.bias"], past=x["past"])
                door("flash_center", rows=own, first=0, all=own, past=x["past"], weight=w[b + "norm2.weight"], out0=x["row"], out1=None, out2=None, out3=None)
                door("flash_gate", rows=own, factor=1 / 16, input=x["row"], weight=w[b + "mlp.w1.weight"], output=x["mid"])
                door("flash_add", rows=own, width=2816, factor=16.0, input=x["mid"], weight=w[b + "mlp.w2.weight"], bias=None, past=x["past"])
        for r, own, first, x in per_rank():
            ones = given(np.ones(WIDTH, np.float16))
            door("flash_center", rows=own, first=first, all=n, past=x["past"], weight=ones if SPOIL == "norm" else w["vision.norm.weight"], **all_of("out", last))
        for r, (begin, end) in enumerate(cells):
            if own := end - begin:
                cell, wide = room((own, 9216), np.float16), room((own, TEXT), np.float16)
                door("flash_cells", cells=own, first=begin, lines=lines, columns=columns, input=last[r], output=cell)
                door("flash_widen", rows=own, input=cell, weight=w["aligner.w1.weight"], bias=w["aligner.w1.bias"], output=wide)
                door("flash_rows", rows=own, first=begin, across=across, taken=self.taken, input=wide, weight=w["aligner.w2.weight"], bias=w["aligner.w2.bias"], **all_of("out", self.kept))
        for r in range(cards):
            door("flash_frame", lines=down, across=across, start=w["image_start"], line=w["image_newline"], end=w["image_end"], output=self.kept[r])
        self.steps = steps

    def run(self) -> None:
        for _, step in self.steps:
            step()

    def times(self, name: str, cards: int) -> None:
        """All launches together, then those of each door by themselves. Shared out on one card all shares follow one another: a card of four has a quarter of it, and the ways between them."""
        whole = [self.card.microseconds(self.run, 1) / 1000 for _ in range(4)][1:]
        parts = {}
        for door in dict.fromkeys(door for door, _ in self.steps):
            mine = [step for d, step in self.steps if d == door]
            parts[door] = self.card.microseconds(lambda: [step() for step in mine], 1) / 1000 / cards
        print(f"{name}: {self.taken} rows, shares of {cards}: {min(whole) / cards:.1f} to {max(whole) / cards:.1f} ms a share; "
              + ", ".join(f"{door.removeprefix('flash_')} {ms:.2f}" for door, ms in parts.items()), flush=True)

    def rows(self) -> np.ndarray:
        """What every card keeps of the picture, once: all have the same."""
        self.card.wait()
        first = self.kept[0].get()
        for i, other in enumerate(self.kept[1:]):
            same(f"card {i + 1} and card 0", other.get().view(np.uint16), first.view(np.uint16))
        return first

    def free(self) -> None:
        for room in self.rooms:
            room.free()


def main() -> None:
    names = [a for i, a in enumerate(sys.argv[4:], 4) if not a.startswith("--") and sys.argv[i - 1] != "--spoil"]
    libraries, pack, references = map(Path, sys.argv[1:4])
    card = Card(0)
    doors, weights = Kind(card, libraries, "vision"), Weights(card, pack)
    print(card.name, "-", len(weights.rooms), "weights", flush=True)
    failed = []
    for name in names or sorted(p.name for p in references.iterdir() if (p / "half16").exists()):
        folder = references / name
        lines, columns = map(int, (folder / "grid").read_text().split())
        down, across = (lines + 2) // 3, (columns + 2) // 3
        patches = np.fromfile(folder / "patches", np.uint8).reshape(lines * columns, 588)
        whole = Tower(card, doors, weights, patches, lines, columns, 1)
        whole.run()
        rows = whole.rows()
        if "--times" in sys.argv:
            assert "V100" in card.name, "times only on a V100"
            whole.times(name, 1)
        whole.free()
        shared = Tower(card, doors, weights, patches, lines, columns, 4)
        shared.run()
        same(f"{name}: shared by four cards and on one", shared.rows().view(np.uint16), rows.view(np.uint16))
        if "--times" in sys.argv:
            shared.times(name, 4)
        shared.free()
        rows = rows.astype(np.float64)
        if SPOIL == "cells":
            rows[[1, 2]] = rows[[2, 1]]
        if SPOIL == "line":
            rows[across + 1] = rows[across]
        stride = across + 1
        marks = {"image_start": [0], "image_newline": [stride * (i + 1) for i in range(down)], "image_end": [down * stride + 1]}
        for mark, places in marks.items():
            same(f"{name}: {mark}", rows[places], np.repeat(weights[mark].get().astype(np.float64).reshape(1, TEXT), len(places), 0))
        ours = np.delete(rows, sum(marks.values(), []), 0)
        exact, theirs = (np.fromfile(folder / kind, "<f4").reshape(-1, TEXT).astype(np.float64) for kind in ("float", "half16"))
        assert ours.shape == exact.shape and np.isfinite(ours).all()
        off, half = (np.linalg.norm(x - exact, axis=1) / np.linalg.norm(exact, axis=1) for x in (ours, theirs))
        good = off.mean() <= half.mean() and off.max() <= half.max()
        print(f"{name}: {lines} by {columns} patches, {len(ours)} cells; off by {off.mean():.5f} in the mean and {off.max():.5f} in the worst row; "
              f"the maker's BF16 by {half.mean():.5f} and {half.max():.5f}: {'passes' if good else 'FAILS'}", flush=True)
        if not good:
            failed.append(name)
    if failed:
        raise SystemExit(f"failed: {', '.join(failed)}")
    if SPOIL:
        raise SystemExit(f"INCONCLUSIVE: nothing noticed the spoiled {SPOIL}")


if __name__ == "__main__":
    main()
