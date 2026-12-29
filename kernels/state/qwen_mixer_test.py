# SPDX-License-Identifier: Apache-2.0
"""qwen_mixer_test.py LIBS CAPTURE PACKS [OLDLIBS]: the mixer of a Qwen4 round over four cards, on real weights, streams and expert sums.

One card plays the four ranks one after the other (links/tests/qwen_letters.py): the others' words are first as FP64 has them, then as the
other ranks really said them in the lap before; so the last lap is what four cards do. All is held against FP64: the streams may be off by what the
halves of the sums cost, the rows by little more than one rounding, and nothing by more than the mixer before it, if OLDLIBS has that: it reads
all of both matrices and gets its sums as FP32. Also: a row has the same bits with one
row and with eight; all four posts get the same words; every page works, and is left as the next turns need it."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

KERNELS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(KERNELS / p) for p in ("test", "links/tests", "experts/test")]
from card import Card, Kind, Room  # noqa: E402
from qwen_letters import CARDS, FLOAT, HALF, HIDDEN, ROWS, STREAMS, Rank, Said, alike, errors, mixed, quarters, rounded, same, sigmoid, told  # noqa: E402
from qwen_moe import Pack, expected, mixer  # noqa: E402


class Mixer(Rank):
    def __init__(self, card: Card, state: Kind, rank: int, wide: np.ndarray, gains: np.ndarray, w: dict[str, Room], half: dict[str, Room] | None = None) -> None:
        super().__init__(card, rank, wide, gains)
        self.kind, self.w, self.half = state, w, half

    def run(self, rows: int, page: int, others: Said) -> Said:
        door = self.kind.door("qwen_mixer", rank=self.rank, rows=rows, incoming=int("sums" in others), state=self.state, work=self.work, **self.names(), **self.has,
                              **self.w, **(self.half or {"seen": None, "matrix": None}))
        return self.go(door, rows, page, others, self.half is not None)


def laps(ranks: list[Mixer], others: Said) -> list[Said]:
    for lap in range(4):  # the sums are known behind the first lap, the narrow side behind the second, the rows behind the third
        said = [r.run(ROWS, lap % 3, others) for r in ranks]
        others = {k: np.stack([s[k] for s in said]) if k in said[0] else v for k, v in others.items()}
    alike(said)
    for r in ranks:
        for rows in range(ROWS, 0, -1):
            few = r.run(rows, rows % 3, others)
            assert all(same(few[k], said[r.rank][k][:rows]) for k in few), f"rank {r.rank}: with {rows} rows other bits than with eight"
    return said


def right(card: Card, state: Kind, old: Kind | None, wide: np.ndarray, gains: np.ndarray, parts: np.ndarray, w: dict[str, np.ndarray]) -> None:
    want = mixed(wide, gains, parts.sum(0), w)
    rooms = {k: Room(card, v) for k, v in w.items()}
    ranks = [Mixer(card, state, r, wide, gains, rooms) for r in range(CARDS)]
    new = laps(ranks, {**told(want), "sums": parts.astype(HALF)})[0]
    print("four ranks alike, rows 8 to 1 with the same bits, all pages", flush=True)
    alone = mixed(wide, gains, np.zeros((ROWS, HIDDEN)), w)
    none = [r.run(ROWS, 2, told(alone)) for r in ranks]
    assert all(same(n["wide"], wide) for n in none), "without sums the streams stay as they are"
    print("without sums: error of the hidden rows {:.3e}, largest {:.3e}".format(*errors(np.concatenate([n["hidden"] for n in none], 1), alone["hidden"])))
    ours = {"wide": new["wide"], "hidden": new["all"], "gain": new["next"]}
    wants = {"wide": want["wide"], "hidden": want["hidden"], "gain": 2 * sigmoid(.25 * want["gain"])}
    before = today(card, old, wide, gains, parts, rooms) if old else ours
    halves = wide.astype(np.float64) + gains.astype(np.float64)[..., None] * parts.astype(HALF).astype(np.float64).sum(0)[:, None]
    most = {"wide": 1.02 * errors(halves, wants["wide"])[0], "hidden": rounded(wants["hidden"]), "gain": 2.0**-12}
    for k in ours:
        a, b = errors(ours[k], wants[k]), errors(before[k], wants[k])
        print(f"{k:7} error {a[0]:.3e} of the whole, largest {a[1]:.3e}" + (f"; today's {b[0]:.3e}, {b[1]:.3e}" if old else ""), flush=True)
        assert a[0] <= min(b[0] * 1.02, most[k]), f"{k}: an error of {a[0]:.3e}"
    for r in rooms.values():
        r.get()


def behind(card: Card, state: Kind, wide: np.ndarray, gains: np.ndarray, seen: np.ndarray, matrix: np.ndarray, w: dict[str, np.ndarray]) -> None:
    """With a half layer's last matrix in the same launch."""
    parts = np.stack([a.astype(np.float64) @ b.astype(np.float64).T for a, b in zip(quarters(seen), quarters(matrix))])
    want = mixed(wide, gains, parts.sum(0), w)
    rooms, whole = {k: Room(card, v) for k, v in w.items()}, Room(card, matrix)
    ranks = [Mixer(card, state, r, wide, gains, rooms, {"seen": Room(card, np.ascontiguousarray(a)), "matrix": whole}) for r, a in enumerate(quarters(seen))]
    said = laps(ranks, {**told(want), "sums": parts.astype(HALF)})
    sums = np.stack([s["sums"] for s in said]).astype(np.float64).sum(0)
    off, rows = errors(sums, parts.sum(0))[0], errors(said[0]["all"], want["hidden"])
    print(f"behind a matrix: four ranks alike, rows 8 to 1 with the same bits; error of the sums {off:.3e}, of the hidden rows {rows[0]:.3e}, largest {rows[1]:.3e}", flush=True)
    assert off <= rounded(parts.sum(0)) and rows[0] <= rounded(want["hidden"]), "behind a matrix: too far off"
    whole.get()


def today(card: Card, old: Kind, wide: np.ndarray, gains: np.ndarray, parts: np.ndarray, rooms: dict[str, Room]) -> Said:
    most = 64
    mail = np.zeros(most * (768 + CARDS * 4096), np.uint8)
    words = mail[most * 768 :].view(np.uint32).reshape(2, CARDS, most, 256, 2)
    words[0, :, :, :, 0], words[0, :, :, :, 1] = parts.astype(FLOAT).view(np.uint32).reshape(CARDS, most, 256), 1
    mails = [Room(card, mail)] + [Room(card, np.zeros(16, np.uint8)) for _ in range(CARDS - 1)]
    got = {"wide": Room(card, wide), "gain": Room(card, gains), "hidden": Room(card, np.zeros((ROWS, HIDDEN), HALF))}
    state = Room(card, np.zeros(256, np.uint8))
    old.door("qwen_mix", rank=0, cards=CARDS, most=most, columns=1024, state=state, **{f"mail{k}": m for k, m in enumerate(mails)}, rows=ROWS,
             wide=got["wide"], hidden=got["hidden"], gains=got["gain"], scratch=Room(card, np.zeros((ROWS, 8448), FLOAT)), **rooms)()
    card.wait()
    assert not state.get().any(), "a fault"
    return {k: v.get() for k, v in got.items()}


if __name__ == "__main__":
    capture, folder = Path(sys.argv[2]), Path(sys.argv[3])
    x = np.fromfile(capture / "experts_route.hidden.in", HALF).reshape(ROWS, HIDDEN)
    packs = [Pack(folder / f"rank{r}.hpk") for r in range(CARDS)]
    parts = np.array(expected(packs, 1, x)[1])
    wide = np.fromfile(capture / "state_inject.wide.in", FLOAT).reshape(ROWS, STREAMS, HIDDEN)
    gains = np.fromfile(capture / "state_inject.gains.in", FLOAT).reshape(ROWS, STREAMS)
    card = Card(0)
    print(card.name, flush=True)
    libs = [Kind(card, Path(p), "state") for p in sys.argv[1:2] + sys.argv[4:5]]
    right(card, libs[0], libs[1] if len(libs) > 1 else None, wide, gains, parts, mixer(packs[0], "layers.2.attn_hyper_connection"))
    seen = np.fromfile(capture / "state_delta.output.out", HALF).reshape(ROWS, 4096)
    behind(card, libs[0], wide, gains, seen, np.ascontiguousarray(packs[0].half("layers.1.linear_attn.out_proj.weight")), mixer(packs[0], "layers.1.mlp_hyper_connection"))
