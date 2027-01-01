# SPDX-License-Identifier: Apache-2.0
"""qwen_sift_one.py LIBS DATA [--times]: the next word of up to sixteen rows on one card by six-bit codes, held against head_greedy_half and numpy."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

KERNELS = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(KERNELS / p) for p in ("test", "links/tests", "experts/test")]
from card import Card, Kind, Room  # noqa: E402
from head_guess import encode, in_full  # noqa: E402
from qwen_letters import FLOAT, HALF, HIDDEN, MOST, ROWS, mixed, same  # noqa: E402
from qwen_moe import Pack, record  # noqa: E402

WORDS, COLUMNS, BLOCKS, QUARTERS = 248077, 248320, 80, 4
OWN = COLUMNS // BLOCKS // QUARTERS
assert OWN == 776 and BLOCKS * QUARTERS * OWN == COLUMNS

PAGE = np.dtype([("bars", FLOAT, (QUARTERS, MOST, BLOCKS)), ("scores", FLOAT, (MOST, BLOCKS)), ("words", np.uint32, (MOST, BLOCKS))])
POST = np.dtype([("turn", np.uint32), ("through", np.uint32), ("spare", np.uint32, 62), ("pages", PAGE, 2)])
assert POST.itemsize == 61696

# [block][quarter][own] -> word id: every quarter strides by 320 across the whole vocabulary.
ORDER = (np.arange(BLOCKS)[:, None, None] + BLOCKS * (np.arange(OWN)[None, None, :] * QUARTERS + np.arange(QUARTERS)[None, :, None])).ravel()
PLACE = np.argsort(ORDER)
assert len(ORDER) == COLUMNS and np.array_equal(np.sort(ORDER), np.arange(COLUMNS))


def last_rows(file: Path, pack: Pack) -> np.ndarray:
    wide = np.load(file)["rows"][3].reshape(-1, 4, HIDDEN).astype(FLOAT)
    w = {
        "norm": pack.half("hyper_connection_mixer.hc_norm.weight").reshape(4, HIDDEN),
        "down": pack.half("hyper_connection_mixer.input_mix_weight_down.weight").reshape(256, 8192),
        "up": pack.half("hyper_connection_mixer.input_mix_weight_up.weight").reshape(8192, 256),
        "block": np.zeros((4, 8192), HALF),
    }
    return mixed(wide, np.zeros((len(wide), 4), FLOAT), np.zeros((len(wide), HIDDEN)), w)["hidden"].astype(HALF)


def coded(matrix: np.ndarray, silent: tuple[int, ...] = (), before: tuple[np.ndarray, ...] | None = None) -> tuple[np.ndarray, ...]:
    if before is None:
        return matrix.copy(), *encode(matrix[ORDER], 6)
    old, codes, scales = before
    strips = np.unique(PLACE[(matrix != old).any(1)] // 8)
    words = ORDER[(strips[:, None] * 8 + np.arange(8)).ravel()]
    codes[strips], scales[PLACE[words]] = encode(matrix[words], 6, tuple(int(np.flatnonzero(words == w)[0]) for w in silent))
    return matrix, codes, scales


def greedy_scores(card: Card, kind: Kind, matrix_room: Room, rows: np.ndarray) -> np.ndarray:
    out = []
    for at in range(0, len(rows), ROWS):
        some = rows[at : at + ROWS]
        room = Room(card, np.full((len(some), COLUMNS), 7, FLOAT))
        best = Room(card, np.zeros(len(some), np.int32))
        kind.door("greedy_half", rows=len(some), columns=COLUMNS, first=0, input=Room(card, some), matrix=matrix_room, scores=room, best=best)()
        card.wait()
        out.append(room.get())
        room.free()
        best.free()
    return np.concatenate(out)


class OneHead:
    def __init__(self, card: Card, kind: Kind, matrix: np.ndarray, codes: np.ndarray, scales: np.ndarray) -> None:
        self.card, self.kind = card, kind
        self.on = {
            "matrix": Room(card, matrix),
            "codes": Room(card, codes.reshape(COLUMNS, -1)),
            "scales": Room(card, scales),
        }
        self.post = Room(card, np.zeros(POST.itemsize, np.uint8))
        self.state = Room(card, np.zeros(256, np.uint8))
        self.turn = 0

    def free(self) -> None:
        for r in (*self.on.values(), self.post, self.state):
            r.free()

    def run(self, rows: np.ndarray, live: int = WORDS) -> np.ndarray:
        n, page = len(rows), self.turn % 2
        mine = np.zeros(1, POST)
        mine["turn"] = self.turn
        for key in PAGE.names:
            mine["pages"][key][0, 1 - page] = 3
        self.post.put(mine.view(np.uint8))
        inp = Room(self.card, rows)
        best = Room(self.card, np.full(n, 12345, np.int32))
        self.kind.door("qwen_sift_one", rows=n, columns=live, state=self.state, post=self.post, input=inp, best=best, **self.on)()
        self.card.wait()
        assert not self.state.get().any(), f"fault {self.state.get().view(np.uint32)[0]}"
        self.turn += 1
        post = self.post.get().view(POST)[0]
        assert (int(post["turn"]), int(post["through"])) == (self.turn, 0) and not post["spare"].any(), "bad counts"
        for key in PAGE.names:
            assert not post["pages"][key][1 - page].any(), f"old page {key} not cleared"
        out = best.get()
        inp.free()
        best.free()
        return out


def check_rows(head: OneHead, rows: np.ndarray, full: np.ndarray, sizes: tuple[int, ...]) -> int:
    done = 0
    while done < len(rows):
        for n in sizes:
            some = rows[done : done + n]
            if not len(some):
                break
            best = head.run(some)
            for i in range(len(some)):
                mine = full[done + i]
                want = -1 if not np.isfinite(mine).all() else int(mine[:WORDS].argmax())
                assert int(best[i]) == want, f"{len(some)} rows, row {done + i}: got {best[i]}, want {want}"
            done += len(some)
    return done


def hard(matrix: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, tuple[int, ...], list[str]]:
    out, names, dice = [], [], np.random.default_rng(5)
    real = rows.astype(FLOAT)

    def towards(row: np.ndarray, share: float) -> np.ndarray:
        noise = dice.standard_normal(HIDDEN, FLOAT)
        return (1.2 * (share * row / np.linalg.norm(row) + np.sqrt(1 - share * share) * noise / np.linalg.norm(noise))).astype(HALF)

    def put(what: np.ndarray, *words: int) -> None:
        for w in words:
            matrix[w] = what

    def row(name: str, x: np.ndarray) -> None:
        names.append(name)
        out.append(x.astype(HALF))

    put(towards(real[3], 0.6), 200123, 100000, 62080 + 7, 62080 + 7 + 80, 62080 + 7 + 8 * 80, 190000)
    row("equal words across quarters, strips and blocks", real[3])
    put(towards(real[4], 0.5), *range(70000, 73000))
    row("3,000 equal words", real[4])
    put(towards(real[5], 0.6), 0)
    row("the first word", real[5])
    put(towards(real[6], 0.6), WORDS - 1)
    row("the last word", real[6])
    put(towards(real[7], 0.7), *range(WORDS, COLUMNS))
    row("words behind the last one would be the best", real[7])
    put(towards(real[8], 0.8), 40000)
    put(towards(real[8], 0.9), 130000)
    row("a word whose codes are all 0, better than a very good one", real[8])
    for x in real[14:].astype(np.float64):
        code = np.clip(np.rint(x / np.sqrt(np.square(x).mean()) * 7), -31, 31)
        code[np.abs(x).argmax()] = 31 * np.sign(x[np.abs(x).argmax()])
        more, at = code.copy(), np.flatnonzero((np.abs(code) > 3) & (np.abs(code) < 9))[0]
        more[at] += np.sign(x[at])
        low, high = code @ x / 256, more @ x / 256
        if HALF(low) == HALF(high) and HALF(high) + 1e-4 * np.linalg.norm(x) * np.linalg.norm(more / 256) < low:
            break
    else:
        raise AssertionError("no row for two words between which only half rounding stands")
    put(code / 256, 62080 + 100 * 80 + 5)
    put(more / 256, 62080 + 200 * 80 + 5)
    row("two words that are their codes, alike as halves", x)
    row("zeros", np.zeros(HIDDEN))
    row("subnormals", real[9] * 2.0**-16)
    row("large halves", np.sign(real[10]) * 65000)
    row("NaN", np.where(np.arange(HIDDEN) == 100, np.nan, real[11]))
    row("Inf", np.where(np.arange(HIDDEN) == 2047, np.inf, real[12]))
    row("against all words", -real[13])
    return np.array(out), (130000,), names


def check_all(libs: Path, data: Path) -> None:
    card = Card(0)
    print(card.name, flush=True)
    kind = Kind(card, libs, "head")
    pack = Pack(data / "tp1/rank0.hpk")
    rows = last_rows(data / "hf.npz", pack)
    matrix = np.array(pack.half("lm_head.weight"))
    base = coded(matrix)
    head = OneHead(card, kind, *base)
    full = greedy_scores(card, kind, head.on["matrix"], rows)
    for r in (0, 77):
        assert same(full[r], in_full(rows[r], matrix)), "greedy_half mismatch vs numpy"
    n = check_rows(head, rows, full, (16, 8, 1, 3, 12))
    print(f"{n} real rows exact on one card (1..16 rows)", flush=True)
    more, silent, names = hard(matrix, rows)
    head.free()
    base = coded(matrix, silent, base)
    head = OneHead(card, kind, *base)
    more = np.concatenate([more, rows[: MOST - len(more)]])
    full = greedy_scores(card, kind, head.on["matrix"], more)
    for i, name in enumerate(names):
        check_rows(head, more[i : i + 1], full[i : i + 1], (1,))
        print("right:", name, flush=True)
    check_rows(head, more, full, (16,))
    head.free()
    print("PASS")


def bench(libs: Path, data: Path) -> None:
    card = Card(0)
    print(card.name, flush=True)
    kind = Kind(card, libs, "head")
    pack = Pack(data / "tp1/rank0.hpk")
    rows = last_rows(data / "hf.npz", pack)
    matrix = np.array(pack.half("lm_head.weight"))
    _, codes, scales = coded(matrix)
    on = {"matrix": Room(card, matrix), "codes": Room(card, codes.reshape(COLUMNS, -1)), "scales": Room(card, scales)}
    hidden = Room(card, rows[:MOST])
    post = Room(card, np.zeros(POST.itemsize, np.uint8))
    state = Room(card, np.zeros(256, np.uint8))
    best = Room(card, np.zeros(MOST, np.int32))
    scores = Room(card, np.zeros((ROWS, COLUMNS), FLOAT))
    labels, goes = [], []
    for n in (1, 4, 8, 16):
        old_line = [kind.door("greedy_half", rows=min(ROWS, n - at), columns=COLUMNS, first=0, input=hidden.at + at * 4096, matrix=on["matrix"], scores=scores, best=best) for at in range(0, n, ROWS)]
        new_line = [kind.door("qwen_sift_one", rows=n, columns=WORDS, state=state, post=post, input=hidden, best=best, **on)]
        labels.extend([f"old greedy {n}r", f"new sift   {n}r"])
        goes.extend([record(card, old_line), record(card, new_line)])
    laps = []
    for _ in range(17):
        row = []
        for go in goes:
            card.wait()
            time.sleep(0.008)
            row.append(card.microseconds(go, 1))
        laps.append(row)
    laps = np.array(laps[1:])
    for i, name in enumerate(labels):
        print(f"{name:18} {np.median(laps[:, i]):7.1f} us ({laps[:, i].min():.1f} to {laps[:, i].max():.1f})", flush=True)
    assert not state.get().any(), "a fault"


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--times"]
    do_times = "--times" in sys.argv[1:]
    libs, data = Path(args[0]), Path(args[1])
    if do_times:
        bench(libs, data)
    else:
        check_all(libs, data)
