# SPDX-License-Identifier: Apache-2.0
"""qwen_sift_wide.py LIBS DATA [--times]: wide one-card greedy sift for up to 64 rows,
held bit-exact against head_greedy_half and head_qwen_sift_one, and timed against ceil(rows/16) x head_qwen_sift_one."""
from __future__ import annotations

import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

KERNELS = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(KERNELS / p) for p in ("test", "links/tests", "experts/test", "head/test")]
from card import Card, Kind, Room  # noqa: E402
from head_guess import encode, in_full  # noqa: E402
from qwen_letters import FLOAT, HALF, HIDDEN, MOST, same  # noqa: E402
from qwen_moe import Pack, record  # noqa: E402
from qwen_sift_one import BLOCKS, COLUMNS, ORDER, POST, WORDS, coded, greedy_scores, hard, last_rows  # noqa: E402


def coded_fast(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t0 = time.monotonic()
    ordered = matrix[ORDER]
    chunks = np.array_split(ordered, 8, axis=0)
    with ThreadPoolExecutor(8) as pool:
        parts = list(pool.map(lambda c: encode(c, 6), chunks))
    codes = np.concatenate([p[0] for p in parts], axis=0)
    scales = np.concatenate([p[1] for p in parts], axis=0)
    print(f"encoded 248320 words in {time.monotonic() - t0:.1f}s", flush=True)
    return matrix.copy(), codes, scales

TIME_COUNTS = (16, 17, 24, 32, 48, 64)


def parse_work_bytes() -> int:
    text = (KERNELS / "head/doors.def").read_text()
    m = re.search(r"door qwen_sift_wide_one\b.*?(?=\ndoor |\Z)", text, re.S)
    assert m, "qwen_sift_wide_one not found in head/doors.def"
    wm = re.search(r"\bwork\s+work\s+u8\s+\[(\d+)\]", m.group(0))
    assert wm, "work size not found in qwen_sift_wide_one"
    return int(wm.group(1))


class WideHead:
    def __init__(self, card: Card, kind: Kind, matrix: np.ndarray, codes: np.ndarray, scales: np.ndarray, work_bytes: int) -> None:
        self.card, self.kind = card, kind
        self.on = {
            "matrix": Room(card, matrix),
            "codes": Room(card, codes.reshape(COLUMNS, -1)),
            "scales": Room(card, scales),
        }
        self.work = Room(card, np.full(work_bytes, 0x5A, np.uint8))
        self.post = Room(card, np.zeros(POST.itemsize, np.uint8))
        self.state = Room(card, np.zeros(256, np.uint8))

    def free(self) -> None:
        for r in (*self.on.values(), self.work, self.post, self.state):
            r.free()

    def run_wide(self, rows: np.ndarray, live: int = WORDS) -> np.ndarray:
        n = len(rows)
        inp = Room(self.card, rows)
        best = Room(self.card, np.full(n, 12345, np.int32))
        self.kind.door("qwen_sift_wide_one", rows=n, columns=live, state=self.state, work=self.work, input=inp, best=best, **self.on)()
        self.card.wait()
        assert not self.state.get().any(), f"wide fault {self.state.get().view(np.uint32)[0]}"
        out = best.get()
        inp.free()
        best.free()
        return out

    def run_old(self, rows: np.ndarray, live: int = WORDS) -> np.ndarray:
        n = len(rows)
        inp = Room(self.card, rows)
        best = Room(self.card, np.full(n, 12345, np.int32))
        for at in range(0, n, MOST):
            c = min(MOST, n - at)
            self.kind.door(
                "qwen_sift_one",
                rows=c,
                columns=live,
                state=self.state,
                post=self.post,
                input=inp.at + at * HIDDEN * 2,
                best=best.at + at * 4,
                **self.on,
            )()
        self.card.wait()
        assert not self.state.get().any(), f"old fault {self.state.get().view(np.uint32)[0]}"
        out = best.get()
        inp.free()
        best.free()
        return out


def expected_winners(full: np.ndarray, live: int = WORDS) -> np.ndarray:
    out = np.empty(len(full), np.int32)
    for i in range(len(full)):
        row = full[i]
        out[i] = -1 if not np.isfinite(row).all() else int(row[:live].argmax())
    return out


def check_refusals(head: WideHead, rows: np.ndarray) -> None:
    inp = Room(head.card, rows[:64])
    best = Room(head.card, np.zeros(64, np.int32))
    for label, kw in (
        ("rows=0", {"rows": 0, "columns": WORDS}),
        ("rows=65", {"rows": 65, "columns": WORDS}),
        ("columns=79", {"rows": 16, "columns": 79}),
    ):
        try:
            head.kind.door("qwen_sift_wide_one", state=head.state, work=head.work, input=inp, best=best, **head.on, **kw)()
            raise AssertionError(f"expected refusal for {label}")
        except RuntimeError:
            pass
    inp.free()
    best.free()


def run_timing_half(card: Card, kind: Kind, rows: np.ndarray, on: dict[str, Room], work_bytes: int, check_only: bool) -> None:
    hidden = Room(card, rows[:64])
    work = Room(card, np.full(work_bytes, 0xA5, np.uint8))
    post = Room(card, np.zeros(POST.itemsize, np.uint8))
    state = Room(card, np.zeros(256, np.uint8))
    best_old = Room(card, np.zeros(64, np.int32))
    best_new = Room(card, np.zeros(64, np.int32))

    pairs = []
    for n in TIME_COUNTS:
        old_steps = [
            kind.door(
                "qwen_sift_one",
                rows=min(MOST, n - at),
                columns=WORDS,
                state=state,
                post=post,
                input=hidden.at + at * HIDDEN * 2,
                best=best_old.at + at * 4,
                **on,
            )
            for at in range(0, n, MOST)
        ]
        new_steps = [
            kind.door(
                "qwen_sift_wide_one",
                rows=n,
                columns=WORDS,
                state=state,
                work=work,
                input=hidden,
                best=best_new,
                **on,
            )
        ]
        pairs.append((n, record(card, old_steps), record(card, new_steps)))

    if check_only:
        for n, go_old, go_new in pairs:
            best_old.put(np.full(64, -77, np.int32))
            best_new.put(np.full(64, -88, np.int32))
            card.microseconds(go_old, 1)
            card.microseconds(go_new, 1)
            card.wait()
            assert not state.get().any(), f"timing-check fault at {n}r"
            bo, bn = best_old.get()[:n], best_new.get()[:n]
            assert np.array_equal(bo, bn), f"timing-check mismatch at {n}r: {bo} != {bn}"
        print(f"timing-half check lap PASS ({len(pairs)} row counts)", flush=True)
    else:
        print("rows  old_sift_us  wide_sift_us  delta_us  speedup  wins", flush=True)
        for n, go_old, go_new in pairs:
            o_t, w_t = [], []
            for lap in range(13):
                card.wait()
                time.sleep(0.004)
                if lap % 2 == 0:
                    t_old = card.microseconds(go_old, 1)
                    card.wait()
                    time.sleep(0.004)
                    t_new = card.microseconds(go_new, 1)
                else:
                    t_new = card.microseconds(go_new, 1)
                    card.wait()
                    time.sleep(0.004)
                    t_old = card.microseconds(go_old, 1)
                if lap >= 1:
                    o_t.append(t_old)
                    w_t.append(t_new)
            assert not state.get().any(), f"timing fault at {n}r"
            o, w = np.array(o_t), np.array(w_t)
            mo, mw = float(np.median(o)), float(np.median(w))
            wins = int((w < o).sum())
            print(f"{n:4d}  {mo:11.2f}  {mw:12.2f}  {mw - mo:+8.2f}  {mo / mw:6.2f}x  {wins:2d}/{len(o)}  (old {o.min():.1f}..{o.max():.1f}, wide {w.min():.1f}..{w.max():.1f})", flush=True)

    for r in (hidden, work, post, state, best_old, best_new):
        r.free()


def check_all(libs: Path, data: Path) -> None:
    work_bytes = parse_work_bytes()
    card = Card(0)
    print(card.name, flush=True)
    kind = Kind(card, libs, "head")
    pack = Pack(data / "tp1/rank0.hpk")
    rows = last_rows(data / "hf.npz", pack)
    matrix = np.array(pack.half("lm_head.weight"))
    base = coded_fast(matrix)
    head = WideHead(card, kind, *base, work_bytes)
    full = greedy_scores(card, kind, head.on["matrix"], rows)
    for r in (0, 77):
        assert same(full[r], in_full(rows[r], matrix)), "greedy_half mismatch vs numpy"
    want_all = expected_winners(full)

    for n in (1, 8, 9, 16, 17, 24, 32, 33, 48, 49, 64):
        sub = rows[:n]
        got = head.run_wide(sub)
        old = head.run_old(sub)
        assert np.array_equal(got, want_all[:n]), f"wide mismatch vs full at {n}r"
        assert np.array_equal(got, old), f"wide mismatch vs old at {n}r"
    # Second slice of 64 rows + reversed order
    got2 = head.run_wide(rows[64:128])
    assert np.array_equal(got2, want_all[64:128]), "wide mismatch on rows 64..128"
    rev = rows[:64][::-1].copy()
    assert np.array_equal(head.run_wide(rev), want_all[:64][::-1]), "wide mismatch on reversed 64r"
    print("real rows 1..64 exact vs greedy_half and qwen_sift_one", flush=True)

    check_refusals(head, rows)
    print("refusals PASS", flush=True)

    # Check lap of timing half on real weights before mutating matrix for hard cases
    run_timing_half(card, kind, rows, head.on, work_bytes, check_only=True)

    # Hard adversarial cases: single, 32r, 48r, 64r (including NaN/Inf/zeros mixed with real rows)
    more, silent, names = hard(matrix, rows)
    head.free()
    base = coded(matrix, silent, base)
    head = WideHead(card, kind, *base, work_bytes)
    batch64 = np.concatenate([more, rows[: 64 - len(more)]])
    full64 = greedy_scores(card, kind, head.on["matrix"], batch64)
    want64 = expected_winners(full64)
    for i, name in enumerate(names):
        got = head.run_wide(batch64[i : i + 1])
        assert int(got[0]) == int(want64[i]), f"hard single '{name}': got {got[0]}, want {want64[i]}"
    for n in (32, 48, 64):
        got = head.run_wide(batch64[:n])
        old = head.run_old(batch64[:n])
        assert np.array_equal(got, want64[:n]), f"hard batch {n}r mismatch vs full"
        assert np.array_equal(got, old), f"hard batch {n}r mismatch vs old"
    print(f"hard adversarial cases ({len(names)} cases, single + 32/48/64r batches) PASS", flush=True)
    head.free()
    print("PASS")


def bench(libs: Path, data: Path) -> None:
    work_bytes = parse_work_bytes()
    card = Card(0)
    print(card.name, flush=True)
    kind = Kind(card, libs, "head")
    pack = Pack(data / "tp1/rank0.hpk")
    rows = last_rows(data / "hf.npz", pack)
    matrix = np.array(pack.half("lm_head.weight"))
    _, codes, scales = coded_fast(matrix)
    on = {
        "matrix": Room(card, matrix),
        "codes": Room(card, codes.reshape(COLUMNS, -1)),
        "scales": Room(card, scales),
    }
    run_timing_half(card, kind, rows, on, work_bytes, check_only=False)
    for r in on.values():
        r.free()


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--times"]
    do_times = "--times" in sys.argv[1:]
    libs, data = Path(args[0]), Path(args[1])
    if do_times:
        bench(libs, data)
    else:
        check_all(libs, data)
