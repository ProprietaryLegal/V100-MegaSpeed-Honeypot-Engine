# SPDX-License-Identifier: Apache-2.0
"""Whole layers of Muse Glimmer, one after the other as a pass runs them: the reference's programs and ours by turns. Shows what a program
costs where it is used: behind another one that has filled the card's cache.

  replay.py NEW OLD [--card N] [--rows 1,2,...] [--before N,...] [--layers 8] [--laps 5] [--tall 513[,N]] [--prompt 65[,N]]

NEW as for beside.py. OLD is the reference's folder, or another one of ours: then two forms of our own kernels stand beside each other.
Every layer has weights of its own; of four layers three have a window. All launches of a pass stand in the queue before the first one starts.
--tall and --prompt: from how many rows on the multiplies and the attention for prompts are taken, not those for rounds; the second number is
for OLD, if that is ours. Says microseconds a layer, the middle of the laps, for the pass and for each of its steps."""
from __future__ import annotations

import argparse
import ctypes as C
import statistics
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from beside import HALF, HEAD, HEADS, KV_HEADS, MIDDLE, NORM_EPS, POST_EPS, SCORE_SCALE, WIDTH, WORD, Rooms, angles, halves
from card import Card, Gate, Kind, Room
from present import DenseLinear, Gemm, Paged, Present, QkNorm, Qpn2Ex, Sandwich, Split4, SplitRows

Launch = Callable[[], None]
Step = tuple[str, list[Launch]]
Q, KV = HEADS * HEAD, KV_HEADS * HEAD
PARTS = [Q, Q, KV, KV]
SMALL = 1e-3  # a global scale with which rows stay in the range of a half
PIECES = {"split": 4, "o": 6, "gate_up": 1, "down": 6}  # of the width, for the multiplies of a round


@dataclass
class Ours:
    """A folder of our libraries, and from how many rows on its programs for prompts are taken."""

    multiply: Kind
    attention: Kind
    norm: Kind
    tall: int
    prompt: int


class Pass:
    """The memory of a pass of `rows` rows behind `before` others, and its launches in both engines."""

    def __init__(self, room: Rooms, weights: list[dict[str, tuple[Room, Room]]], rows: int, before: int) -> None:
        self.rows, self.before, self.weights = rows, before, weights
        length = before + rows
        self.length, self.pages = length, length // 16 + 1
        ring = (2048 + rows) // 16 + 2
        self.kept = {True: ring, False: self.pages}
        self.table = {True: room((np.arange(self.pages) % ring).astype(WORD)), False: room(np.arange(self.pages, dtype=WORD))}
        slots = np.arange(before, length)
        self.places = {window: room((slots % (self.kept[window] * 16)).astype(WORD)) for window in (True, False)}
        self.positions, self.length_at, self.starts = room(slots.astype(WORD)), room(np.array([length], WORD)), room(np.array([0, rows], WORD))
        self.family = room(np.array([(2 << r % 8) - 1 + (r % 8 << 8) for r in range(rows)], WORD))
        # For rounds: the rows as so many rounds of 8 of the same chat, one behind the other.
        self.chats = (rows + 7) // 8
        ends = np.minimum(np.arange(self.chats + 1) * 8, rows)
        self.chat_starts, self.lengths = room(ends.astype(WORD)), room((before + ends[1:]).astype(WORD))
        several = 8 < rows <= 64
        self.tables = {window: room(np.tile(self.table[window].get(), (self.chats, 1))) if several else self.table[window] for window in (True, False)}
        self.whose = room(np.arange(self.chats, dtype=WORD))
        self.turn, self.ones = room(angles(length)), room(np.ones(HEAD, HALF))
        self.post, self.next = room(halves(1, WIDTH, scale=0.1)), room(halves(2, WIDTH, scale=0.1))
        self.keys = [(room.empty(HALF, self.kept[i % 4 != 3] * 16, KV_HEADS, HEAD), room.empty(HALF, self.kept[i % 4 != 3] * 16, KV_HEADS, HEAD))
                     for i in range(len(weights))]
        self.hidden, self.past = room(halves(3, rows, WIDTH)), room(halves(4, rows, WIDTH, scale=5))
        self.parts = [room.empty(HALF, rows, c) for c in PARTS]
        self.seen, self.middle = room.empty(HALF, rows, Q), room.empty(HALF, rows, MIDDLE)
        self.space = room.empty(np.uint8, (256 << 20) if rows > 8 else 8 * 166400 * 4)
        self.sums = room.empty(np.float32, max(rows * 85760, 320 * 16640)) if several else self.space  # for rounds or for a prompt
        self.whole = room.empty(HALF, rows, 2 * MIDDLE) if rows > 512 else None
        eights = (rows + 7) // 8
        self.pieces, self.met = room.empty(np.float32, 6 * WIDTH * eights * 8), room(np.zeros(sum(PARTS) // 64 * eights, np.uint32))

    def ours(self, i: int, kernels: Ours) -> list[Step]:
        window, m, a, rows = i % 4 != 3, kernels.multiply.door, kernels.attention.door, self.rows
        w, (keys, values), name = self.weights[i], self.keys[i], "window" if window else "all"
        q, gate, k, v = self.parts
        tall = "tall_" if rows >= kernels.tall else ""
        round_ = {part: {} if tall else dict(parts=pieces, sums=self.pieces, met=self.met) for part, pieces in PIECES.items()}
        split = m(tall + "split", rows=rows, width=WIDTH, columns=Q, kv_columns=KV, scale=(SMALL,) * 4, codes=w["split"][0], scales=w["split"][1],
                  input=self.hidden, q=q, gate=gate, k=k, v=v, **round_["split"])
        kv = dict(kv_heads=KV_HEADS, slots=self.kept[window] * 16, eps=NORM_EPS, keys=keys, values=values)
        if window:
            kv |= dict(reach=self.length, positions=self.positions, angles=self.turn)
        look = dict(heads=HEADS, pages=self.pages, scale=SCORE_SCALE, table=self.table[window], gate=gate, q=q, output=self.seen)
        if rows >= kernels.prompt:
            keep = a(f"keep_{name}", rows=rows, places=self.places[window], k=k, v=v, **kv)
            attention = [keep, a(f"prompt_{name}", rows=rows, length=self.length_at, expected=self.length, sums=self.sums, **kv, **look)]
        else:
            look |= dict(places=self.places[window], family=self.family, k=k, v=v, sums=self.sums)
            if rows > 8:
                look |= dict(chats=self.chats, tables=self.chats, starts=self.chat_starts, length=self.lengths, whose=self.whose, table=self.tables[window])
            attention = [a(f"round_{name}", rows=rows, length=self.length_at, **kv, **look) if rows <= 8 else a(f"rounds_{name}", rows=rows, **kv, **look)]
        o = m(tall + "plain", rows=rows, width=Q, columns=WIDTH, scale=SMALL, codes=w["o"][0], scales=w["o"][1], input=self.seen, output=self.hidden,
              **round_["o"])
        sandwich = kernels.norm.door("sandwich", rows=rows, width=WIDTH, post_eps=POST_EPS, next_eps=NORM_EPS, next_gemma=True, hidden=self.hidden,
                                  past=self.past, post=self.post, next=self.next)
        gate_up = m(tall + "silu", rows=rows, width=WIDTH, columns=MIDDLE, scale=(SMALL,) * 2, codes=w["gate_up"][0], scales=w["gate_up"][1],
                    input=self.hidden, output=self.middle, **round_["gate_up"])
        down = m(tall + "plain", rows=rows, width=MIDDLE, columns=WIDTH, scale=SMALL, codes=w["down"][0], scales=w["down"][1], input=self.middle,
                 output=self.hidden, **round_["down"])
        return [("q gate k v", [split]), (f"attention {name}", attention), ("o", [o]), ("norms", [sandwich]), ("gate up", [gate_up]), ("down", [down]),
                ("norms", [sandwich])]

    # The reference's: which entry it calls for how many rows is read off its layers.rs and projections.rs. From 9 to 40 rows its norms, two
    # programs then, also leave the rows in another order that its multiplies like better; here the multiplies do that themselves.
    def multiply_there(self, p: Present, w: tuple[Room, Room], width: int, columns: int, source: Room, outputs: list[tuple[Room, int]],
                       silu: bool = False) -> list[Launch]:
        rows = self.rows
        if rows <= 512:
            pointers = [(C.c_void_p * 1)(w[0].at), (C.c_void_p * 1)(w[1].at), (C.c_float * 1)(SMALL), (C.c_void_p * 4)(*(o.at for o, _ in outputs)),
                        (C.c_int32 * 1)(columns), (C.c_int32 * 4)(*(c for _, c in outputs))]
            self.held = getattr(self, "held", []) + pointers  # the form only points at them
            codes, scales, by, outs, wide, out_wide = (C.addressof(x) for x in pointers)
            return [p.with_form("dense_linear_ex", DenseLinear, p.session, a_fp16=source, w_codes=codes,
                                w_scales=scales, global_scales=by, outputs=outs, w_n_list=wide, out_n_list=out_wide,
                                workspace=self.space, workspace_bytes=self.space.bytes, num_weights=1, num_outs=len(outputs), m=rows, k=width,
                                weight_dtype=9, layout=2, fuse_silu_mul=silu)]
        whole = outputs[0][0] if len(outputs) == 1 else self.whole
        return [p.with_form("gemm_nvfp4", Gemm, p.session, input=source, weight_codes=w[0], weight_scales=w[1], global_scale_host=SMALL, output=whole,
                            workspace=self.space, workspace_bytes=self.space.bytes, m=rows, n=columns, k=width, layout=2, fuse_silu_mul=silu)]

    def present(self, i: int, p: Present) -> list[Step]:
        window, rows = i % 4 != 3, self.rows
        w, (keys, values) = self.weights[i], self.keys[i]
        q, gate, k, v = self.parts
        norm = QkNorm(q=q.at, k=k.at, v=v.at, q_norm_w=self.ones.at, k_norm_w=self.ones.at, cos_sin_cache=self.turn.at, positions=self.positions.at,
                      slot_mapping=self.places[window].at, k_cache=keys.at, v_cache=values.at, num_tokens=rows, num_q_heads=HEADS, num_kv_heads=KV_HEADS,
                      head_dim=HEAD, rotary_dim=HEAD if window else 0, block_size=16, rms_eps=NORM_EPS, neox_style=True)
        paged = Paged(q=q.at, k_cache=keys.at, v_cache=values.at, block_table=self.table[window].at, seq_lens=self.length_at.at,
                      query_start_loc=self.starts.at, output=self.seen.at, workspace=self.space.at, workspace_bytes=self.space.bytes, num_seqs=1,
                      num_tokens=rows, max_q_len=rows, max_kv_len=self.length, max_blocks_per_seq=self.pages, num_q_heads=HEADS, num_kv_heads=KV_HEADS,
                      head_dim=HEAD, block_size=16, sliding_window=2048 if window else 0, softmax_scale=SCORE_SCALE, is_causal=True)
        sandwich = p.with_form("local_sandwich_norm_fp16", Sandwich, hidden_inout=self.hidden, residual_inout=self.past, post_norm_weight=self.post,
                               next_norm_weight=self.next, num_tokens=rows, hidden_size=WIDTH, post_eps=POST_EPS,
                               next_eps=NORM_EPS, post_gemma_style=True, next_gemma_style=True)

        def small(name: str, n: int, width: int, source: Room, output: Room, silu: bool = False) -> list[Launch]:
            return [p.with_form("nvfp4_gemm_qpn2_ex", Qpn2Ex, p.session, a_fp16=source, w_codes=w[name][0], w_scales=w[name][1], global_scale=SMALL,
                                out_fp16=output, m=rows, n=n, k=width, fuse_silu_mul=silu)]

        if rows <= 8:
            split = [p.with_form("nvfp4_gemm_qpn2_split4", Split4, p.session, a_fp16=self.hidden, w_codes=w["split"][0], w_scales=w["split"][1],
                                 global_scale=SMALL, out0=q, out1=gate, out2=k, out3=v, w0=Q, w1=Q, w2=KV, w3=KV, m=rows, k=WIDTH)]
            attention = [p.round(norm, paged, gate, self.family)]
            o, down = small("o", WIDTH, Q, self.seen, self.hidden), small("down", WIDTH, MIDDLE, self.middle, self.hidden)
            gate_up = small("gate_up", 2 * MIDDLE, WIDTH, self.hidden, self.middle, True)
        else:
            split = self.multiply_there(p, w["split"], WIDTH, sum(PARTS), self.hidden, list(zip(self.parts, PARTS)))
            if rows > 512:
                split.append(p.with_form("split_4way_fp16", SplitRows, src=self.whole, out0=q, out1=gate, out2=k, out3=v, num_tokens=rows, d0=Q, d1=Q,
                                         d2=KV, d3=KV))
            function = p.older.fn("qk_norm_rope_kv_write")
            attention = [lambda: p.said(function(C.byref(norm), p.queue)), p.prompt(paged, gate)]
            o = self.multiply_there(p, w["o"], Q, WIDTH, self.seen, [(self.hidden, WIDTH)])
            gate_up = self.multiply_there(p, w["gate_up"], WIDTH, 2 * MIDDLE, self.hidden, [(self.middle, MIDDLE)], True)
            down = self.multiply_there(p, w["down"], MIDDLE, WIDTH, self.middle, [(self.hidden, WIDTH)])
        return [("q gate k v", split), (f"attention {'window' if window else 'all'}", attention), ("o", o), ("norms", [sandwich]), ("gate up", gate_up),
                ("down", down), ("norms", [sandwich])]


def lap(card: Card, gate: Gate, steps: list[Step], marks: list[C.c_void_p], queue: C.c_void_p | None) -> tuple[float, dict[str, float]]:
    """Microseconds of the whole, and of each step."""
    gate.close(queue)
    card("cuEventRecord", marks[0], queue or card.queue)
    for (_, launches), mark in zip(steps, marks[1:]):
        for launch in launches:
            launch()
        card("cuEventRecord", mark, queue or card.queue)
    gate.open()
    card.wait(queue)
    took: dict[str, float] = {}
    ms = C.c_float()
    for (name, _), a, b in zip(steps, marks, marks[1:]):
        card("cuEventElapsedTime", C.byref(ms), a, b)
        took[name] = took.get(name, 0) + ms.value * 1000
    card("cuEventElapsedTime", C.byref(ms), marks[0], marks[len(steps)])
    return ms.value * 1000, took


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("new", type=Path)
    parser.add_argument("old", type=Path)
    parser.add_argument("--card", type=int, default=0)
    parser.add_argument("--rows", default="1,2,3,4,5,6,7,8")
    parser.add_argument("--before", default="5000")
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--laps", type=int, default=5)
    parser.add_argument("--tall", default="513")
    parser.add_argument("--prompt", default="65")
    said = parser.parse_args()
    card = Card(said.card)
    gate = Gate(card)

    def ours(folder: Path, side: int) -> Ours:
        multiply, attention, norm = (Kind(card, folder, name) for name in ("multiply", "attention", "norm"))
        return Ours(multiply, attention, norm, int(said.tall.split(",")[side]), int(said.prompt.split(",")[side]))

    new = ours(said.new, 0)
    old = ours(said.old, -1) if (said.old / "libhoneypot_multiply.so").exists() else Present(card, said.card, said.old)
    old_queue = old.driver_queue if isinstance(old, Present) else None
    marks = [C.c_void_p() for _ in range(said.layers * 7 + 1)]
    for mark in marks:
        card("cuEventCreate", C.byref(mark), 0)
    print(f"{card.name}, {said.layers} layers; microseconds a layer, old > new")
    with Rooms(card) as room:
        random, weights = np.random.default_rng(0), []
        shapes = {"split": (sum(PARTS), WIDTH), "o": (WIDTH, Q), "gate_up": (2 * MIDDLE, WIDTH), "down": (WIDTH, MIDDLE)}
        content = {name: (random.integers(0, 256, (n, k // 2), np.uint8), random.integers(0x20, 0x40, (n, k // 16), np.uint8))
                   for name, (n, k) in shapes.items()}
        for _ in range(said.layers):
            weights.append({name: (room(codes), room(scales)) for name, (codes, scales) in content.items()})
        for before in map(int, said.before.split(",")):
            for rows in map(int, said.rows.split(",")):
                with Rooms(card) as inner:
                    one = Pass(inner, weights, rows, before)
                    old_steps = [step for i in range(said.layers) for step in (one.present(i, old) if isinstance(old, Present) else one.ours(i, old))]
                    new_steps = [step for i in range(said.layers) for step in one.ours(i, new)]
                    for steps, queue in ((old_steps, old_queue), (new_steps, None)):  # once without the gate: a first launch may wait for the card
                        for _, launches in steps:
                            for launch in launches:
                                launch()
                        card.wait(queue)
                    laps: tuple[list, list] = ([], [])
                    for number in range(said.laps):
                        turns = [(old_steps, laps[0], old_queue), (new_steps, laps[1], None)]
                        for steps, into, queue in turns if number % 2 == 0 else reversed(turns):
                            into.append(lap(card, gate, steps, marks, queue))
                    whole = [[took / said.layers for took, _ in side] for side in laps]
                    a, b = (statistics.median(side) for side in whole)
                    spread = ", ".join(f"{min(side):.1f} to {max(side):.1f}" for side in whole)
                    print(f"{rows:5} rows after {before}: {a:9.1f} > {b:9.1f} ({b / a - 1:+.1%}; laps {spread})")
                    counts = {"attention window": sum(i % 4 != 3 for i in range(said.layers)), "attention all": said.layers // 4}
                    line = []
                    for name in dict(new_steps):
                        x, y = (statistics.median(steps[name] for _, steps in side) / counts.get(name, said.layers) for side in laps)
                        line.append(f"{name} {x:.1f} > {y:.1f}")
                    print("      " + ", ".join(line), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
