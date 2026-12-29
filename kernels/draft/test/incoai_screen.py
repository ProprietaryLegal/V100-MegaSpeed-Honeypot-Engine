# SPDX-License-Identifier: Apache-2.0
"""Check Qwen4's short list against full products of the recorded masks."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from incoai_layers import Card, Kind, Planes, Room
from incoai_replay import Replay, check_block, read


COLUMNS = 62080
WIDTH = 2048
GROUPS = 160
PICKS = 4


def capture(kernels: Path, pack: Path, checkpoint: Path, questions: Path, answers: Path, taps: Path, masks: Path) -> None:
    """Four real anchors, including the first and last in each recorded transcript."""
    check_block(checkpoint, [7])
    chats = read(questions, answers, taps)
    if len(chats) != 64:
        raise ValueError("need 28 public and four page prompts at both temperatures")
    model = Replay(kernels, pack, checkpoint)
    x, ids, scores, anchors = [], [], [], []
    for num, chat in enumerate(chats):
        model.history(chat)
        offer = model.block(chat, 7, {})
        positions = list(chat.proposals)
        for i in (0, len(positions)//3, 2*len(positions)//3, len(positions)-1):
            pos = positions[i]
            offer(pos - chat.start)
            x.append(model.hidden.get()[1:8])
            ids.append(model.ids.get()[:7])
            scores.append(model.scores.get()[:7])
            anchors.append((num, pos))
    model.close()
    np.savez(masks, x=np.vstack(x), ids=np.vstack(ids), scores=np.vstack(scores), anchors=np.array(anchors))


def verify(pack: Path, codes: Path, masks: Path, kernels: Path, damaged: Path | None, time: bool) -> None:
    card = Card(0)
    draft = Kind(card, kernels, "draft")
    multiply = Kind(card, kernels, "multiply")
    bad = Kind(card, damaged, "draft") if damaged else None
    data = np.load(masks)
    hidden, ids, scores = data["x"], data["ids"], data["scores"]
    if hidden.shape != (1792, WIDTH) or ids.shape != (len(hidden), 16) or ids.shape != scores.shape:
        raise ValueError("need four seven-mask blocks per transcript")
    hits = seen = 0
    for rank in range(1 if time else 4):
        planes = Planes(pack / f"rank{rank}.hpk")
        matrix = planes.weight("lm_head")
        assert matrix.shape == (COLUMNS, WIDTH)
        w = Room(card, matrix)
        encoded = np.fromfile(codes / f"r{rank}.codes", "u1")
        scales = np.fromfile(codes / f"r{rank}.scales", "<f4")
        assert len(encoded) == COLUMNS * WIDTH // 2 and len(scales) == COLUMNS
        panel, scale = Room(card, encoded), Room(card, scales)

        def trial(first: int, rows: int) -> None:
            nonlocal hits, seen
            data = hidden[first:first+rows]
            assert len(data) == rows
            x = Room(card, data)
            out = Room(card, np.empty((rows, COLUMNS), "<f2"))
            full = Room(card, np.empty((rows, COLUMNS), "<f2"))
            keep = Room(card, np.empty((rows, GROUPS, PICKS), "<i4"))
            fields = dict(rank=rank, rows=rows, input=x, matrix=w, codes=panel, scales=scale, selected=keep, output=out)
            screen = draft.door("qwen_screen", **fields)
            reference = []
            for i in range(0, rows, 8):
                reference.append(multiply.door("half_rows", rows=min(rows-i, 8), input=x.at+2*i*WIDTH, matrix=w,
                                               output=full.at+2*i*COLUMNS, width=WIDTH, columns=COLUMNS))

            def old() -> None:
                for step in reference:
                    step()

            old()
            card.wait()
            expected = full.get()
            if bad and first == 0:
                bad.door("qwen_screen", **fields)()
                card.wait()
                wrong = out.get()
                idx = np.nonzero(wrong != -65504)
                if np.array_equal(wrong[idx], expected[idx]):
                    raise ValueError("missed damaged scores")
            screen()
            card.wait()
            chosen = keep.get()
            np.testing.assert_array_equal(chosen % GROUPS, np.broadcast_to(np.arange(GROUPS)[None, :, None], chosen.shape))
            assert np.all((chosen >= 0) & (chosen < min(248077-rank*COLUMNS, COLUMNS)))
            assert np.all(np.diff(np.sort(chosen, axis=2), axis=2) > 0)
            actual = out.get()
            r = np.arange(rows)[:, None, None]
            np.testing.assert_array_equal(actual[r, chosen].view("u2"), expected[r, chosen].view("u2"))
            local = ids[first:first+rows] - rank*COLUMNS
            at = np.nonzero((local >= 0) & (local < COLUMNS))
            check = (at[0], local[at])
            np.testing.assert_array_equal(expected[check], scores[first:first+rows][at])
            # All sixteen entries of each recorded row are required here,
            # even if the proposal chain never takes the missing word.
            same = actual[check].view("u2") == expected[check].view("u2")
            if not same.all():
                raise ValueError(f"rank {rank}, rows {first}..{first+rows}: lost {(~same).sum()} recorded top-16 entries")
            hits += int(same.sum())
            seen += len(at[0])
            actual[r, chosen] = -65504
            assert (actual == -65504).all()
            if time:
                base = draft.door("qwen_head", rows=rows, columns=COLUMNS, input=x, matrix=w, output=full) if 9 <= rows <= 16 else old
                for _ in range(3):
                    print(rows, "masks, full/screen us", card.microseconds(base, 21), card.microseconds(screen, 21), flush=True)
            for bank in (x, out, full, keep):
                bank.free()

        for length in ([3, 6, 7, 12] if time else [1, 3, 6, 7, 8, 9, 12, 15, 16, 28, 56, 64]):
            trial(0, length)
        if not time:
            hits, seen = 0, 0
            for start in range(0, len(hidden), 16):
                trial(start, 16)
            print(rank, hits, "of", seen, "global top-16 entries retained", flush=True)
        for bank in (panel, scale, w):
            bank.get()
            bank.free()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    record = commands.add_parser("capture", help="take the mask inputs from a TP1 replay")
    record.set_defaults(run=capture)
    for arg in ("kernels", "pack", "checkpoint", "questions", "answers", "taps", "masks"):
        record.add_argument(arg, type=Path)
    check = commands.add_parser("check", help="use TP4 pack and the QWEN4_SCREEN_OUT directory from the registered Rust test")
    check.set_defaults(run=verify)
    for arg in ("pack", "codes", "masks", "kernels"):
        check.add_argument(arg, type=Path)
    check.add_argument("--damaged", type=Path)
    check.add_argument("--time", action="store_true")
    options = vars(parser.parse_args())
    run = options.pop("run")
    run(**options)
