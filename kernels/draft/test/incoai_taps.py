# SPDX-License-Identifier: Apache-2.0
"""Stage a single-slot witness that saves the actual target taps for offline comparisons."""
from dataclasses import dataclass
import json
from pathlib import Path
import struct
import sys

import numpy as np

from incoai_stage import stage, replace


def record(out: Path) -> None:
    stage(Path(__file__).resolve().parents[3], out, False)
    src = out / "crates/qwen4/src"
    replace(src / "memory.rs", "LOG_OFFSET: u64 = 256", "LOG_OFFSET: u64 = 256 + 2048 * 20480")
    replace(src / "draft.rs", "        self.program.run(list, m, self, batch);", """
        self.program.run(list, m, self, batch);
        let bytes = (batch.rows().min(2048) as u64) * TAP_BYTES;
        list.push(Step::Copy { from: self.taps.part(0, bytes), to: m.reply(0).part(256, bytes) });""")
    share = src / "share.rs"
    replace(share, "crate::draft::REPLY", "256 + shape.rows().min(2048) as u64 * 20480")
    start = "        let count = Shape::new(rows.words.len(), rows.end).asking();"
    replace(share, start, start + """
        assert!(count > 0 && rows.slot == 0 && rows.words.len() <= 2048);
        use std::io::Write;
        let n = rows.words.len();
        let mut f = std::fs::OpenOptions::new().create(true).append(true)
            .open(std::env::var("QWEN_TAPS").expect("QWEN_TAPS")).map_err(|e|e.to_string())?;
        for x in [rows.chat.0 as u32, rows.from.0, n as u32, count as u32] {
            f.write_all(&x.to_le_bytes()).map_err(|e|e.to_string())?;
        }
        for word in rows.words {
            f.write_all(&word.0.to_le_bytes()).map_err(|e|e.to_string())?;
        }
        f.write_all(&answer[..144]).map_err(|e|e.to_string())?;
        f.write_all(&answer[256..256+n*20480]).map_err(|e|e.to_string())?;
""")


@dataclass
class Transcript:
    name: str
    temperature: float
    seed: int
    start: int
    words: np.ndarray
    taps: np.ndarray
    proposals: dict[int, np.ndarray]


def read(questions: Path, answers: Path, capture: Path) -> list[Transcript]:
    qs = list(map(json.loads, questions.read_bytes().splitlines()))
    output = list(map(json.loads, answers.read_bytes().splitlines()))
    tape = np.memmap(capture, "u1", "r")
    chats = []
    cursor = 0
    for index, (q, a) in enumerate(zip(qs, output, strict=True), 1):
        if q["name"] != a["name"] or not a["words"]:
            raise ValueError((index, "wrong transcript"))
        prompt = q["prompt"]
        target = np.array(prompt + a["words"], "<u4")
        prefix = []
        drafts = {}
        pos = 0
        while cursor < len(tape):
            chat, offset, rows, picks = struct.unpack_from("<4I", tape, cursor)
            if chat != index:
                break
            if offset != pos or not (1 <= rows <= 2048) or (picks, rows) != ((1, len(prompt)) if pos == 0 else (rows, rows)):
                raise ValueError((index, pos, offset, rows, picks))
            cursor += 16
            sent = np.frombuffer(tape, "<u4", rows, cursor)
            cursor += rows * 4
            reply = np.frombuffer(tape, "<u4", 36, cursor)
            cursor += 144
            state = np.frombuffer(tape, "<f2", rows * 10240, cursor).reshape(rows, 10240)
            cursor += state.nbytes
            if pos:
                if rows > 8:
                    raise ValueError(("unexpected verification width", rows))
                # The desk can replace an offered chain with a verbatim
                # continuation from the text it has already confirmed.
                if not np.array_equal(sent[1:], drafts[pos][:rows-1]):
                    history = np.lib.stride_tricks.sliding_window_view(target[:pos+1], rows)
                    if not (history == sent).all(axis=1).any():
                        raise ValueError((index, pos, "neither draft nor previously confirmed text"))
                refused = np.flatnonzero(sent[1:] != reply[:rows-1])
                kept = int(refused[0]) + 1 if len(refused) else rows
            else:
                kept = rows
            take = min(kept, len(target) - pos)
            np.testing.assert_array_equal(sent[:take], target[pos:pos+take])
            prefix.append(state[:take])
            pos += kept
            start = pos - (kept if offset else 1)
            n = min(pos, len(target)-1) - start
            np.testing.assert_array_equal(reply[:n], target[start+1:start+1+n])
            if reply[8] != 7 or reply[9] != reply[kept-1 if offset else 0] or np.any(reply[32:33]):
                raise ValueError((index, offset, "draft anchor or exchange status"))
            drafts[pos] = reply[10:17].copy()
        if pos < len(target)-1 or not prefix:
            raise ValueError((index, "incomplete history", pos, len(target)))
        draw = q.get("draw", {})
        chats.append(Transcript(q["name"], draw.get("temperature", 0.), draw.get("seed", 0),
                                len(prompt), target[len(prompt):], np.vstack(prefix), drafts))
    if cursor != len(tape):
        raise ValueError("unaccounted target rows")
    return chats


if __name__ == "__main__":
    record(Path(sys.argv[1]).resolve())
