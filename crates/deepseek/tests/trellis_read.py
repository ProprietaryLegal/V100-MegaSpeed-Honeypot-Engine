# SPDX-License-Identifier: Apache-2.0
"""trellis_read.py LIB_DIR [DATA_DIR] [--v8 EXL3_SPLIT_PROMPT_SO] [--spoil sign|scale|width] [--times]

Test `experts.exl3_read` (7 to 4,092 rows) against an independent FP64 NumPy reference from the
EXL3 format specification, and beside V-8's `exl3_split_prompt.so` on the same inputs.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from trellis import (  # noqa: E402
    BLOCK,
    H,
    UNIT_WORDS,
    WIDE,
    Card,
    Kind,
    V8SplitPrompt,
    build_synthetic_bank,
    check_read_cases,
    decode_matrix_f64,
    read_safetensors,
    time_read,
)

# Matches V-8 exl3_scratch(1024): 1 MiB + 1024 * 6 * (4*5120 + 10*2304) = 268,435,456 B.
V8_SCRATCH_1024 = (1 << 20) + 1024 * 6 * (4 * H + 10 * 2304)


def main() -> None:
    args = sys.argv[1:]
    if not args:
        raise SystemExit("usage: trellis_read.py LIB_DIR [DATA_DIR] [--v8 SO] [--spoil sign|scale|width] [--times]")
    lib_dir = Path(args[0])
    data_dir: Path | None = None
    v8p_path: Path | None = None
    spoil: str | None = None
    times = False
    i = 1
    while i < len(args):
        a = args[i]
        if a == "--v8":
            v8p_path = Path(args[i + 1])
            i += 2
        elif a == "--spoil":
            spoil = args[i + 1]
            if spoil not in ("sign", "scale", "width"):
                raise SystemExit(f"unknown --spoil {spoil!r}")
            i += 2
        elif a == "--times":
            times = True
            i += 1
        elif a == "--data":
            data_dir = Path(args[i + 1])
            i += 2
        else:
            data_dir = Path(a)
            i += 1
    if data_dir is None and os.environ.get("HONEYPOT_EXL3_DATA"):
        data_dir = Path(os.environ["HONEYPOT_EXL3_DATA"])
    if v8p_path is None:
        candidate = lib_dir / "exl3_split_prompt.so"
        if candidate.is_file():
            v8p_path = candidate

    card = Card(0)
    print(f"Card: {card.name}")
    ours = Kind(card, lib_dir, "experts")
    v8p = V8SplitPrompt(card, v8p_path, V8_SCRATCH_1024) if v8p_path is not None else None
    bank, decoded = build_synthetic_bank()

    try:
        if spoil is not None:
            caught = False
            try:
                check_read_cases(card, ours, v8p, bank, decoded, spoil, f"read-spoil-{spoil}")
            except AssertionError as exc:
                print(f"Expected failure caught for --spoil {spoil}: {exc}")
                caught = True
            if not caught:
                raise SystemExit(f"INCONCLUSIVE: --spoil {spoil} was not caught!")
            return

        check_read_cases(card, ours, v8p, bank, decoded, None, "read-5widths")
        for kind in ("sign", "scale", "width"):
            caught = False
            try:
                check_read_cases(card, ours, None, bank, decoded, kind, f"read-broken-{kind}")
            except AssertionError as exc:
                print(f"Read broken-value check ({kind}) rejected as expected: {exc}")
                caught = True
            if not caught:
                raise SystemExit(f"INCONCLUSIVE: read broken-{kind} was not caught!")

        if data_dir is not None:
            real_path = data_dir / "L14-tp0.safetensors"
            if not real_path.is_file():
                raise SystemExit(f"missing {real_path}")
            raw = read_safetensors(real_path)
            real_bank = {
                "local": raw["local"],
                "blocks": raw["blocks"],
                "bits": raw["bits"],
                "off": raw["off"].astype(np.uint64),
                "scales": raw["scales"],
                "tr": raw["tr"].view(np.uint32),
            }
            # Decode all 16 real experts of L14-tp0 so real read cases can route across the full sample bank.
            held = len(real_bank["blocks"])
            real_decoded: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
            for slot in range(held):
                hidden = int(real_bank["blocks"][slot]) * BLOCK
                mats = []
                for j in range(3):
                    inp, outp = (hidden, H) if j == 2 else (H, hidden)
                    b = int(real_bank["bits"][1 if j == 2 else 0, slot])
                    st = int(real_bank["off"][j, slot])
                    ln = b * int(real_bank["blocks"][slot]) * UNIT_WORDS
                    out_off = WIDE if j == 2 else H
                    mats.append(
                        decode_matrix_f64(
                            real_bank["tr"][st : st + ln],
                            real_bank["scales"][j, slot, :inp],
                            real_bank["scales"][j, slot, out_off : out_off + outp],
                            b,
                        )
                    )
                real_decoded.append((mats[0], mats[1], mats[2]))
            check_read_cases(card, ours, v8p, real_bank, real_decoded, None, "real-L14-tp0-read")

        if times:
            time_read(card, ours, v8p, bank)
    finally:
        if v8p is not None:
            v8p.free()


if __name__ == "__main__":
    main()
