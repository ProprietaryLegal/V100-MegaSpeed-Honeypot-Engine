# SPDX-License-Identifier: Apache-2.0
"""pass_one.py LIB DATA [--times]: end-to-end one-card prompt pass check (3090 cut pack) and V100 timing (tp1 pack).

Verifies that reading short (162) and long (4,211, crossing 4,096 silent boundary) prompts with different pass sizes
gives identical words, that multi-chat passes match solo answers (no row hangs on its neighbours), and on V100 (--times)
measures full 4,096-row pass latency behind 1,000, 29,800 and 60,000 words on tp1."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def visible_card() -> tuple[str, int, int, str]:
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
    cmd = ["nvidia-smi"]
    if vis:
        cmd += ["-i", vis]
    cmd += ["--query-gpu=pci.bus_id,memory.total,memory.free,name", "--format=csv,noheader,nounits"]
    line = subprocess.check_output(cmd, text=True).splitlines()[0]
    bus, total, free, name = [p.strip() for p in line.split(",", 3)]
    return bus, int(total), int(free), name


def ask_words(binary: Path, pack: Path, lib: Path, bus: str, questions: list[dict], extra: list[str]) -> list[list[int]]:
    cmd = [str(binary), "words", str(pack), "--card", bus, "--kernels", str(lib), "--name", "qwen4", *extra]
    payload = "".join(json.dumps(q) + "\n" for q in questions)
    got = subprocess.run(cmd, input=payload, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if got.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} failed ({got.returncode}):\n{got.stderr}")
    return [json.loads(line)["words"] for line in got.stdout.splitlines()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lib", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--times", action="store_true")
    args = parser.parse_args()

    binary = args.lib.resolve().parents[1] / "release" / "honeypot"
    assert binary.is_file(), f"missing release binary: {binary}"
    bus, mem_mib, free_mib, name = visible_card()
    print(f"card {bus} ({name}, {mem_mib} MiB total, {free_mib} MiB free)", flush=True)

    cases = args.root / "pass-cases"
    short = json.loads((cases / "words.json").read_bytes())
    long = json.loads((cases / "long.json").read_bytes())
    expected = json.loads((cases / "expected.json").read_bytes())["ids"]
    assert len(short["prompt"]) == 162 and len(long["prompt"]) == 4211

    def draw(k: int) -> dict:
        return dict(short, most=1, draw=dict(temperature=1, top_k=k, top_p=1, seed=1228))

    questions = [short, long, draw(1), draw(0)]

    if args.times:
        assert mem_mib >= 30000, f"need 32 GB V100 for tp1, got {mem_mib} MiB"
        pack = args.root / "tp1"
        base = ["--longest", "65536"]
        answers = {}
        for size in (4096, 256, 64, 8):
            rows = ask_words(binary, pack, args.lib, bus, questions, base + ["--pass", str(size)])
            print(f"tp1 pass={size} rows[0][:8]={rows[0][:8]} long={rows[1]} d1={rows[2]} d0={rows[3]}", flush=True)
            assert len(rows) == len(questions)
            answers[size] = rows
        for size in (256, 64, 8):
            assert answers[4096] == answers[size], f"tp1 pass={size} differed from pass=4096"
        multi = ask_words(binary, pack, args.lib, bus, [short, long, draw(1)],
                          base + ["--chats", "3", "--together", "--pass", "4096"])
        assert multi == answers[4096][:3], "tp1 multi-chat pass differed from solo"
        print("tp1 words: pass 4096/256/64/8 and 3-chat together all exact match", flush=True)

        for behind in (1000, 29800, 60000):
            cmd = [str(binary), "time", str(pack), "--card", bus, "--kernels", str(args.lib),
                   "--name", "qwen4", "--longest", "65536", "--behind", str(behind)]
            print(f"=== honeypot time --behind {behind} ===", flush=True)
            subprocess.run(cmd, check=True)
        return

    # 3090 check on 4-layer cut pack: verifies every pass size, silent boundary, prefix reuse, and multi-chat.
    pack = args.root / "cut"
    room = min(max(free_mib - 1024, 5800) << 20, 8 << 30)
    base = ["--room", str(room), "--longest", "8192"]
    answers = {}
    for size in (4096, 256, 64, 32, 8):
        rows = ask_words(binary, pack, args.lib, bus, questions, base + ["--pass", str(size)])
        print(f"cut pass={size} rows[0][:6]={rows[0][:6]} long={rows[1]} d1={rows[2]} d0={rows[3]}", flush=True)
        assert len(rows) == len(questions)
        assert rows[2] == rows[0][:1] and len(rows[1]) == 4 and len(rows[3]) == 1
        answers[size] = rows
    assert answers[8][0] == expected, "cut pass=8 drifted from expected.json"
    for size in (256, 64, 32, 8):
        assert answers[4096] == answers[size], f"cut pass={size} differed from pass=4096:\n{answers[4096]}\nvs\n{answers[size]}"
    # Prefix reuse + saved-head-row identical repeats (after answer, twice in a row, slot overwrite, live fork, T=1, +/-1 word) + multi-chat pass.
    repeated = ask_words(binary, pack, args.lib, bus, [short, short], base + ["--pass", "64"])
    assert repeated == [answers[4096][0], answers[4096][0]], "prefix repeat changed words"
    twice_short = ask_words(binary, pack, args.lib, bus, [short, short, short], base + ["--pass", "4096"])
    assert twice_short == [answers[4096][0]] * 3, f"identical short repeat changed words: {twice_short}"
    twice_long = ask_words(binary, pack, args.lib, bus, [long, long], base + ["--pass", "4096"])
    assert twice_long == [answers[4096][1]] * 2, f"identical long repeat changed words: {twice_long}"
    overwritten = ask_words(binary, pack, args.lib, bus, [short, long, short], base + ["--chats", "1", "--pass", "4096"])
    assert overwritten == [answers[4096][0], answers[4096][1], answers[4096][0]], f"repeat after overwrite changed words: {overwritten}"
    fork_short = ask_words(binary, pack, args.lib, bus, [short, short], base + ["--chats", "2", "--together", "--pass", "4096"])
    assert fork_short == [answers[4096][0]] * 2, f"live fork of short prompt changed words: {fork_short}"
    fork_long = ask_words(binary, pack, args.lib, bus, [long, long], base + ["--chats", "2", "--together", "--pass", "4096"])
    assert fork_long == [answers[4096][1]] * 2, f"live fork of long prompt changed words: {fork_long}"
    t1_repeat = ask_words(binary, pack, args.lib, bus, [draw(0), draw(0)], base + ["--pass", "4096"])
    assert t1_repeat == [answers[4096][3]] * 2, f"T=1 repeat changed words: {t1_repeat}"
    longer = dict(short, prompt=short["prompt"] + [short["prompt"][-1]], most=4)
    shorter = dict(short, prompt=short["prompt"][:-1], most=4)
    ref_longer = ask_words(binary, pack, args.lib, bus, [longer], base + ["--pass", "4096"])[0]
    ref_shorter = ask_words(binary, pack, args.lib, bus, [shorter], base + ["--pass", "4096"])[0]
    plus_minus = ask_words(binary, pack, args.lib, bus, [short, longer, shorter], base + ["--pass", "4096"])
    assert plus_minus == [answers[4096][0], ref_longer, ref_shorter], f"+/-1 word behind saved prompt changed words: {plus_minus}"
    multi = ask_words(binary, pack, args.lib, bus, [short, long, draw(1)],
                      base + ["--chats", "3", "--together", "--pass", "4096"])
    assert multi == answers[4096][:3], "multi-chat pass changed words"
    # The last one to eight rows of a prompt beside the first ones of another (a server's pass of 64 rows with two readers): both answer as when they are alone.
    ends = [dict(short, prompt=short["prompt"][:64 + n], most=6) for n in (1, 2, 6, 8)]
    alone = ask_words(binary, pack, args.lib, bus, ends, base + ["--pass", "4096"])
    for end, words in zip(ends, alone):
        both = ask_words(binary, pack, args.lib, bus, [end, long], base + ["--chats", "2", "--together", "--pass", "64"])
        assert both == [words, answers[4096][1]], f"a prompt of {len(end['prompt'])} words beside another changed words: {both} for {words}, {answers[4096][1]}"
    print("cut all right: pass 4096/256/64/32/8 (32/32 exact), identical repeats (short/long/twice/overwrite/fork/T=1/+/-1), 3-chat together, and a prompt's last 1, 2, 6 and 8 rows beside another all agree", flush=True)


if __name__ == "__main__":
    main()
