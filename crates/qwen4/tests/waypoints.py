# SPDX-License-Identifier: Apache-2.0
"""waypoints.py LIB DATA [--times]: end-to-end waypoint verification on a card.

Verifies on the 4-layer cut pack (3090) and optionally on tp1 (V100 --times):
1. Finished chat -> second question sharing the long prefix resumes from the waypoint (exact words, known > 0),
   preserving slot 0 for an identical repeat of Q1 (End::Replay) and also working on a 1-slot server.
2. Waiting chats arriving together (--together) cut at the page-aligned divergence point and every chat gets
   the exact same words as an ordinary next question behind the same text in a chat of its own.
3. A third chat starting from the second chat's deeper waypoint matches its fresh solo reference word-for-word,
   both sequentially and together.
4. Boundary case len == pass + 1: exact repeat uses End::Replay while a prompt differing only at the last token
   starts from the waypoint and runs all layers.
5. Both twelve-bit weights (default) and FP16 (HONEYPOT_QWEN_TWELVE=0)."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess


def visible_card() -> tuple[str, int, int, str]:
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
    cmd = ["nvidia-smi"]
    if vis:
        cmd += ["-i", vis]
    cmd += ["--query-gpu=pci.bus_id,memory.total,memory.free,name", "--format=csv,noheader,nounits"]
    line = subprocess.check_output(cmd, text=True).splitlines()[0]
    bus, total, free, name = [p.strip() for p in line.split(",", 3)]
    return bus, int(total), int(free), name


def ask(
    binary: Path,
    pack: Path,
    lib: Path,
    bus: str,
    questions: list[dict],
    extra: list[str],
    env_override: dict[str, str] | None = None,
) -> list[dict]:
    cmd = [str(binary), "words", str(pack), "--card", bus, "--kernels", str(lib), "--name", "qwen4", *extra]
    payload = "".join(json.dumps(q) + "\n" for q in questions)
    env = os.environ.copy()
    if env_override:
        env.update(env_override)
    got = subprocess.run(cmd, input=payload, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
    if got.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} failed ({got.returncode}):\n{got.stderr}")
    return [json.loads(line) for line in got.stdout.splitlines()]


def make_q(name: str, prompt: list[int], most: int = 8, draw: dict | None = None) -> dict:
    q: dict = {"name": name, "prompt": prompt, "most": most, "ends": []}
    if draw is not None:
        q["draw"] = draw
    return q


def run_suite(
    binary: Path,
    pack: Path,
    lib: Path,
    bus: str,
    base_extra: list[str],
    long_prompt: list[int],
    short_prompt: list[int],
    label: str,
    env_override: dict[str, str] | None = None,
) -> None:
    # Every question is eight words. A pass in which no chat has more than eight rows goes through the programs of writing rounds, and a row has the same bits there
    # alone and beside others (docs/DESIGN.md). A longer end of a prompt goes through the programs for prompts, whose tiles follow the number of rows of the whole
    # pass (multiply_half_rows: up to 32 rows one way, 33 to 64 another); on this 4-layer cut, whose words are near ties, a word can change with that. MEASURED
    # 1 January 2027 on a V100: four questions of 15 words together (60 rows) change the first chat's fourth word in twelve bits, with guesses and without; two of
    # them (30 rows) and four of eight (32 rows) change none.

    # --- Suite 1: pass=4096, 4096-word shared prefix + distinct 8-word questions (IDENTICAL pass cuts 4096+8) ---
    doc0 = long_prompt[:4096]
    s1 = make_q("s1", doc0 + long_prompt[4096:4104], most=8)
    s2 = make_q("s2", doc0 + short_prompt[:8], most=8)
    s3 = make_q("s3", doc0 + short_prompt[8:16], most=8)
    s4 = make_q("s4", doc0 + short_prompt[16:24], most=8)
    r_s1 = ask(binary, pack, lib, bus, [s1], base_extra + ["--chats", "1", "--pass", "4096"], env_override)[0]
    r_s2 = ask(binary, pack, lib, bus, [s2], base_extra + ["--chats", "1", "--pass", "4096"], env_override)[0]
    r_s3 = ask(binary, pack, lib, bus, [s3], base_extra + ["--chats", "1", "--pass", "4096"], env_override)[0]
    r_s4 = ask(binary, pack, lib, bus, [s4], base_extra + ["--chats", "1", "--pass", "4096"], env_override)[0]
    tog0 = ask(binary, pack, lib, bus, [s1, s2, s3, s4], base_extra + ["--chats", "4", "--together", "--pass", "4096"], env_override)
    assert tog0[0]["known"] == 0 and tog0[0]["words"] == r_s1["words"], f"{label} same-cut together s1 drifted: {tog0[0]} vs {r_s1}"
    for idx, (got, ref) in enumerate([(tog0[1], r_s2), (tog0[2], r_s3), (tog0[3], r_s4)], start=2):
        assert got["known"] == 4096, f"{label} same-cut together s{idx} known={got['known']} != 4096"
        assert got["words"] == ref["words"], f"{label} same-cut together s{idx} words drifted: {got['words']} vs {ref['words']}"

    # --- Suite 1b: pass=4096, 4144-word shared prefix + distinct 8-word questions (divergence cut 4096+48+8) ---
    doc = long_prompt[:4144]
    p1 = make_q("q1", doc + long_prompt[4144:4152], most=8)
    p2 = make_q("q2", doc + short_prompt[:8], most=8)
    p3 = make_q("q3", doc + short_prompt[8:16], most=8)
    p4 = make_q("q4", doc + short_prompt[16:24], most=8)
    t1_draw = {"temperature": 1.0, "top_k": 64, "top_p": 0.95, "seed": 1228}
    p2_t1 = make_q("q2_t1", p2["prompt"], most=8, draw=t1_draw)

    # Fresh solo baselines (cut 4096+56).
    ref1 = ask(binary, pack, lib, bus, [p1], base_extra + ["--chats", "1", "--pass", "4096"], env_override)[0]
    ref2 = ask(binary, pack, lib, bus, [p2], base_extra + ["--chats", "1", "--pass", "4096"], env_override)[0]
    ref2_t1 = ask(binary, pack, lib, bus, [p2_t1], base_extra + ["--chats", "1", "--pass", "4096"], env_override)[0]
    assert all(r["known"] == 0 for r in (ref1, ref2, ref2_t1))

    # 1a. Finished chat -> second question from waypoint (4096, exact same cut 4096+56 as solo), preserving slot 0 for Q1 exact repeat.
    seq = ask(binary, pack, lib, bus, [p1, p2, p2_t1, p1], base_extra + ["--chats", "3", "--pass", "4096"], env_override)
    assert seq[0]["words"] == ref1["words"] and seq[0]["known"] == 0
    assert seq[1]["known"] == 4096, f"{label} seq p2 known={seq[1]['known']} != 4096"
    assert seq[1]["words"] == ref2["words"], f"{label} seq p2 words drifted: {seq[1]['words']} vs {ref2['words']}"
    assert seq[2]["known"] == len(p2["prompt"]) - 1, f"{label} seq p2_t1 repeat known={seq[2]['known']}"
    assert seq[2]["words"] == ref2_t1["words"], f"{label} seq p2_t1 words drifted: {seq[2]['words']} vs {ref2_t1['words']}"
    assert seq[3]["known"] == len(p1["prompt"]) - 1, f"{label} seq p1 repeat lost slot 0: known={seq[3]['known']}"
    assert seq[3]["words"] == ref1["words"], f"{label} seq p1 repeat words drifted"

    # 1b. Single-slot server: Q2 reuses slot 0's own waypoint.
    solo = ask(binary, pack, lib, bus, [p1, p2], base_extra + ["--chats", "1", "--pass", "4096"], env_override)
    assert solo[1]["known"] == 4096 and solo[1]["words"] == ref2["words"], f"{label} 1-slot waypoint mismatch: {solo[1]}"

    # 2. Waiting chats arriving together (--together): Q1 cuts at the divergence 4144, the others start there. The yardstick is an ordinary next question: the
    #    text first, then the question behind it in the same chat. That cuts the words at the same places (4096+48+8), and nothing is shared between chats.
    text = make_q("text", doc, most=1)
    behind = [ask(binary, pack, lib, bus, [text, p], base_extra + ["--chats", "1", "--pass", "4096"], env_override)[1] for p in (p1, p2, p3, p4)]
    assert all(r["known"] == 4144 for r in behind), f"{label} next question known: {[r['known'] for r in behind]}"
    tog = ask(binary, pack, lib, bus, [p1, p2, p3, p4], base_extra + ["--chats", "4", "--together", "--pass", "4096"], env_override)
    assert [r["known"] for r in tog] == [0, 4144, 4144, 4144], f"{label} together known: {[r['known'] for r in tog]}"
    for idx, (got, ref) in enumerate(zip(tog, behind), start=1):
        assert got["words"] == ref["words"], f"{label} together q{idx} words drifted: {got['words']} vs {ref['words']}"

    # --- Suite 2: pass=256, third chat starting from second chat's deeper waypoint ---
    # c1: 608 words -> waypoint bank 0 at 512.
    # c2: shares 0..512 + 560 new words + 8-word Q2 (len 1080) -> starts at 512, saves waypoint bank 1 at 1024.
    # c3: shares 0..1072 with c2 + 8-word Q3 (len 1080) -> starts at c2's waypoint 1024!
    c1 = make_q("c1", long_prompt[:600] + short_prompt[:8], most=8)
    c2_mid = long_prompt[1000:1560]
    c2 = make_q("c2", long_prompt[:512] + c2_mid + short_prompt[8:16], most=8)
    c3 = make_q("c3", long_prompt[:512] + c2_mid + short_prompt[16:24], most=8)

    r_c1 = ask(binary, pack, lib, bus, [c1], base_extra + ["--chats", "1", "--pass", "256"], env_override)[0]
    r_c2 = ask(binary, pack, lib, bus, [c2], base_extra + ["--chats", "1", "--pass", "256"], env_override)[0]
    r_c3 = ask(binary, pack, lib, bus, [c3], base_extra + ["--chats", "1", "--pass", "256"], env_override)[0]

    chain_seq = ask(binary, pack, lib, bus, [c1, c2, c3], base_extra + ["--chats", "3", "--pass", "256"], env_override)
    assert chain_seq[0]["known"] == 0 and chain_seq[0]["words"] == r_c1["words"]
    assert chain_seq[1]["known"] == 512 and chain_seq[1]["words"] == r_c2["words"], f"{label} chain_seq c2: {chain_seq[1]}"
    assert chain_seq[2]["known"] == 1024 and chain_seq[2]["words"] == r_c3["words"], f"{label} chain_seq c3: {chain_seq[2]}"

    # Together c2 is cut at 1072, where c3 parts from it, so their yardstick is the text of 1072 words first and the question behind it in the same chat.
    text = make_q("text", long_prompt[:512] + c2_mid, most=1)
    after = [ask(binary, pack, lib, bus, [text, c], base_extra + ["--chats", "1", "--pass", "256"], env_override)[1] for c in (c2, c3)]
    assert all(r["known"] == 1072 for r in after), f"{label} next question known: {[r['known'] for r in after]}"
    chain_tog = ask(binary, pack, lib, bus, [c1, c2, c3], base_extra + ["--chats", "3", "--together", "--pass", "256"], env_override)
    assert chain_tog[0]["words"] == r_c1["words"], f"{label} chain_tog c1: {chain_tog[0]}"
    assert chain_tog[1]["known"] == 512 and chain_tog[1]["words"] == after[0]["words"], f"{label} chain_tog c2: {chain_tog[1]} vs {after[0]}"
    assert chain_tog[2]["known"] == 1072 and chain_tog[2]["words"] == after[1]["words"], f"{label} chain_tog c3: {chain_tog[2]} vs {after[1]}"

    # --- Suite 3: boundary len == pass + 1 (257 words with pass=256): exact repeat vs last-token diff ---
    assert short_prompt[0] != short_prompt[1]
    b_a = make_q("b_a", long_prompt[:256] + [short_prompt[0]], most=8)
    b_b = make_q("b_b", long_prompt[:256] + [short_prompt[1]], most=8)
    r_ba = ask(binary, pack, lib, bus, [b_a], base_extra + ["--chats", "1", "--pass", "256"], env_override)[0]
    r_bb = ask(binary, pack, lib, bus, [b_b], base_extra + ["--chats", "1", "--pass", "256"], env_override)[0]
    assert r_ba["words"] != r_bb["words"], "boundary prompts must produce distinct outputs"
    bnd = ask(binary, pack, lib, bus, [b_a, b_a, b_b], base_extra + ["--chats", "2", "--pass", "256"], env_override)
    assert bnd[1]["known"] == 256 and bnd[1]["words"] == r_ba["words"], f"{label} boundary exact repeat: {bnd[1]}"
    assert bnd[2]["known"] == 256 and bnd[2]["words"] == r_bb["words"], f"{label} boundary last-token diff: {bnd[2]}"

    print(
        f"{label}: all right (4096 seq known=4096, 1-slot known=4096, 4-chat together known=4144, "
        f"3-step chain seq 512->1024 & together 512->1072, 257-word repeat-vs-diff all exact)",
        flush=True,
    )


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
    short_prompt = json.loads((cases / "words.json").read_bytes())["prompt"]
    long_prompt = json.loads((cases / "long.json").read_bytes())["prompt"]
    assert len(short_prompt) == 162 and len(long_prompt) == 4211

    if args.times:
        assert mem_mib >= 30000, f"need 32 GB V100 for tp1, got {mem_mib} MiB"
        pack = args.root / "tp1"
        base = ["--longest", "65536"]
        run_suite(binary, pack, args.lib, bus, base, long_prompt, short_prompt, "tp1-12bit")
        # Timed 8-at-once and sequential 16,384-word document benchmark on 1x V100.
        doc16 = (long_prompt * 4)[:16352]
        qs = [make_q(f"doc_q{i}", doc16 + short_prompt[i * 16 : i * 16 + 30], most=4) for i in range(8)]
        tog = ask(binary, pack, args.lib, bus, qs, ["--longest", "32768", "--chats", "8", "--together", "--pass", "4096"])
        print("tp1 8-together 16K known:", [r["known"] for r in tog], "first_ms:", [round(r["first_us"] / 1000, 1) for r in tog], flush=True)
        seq = ask(binary, pack, args.lib, bus, qs, ["--longest", "32768", "--chats", "8", "--pass", "4096"])
        print("tp1 8-sequential 16K known:", [r["known"] for r in seq], "first_ms:", [round(r["first_us"] / 1000, 1) for r in seq], flush=True)
        return

    pack = args.root / "cut"
    room = min(max(free_mib - 1024, 5800) << 20, 8 << 30)
    base = ["--room", str(room), "--longest", "8192"]
    run_suite(binary, pack, args.lib, bus, base, long_prompt, short_prompt, "cut-12bit")
    run_suite(binary, pack, args.lib, bus, base, long_prompt, short_prompt, "cut-fp16", {"HONEYPOT_QWEN_TWELVE": "0"})


if __name__ == "__main__":
    main()
