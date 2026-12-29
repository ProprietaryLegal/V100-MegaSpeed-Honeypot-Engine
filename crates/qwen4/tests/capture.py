# SPDX-License-Identifier: Apache-2.0
"""Real first pass with each layer seeded by the preceding Transformers residual.
Retain the inputs and the CPU result. Large immutable inputs stay in rank0.hpk.
"""
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import torch
from paper import Card, line
from reference import prompt


def fields(op):
    kind, name = op.split("_", 1)
    doors = (Path(__file__).resolve().parents[3]/"kernels"/kind/"doors.def").read_text()
    definition = doors.split("door "+name+" ", 1)[1].split("\ndoor ", 1)[0]
    return {k: (mode, ty) for k, mode, ty in re.findall(
        r"^  (\w+)\s+(?:maybe )?(in|work|out|inout)\s+(\w+)\s+", definition, re.M)}


def capture(card, step, path, rows):
    op = step["op"]
    args = dict(rows=rows)
    args.update(step["constants"])
    if op == "attention_indexed":
        args["pages"] = len(card.i("table"))
    data = dict(args=args, weights={}, buffers={}, results={})
    for key, (at, length) in card.fields.items():
        mode, ty = fields(op)[key]
        if at < card.weights.size:
            data["weights"][key] = [card.weights.offset + at, length]
        else:
            data["buffers"][key] = [mode, length]
            if mode in ("in", "inout"):
                card.bytes(at, length).tofile(path/(op+"."+key+".in"))
            if mode in ("out", "inout"):
                data["results"][key] = ty
    getattr(card, op)(**step["constants"])
    for key in data["results"]:
        card.bytes(*card.fields[key]).tofile(path/(op+"."+key+".out"))
    (path/(op+".json")).write_text(json.dumps(data))
    print(op, args, flush=True)


def separate(steps):
    # Keep the two independent operands for the bitwise fusion check.
    # Re-seed the residual at the injection boundary before the RMS read.
    for step in steps:
        if "copy" in step:
            continue
        if step["op"] == "state_add_mix":
            fields = step["fields"]
            yield dict(op="state_inject", constants={}, fields={k: fields[k] for k in ("wide", "gains", "result")})
            yield dict(op="state_mix", constants={}, fields={k: v for k, v in fields.items() if k != "result"})
        elif step["op"] == "experts_direct":
            # The tests expand these groups and compare every direct slot.
            yield dict(step, op="experts_route")
        else:
            yield step


@torch.inference_mode()
def run(binary, folder, root, hf, dest, rows=8):
    dest.mkdir()
    ids = prompt(root).flatten().numpy().astype("<u4")[:rows]
    residual = np.load(hf)["rows"]
    with subprocess.Popen([binary, folder, "--capture"], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as driver:
        driver.stdin.write(len(ids).to_bytes(4, "little") + ids.tobytes())
        driver.stdin.flush()
        card = Card(folder, driver.stdout)
        request = line(driver.stdout)
        card.put(driver.stdout, request["puts"])
        assert driver.wait() == 0
    assert card.layers == 4 and request["rows"] == rows and request["prompt"] == 0
    for transfer in request["copies"]:
        card.copy(*transfer)
    inject = 0
    seen = set()
    for step in separate(request["steps"]):
        card.fields = step["fields"]
        op = step["op"]
        if op == "head_greedy_half":
            # Ask for all eight rows, as on verification.
            step["constants"]["rows"] = 8
            card.fields["input"][0] -= 7 * 4096
            for key in ("input", "scores", "best"):
                card.fields[key][1] *= 8
        if (inject >= 2 or op == "state_expand") and op not in seen:
            capture(card, step, dest, 8 if op == "head_greedy_half" else rows)
            seen.add(op)
        else:
            getattr(card, op)(**step["constants"])
        if op == "state_inject":
            inject += 1
            if inject % 2 == 0:
                card.f("wide").copy_(torch.from_numpy(residual[inject//2-1, :rows].reshape(-1)))
    assert len(seen) == 11 and inject == 8


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:6]), rows=int(sys.argv[6]) if len(sys.argv) == 7 else 8)
