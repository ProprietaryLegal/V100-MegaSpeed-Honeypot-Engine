# SPDX-License-Identifier: Apache-2.0
"""Ask the same questions separately and together, then extend the real CPU answer."""
import json
from pathlib import Path
import subprocess
import sys


def check(folder, binary, args):
    def read(name):
        return json.loads((folder/name).read_bytes())
    original = read("words.json")
    expected = read("expected.json")["ids"]

    def run(requests, together):
        cmd = [binary, "words", *args]
        if together:
            cmd.append("--together")
        data = "".join(json.dumps(q)+"\n" for q in requests)
        answers = [json.loads(s) for s in subprocess.check_output(cmd, input=data, text=True).splitlines()]
        if len(answers) != len(requests):
            raise ValueError("lost a chat")
        return answers

    cases = [original]
    for i in range(1, 8):
        cases.append(dict(original, prompt=original["prompt"][i:], most=5,
                          draw=dict(temperature=1, top_p=0.95, top_k=0 if i % 2 else 40, seed=1228+i)))
    continuation = dict(original, prompt=original["prompt"]+expected[:16], most=len(expected)-16)
    parent, branch = run([original, continuation], True)
    if parent["words"] != expected or branch["words"] != expected[16:] or branch["known"] != len(original["prompt"]):
        raise ValueError(f"incorrect fork at {branch['known']} with {branch['words']}")
    print("writer and fork matched CPU, copied at", branch["known"], flush=True)
    alone = run([continuation, original, *cases[1:]], False)
    if alone[0]["words"] != expected[16:] or alone[1]["words"] != expected:
        raise ValueError("wrong CPU answer")
    for count in (2, 4, 8):
        together = run(cases[:count], True)
        for i, (a, b) in enumerate(zip(alone[1:count+1], together, strict=True)):
            if a["words"] != b["words"]:
                raise ValueError(f"{count} writers, chat {i}: {a} != {b}")
        print(count, "concurrent answers match solo, including all 32 reference IDs", flush=True)
    resumed = run([dict(original, most=16), continuation], False)[1]
    if resumed["known"] != len(continuation["prompt"]) - 1 or resumed["words"] != expected[16:]:
        raise ValueError(f"no matching state resume: {resumed}")
    print("eight solo and concurrent answers agree, resumed at", resumed["known"])


if __name__ == "__main__":
    check(Path(sys.argv[1]), sys.argv[2], sys.argv[3:])
