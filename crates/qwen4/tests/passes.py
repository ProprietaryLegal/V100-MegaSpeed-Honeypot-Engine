# SPDX-License-Identifier: Apache-2.0
"""Run the 32-word CPU case and both sides of the 4,096-row boundary."""
import json
from pathlib import Path
import subprocess
import sys


def run(cases, binary, args):
    def load(file):
        return json.loads((cases/file).read_bytes())
    expected = load("expected.json")["ids"]
    short, long = load("words.json"), load("long.json")
    assert len(short["prompt"]) == 162 and len(long["prompt"]) == 4211
    def draw(k):
        return dict(short, most=1, draw=dict(temperature=1, top_k=k, top_p=1, seed=1228))
    questions = [short, long, draw(1), draw(0)]
    answers = []
    for size in [4096, 8]:
        free = subprocess.check_output(["nvidia-smi", "-i", args[args.index("--card")+1],
                                        "--query-gpu=memory.free", "--format=csv,noheader,nounits"])
        print("pass", size, "free MiB", int(free), flush=True)
        if int(free) < 5800:
            raise RuntimeError("not enough free memory for the trial")
        cmd = [binary, "words", *args, "--pass", str(size)]
        data = "".join(json.dumps(item)+"\n" for item in questions)
        got = subprocess.run(cmd, input=data, text=True, stdout=subprocess.PIPE, check=True)
        rows = [json.loads(line)["words"] for line in got.stdout.splitlines()]
        print("pass", size, rows, flush=True)
        assert len(rows) == len(questions)
        assert rows[0] == expected and rows[2] == expected[:1]
        assert len(rows[1]) == 4 and len(rows[3]) == 1
        answers.append(rows)
    assert answers[0] == answers[1], "pass size changed an answer"
    print("32/32 exact, 4211 prompt tokens agree across the pass boundary, both draws agree")


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2], sys.argv[3:])
