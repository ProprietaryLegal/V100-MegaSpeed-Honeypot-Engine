# SPDX-License-Identifier: Apache-2.0
"""Prepare Qwen4's public witness and compare the complete ID streams."""
from pathlib import Path
import json
import re
import sys


def lines(path):
    return [json.loads(row) for row in path.read_text().splitlines()]


def prepare(pack, cases):
    from tokenizers import Tokenizer
    witness = Path(__file__).resolve().parents[3] / "tools/witness"
    sys.path.insert(0, str(witness))
    from prompts import Muse
    tok = Tokenizer.from_file(str(pack / "tokenizer.json"))

    def chat(turns):
        text = "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
        for role, words in turns:
            text += f"<|im_start|>{role}\n{words}<|im_end|>\n"
        return text + "<|im_start|>assistant\n<think>"

    class Source:
        encode = staticmethod(lambda text: tok.encode(text, add_special_tokens=False).ids)
        reverse = {i: k for k, i in tok.get_vocab().items()}

    from prompts import byte_alphabet
    source = Source()
    source.bytes = {c: i for i, c in enumerate(byte_alphabet())}
    trial = json.loads((cases / "words.json").read_bytes())
    print(json.dumps(trial))
    for i, case in enumerate(json.loads((cases / "page.json").read_bytes())):
        if i not in (3, 4, 7, 8, 11, 12, 15, 16):
            continue
        body = case["body"]
        tokens = source.encode(chat([("user", body["messages"][0]["content"])]))
        row = dict(name=case["name"], prompt=tokens, most=body["max_tokens"], ends=trial["ends"])
        if body["temperature"]:
            row["draw"] = dict(temperature=body["temperature"], seed=body["seed"])
        print(json.dumps(row))
    for q in lines(witness / "questions/public.jsonl"):
        if "turns" in q:
            turns = [("system", q["system"])]
            for i, turn in enumerate(q["turns"]):
                turns.append(("assistant", "<think></think>" + turn) if i % 2 else ("user", turn))
            tokens = source.encode(chat(turns))
        elif "seed" in q:
            _, tokens = Muse.source(source, q["seed"], q["tokens"])
        else:
            tokens = source.encode(q["prompt"])
        assert tokens and max(tokens) < 248077, q["name"]
        print(json.dumps(dict(name=q["name"], prompt=tokens, most=q["limit"])))
    for draw in [dict(temperature=1., top_k=64, top_p=.95, seed=7),
                 dict(temperature=1., top_p=1., seed=7)]:
        print(json.dumps(dict(trial, name="draw-" + str(draw.get("top_k", "full")), draw=draw)))


def compare(questions, plain, drafted):
    errors = []
    for q, a, b in zip(lines(questions), lines(plain), lines(drafted), strict=True):
        assert a["name"] == b["name"] == q["name"]
        assert a["words"] and b["words"]
        if a["words"] != b["words"] or a["end"] != b["end"]:
            first = next((i for i, (x, y) in enumerate(zip(a["words"], b["words"])) if x != y),
                         min(len(a["words"]), len(b["words"])))
            errors.append((q["name"], first, a["words"][first:first+1], b["words"][first:first+1]))
    if errors:
        raise ValueError(errors)
    print(len(lines(questions)), "answers identical")


def grade(questions: Path, answers: Path, trace: Path) -> None:
    """For sequential --matched runs, score all seven prefixes even if the desk checked fewer."""
    cases = list(zip(lines(questions), lines(answers), strict=True))
    temperatures = [q.get("draw", {}).get("temperature", 0.) for q, _ in cases]
    if len(cases) != 56 or any(q["name"] != a["name"] for q, a in cases):
        raise ValueError("expected all 56 answers in question order")
    for i in range(0, len(cases), 2):
        if temperatures[i:i+2] != [0, 1] or cases[i][0]["prompt"] != cases[i+1][0]["prompt"]:
            raise ValueError("expected 28 paired prompts at T=0 and T=1")
    accepted, checked, rounds = [0, 0], [0, 0], [0, 0]
    hits, offered, squared = [0, 0], [0, 0], [0., 0.]
    chat, pos = 0, 0
    proposal = None
    for line in trace.read_text().splitlines():
        if line.startswith("proposal "):
            proposal = list(map(int, re.findall(r"\d+", line)))
        elif line.startswith("verify "):
            current, width, taken = map(int, line.split()[1:])
            if current == chat + 1:
                chat, pos = current, 0
            if current != chat or proposal is None or len(proposal) != 15 or not 0 <= taken < width <= 8:
                raise ValueError(("invalid or concurrent verification", line))
            actual = cases[chat - 1][1]["words"]
            if pos >= len(actual) or proposal[0] != actual[pos]:
                raise ValueError(("proposal and target anchor differ", chat, pos))
            t = int(temperatures[chat - 1])
            accepted[t] += taken
            checked[t] += width - 1
            rounds[t] += 1
            right = True
            for j, word in enumerate(actual[pos+1:pos+8]):
                right = right and word == proposal[j + 1]
                hits[t] += right
                offered[t] += 1
                squared[t] += (proposal[j + 8] / 65535. - right) ** 2
            pos += taken + 1
            proposal = None
    if chat != len(cases):
        raise ValueError(("incomplete trace", chat))
    for t in range(2):
        print(f"T={t} {rounds[t]} rounds, accepted {accepted[t]}/{checked[t]}, "
              f"all available prefixes {hits[t]}/{offered[t]}, Brier {squared[t]/offered[t]:.8f}")


if __name__ == "__main__":
    {"prepare": prepare, "compare": compare, "grade": grade}[sys.argv[1]](*map(Path, sys.argv[2:]))
