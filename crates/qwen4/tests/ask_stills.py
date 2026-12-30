# SPDX-License-Identifier: Apache-2.0
"""URL ASKED OUTPUT [forward|reverse|time]. ASKED is the directory from
deepseek/tests/pictures.py. Compare with --compare PUBLIC FORWARD REVERSE.
Use a fresh server for each order. Time the first nonempty piece of content.
"""
import http.client
import json
from pathlib import Path
import sys
from time import perf_counter
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).parents[2] / "deepseek/tests"))
from ask_pictures import Turn, is_right, of_openai


def ask(url: str, photos: list[Path], question: str, limit: int) -> tuple[str, float]:
    turn = Turn("user", [*(photo.read_bytes() for photo in photos), question])
    data = json.dumps({"model": "qwen4-35b-a3b", "messages": [of_openai(turn)], "enable_thinking": False,
                       "temperature": 0, "stream": True, "max_tokens": limit}).encode()
    conn = http.client.HTTPConnection(urlsplit(url).netloc, timeout=120)
    start = perf_counter()
    conn.request("POST", "/v1/chat/completions", data, {"Content-Type": "application/json"})
    reply = conn.getresponse()
    if reply.status != 200:
        raise RuntimeError(f"{reply.status} {reply.read().decode()}")
    words = []
    first = None
    for line in reply:
        if not line.startswith(b"data:"):
            continue
        if line[5:].strip() == b"[DONE]":
            reply.read()
            break
        event = json.loads(line[5:])
        if "error" in event:
            raise RuntimeError(event["error"])
        for choice in event["choices"]:
            delta = choice["delta"]
            assert not (delta.get("reasoning_content") or delta.get("reasoning")), delta
            if delta.get("content"):
                if first is None:
                    first = perf_counter() - start
                words.append(delta["content"])
    else:
        raise ValueError("incomplete event stream")
    conn.close()
    if first is None:
        raise ValueError(f"no answer to {question}")
    return "".join(words), first


def run(url: str, asked: Path, out: Path, order: str) -> None:
    questions = [json.loads(line) for line in (asked / "questions.jsonl").read_text().splitlines()]
    assert len(questions) == 45
    with out.open("x") as file:
        if order == "time":
            # Distinct files, so both prompts see empty caches for every picture.
            pages = ["states.png", "sections.png", "amounts.png", "columns.png", "planets.png",
                     "numbers.png", "boxes.png", "editor.png", "terminal.png"]
            for names in (pages[:1], pages[1:]):
                words, first = ask(url, [asked / name for name in names], "What is on the first page? Answer briefly.", 32)
                row = {"pictures": names, "reply": words, "first": first}
                print(json.dumps(row), file=file, flush=True)
                print(len(names), first, words, flush=True)
            return
        assert order in ("forward", "reverse")
        if order == "reverse":
            questions.reverse()
        score = 0
        for q in questions:
            words, first = ask(url, [asked / name for name in q["pictures"]], q["question"], 200)
            right = is_right(words, q["right"], q["wrong"])
            score += right
            row = {"name": q["name"], "kind": q["kind"], "reply": words, "good": right, "first": first}
            print(json.dumps(row), file=file, flush=True)
            print(q["name"], "yes" if right else "no", round(first, 3), repr(words[:96]), flush=True)
        print(score, "of", len(questions), flush=True)


def compare(*paths: Path) -> None:
    lines = [[json.loads(s) for s in path.read_text().splitlines()] for path in paths]
    public, forward, reverse = lines
    assert len(public) == len(forward) == len(reverse) == 45
    assert len({q["name"] for q in public}) == 45
    changed = []
    for p, a, b in zip(public, forward, reversed(reverse), strict=True):
        assert p["name"] == a["name"] == b["name"]
        if a["reply"] != b["reply"]:
            changed.append(a["name"])
        if a["good"] != p["good"]:
            print(a["name"], "public", p["reply"], "new", a["reply"])
    scores = [sum(q["good"] for q in lap) for lap in lines]
    print("of 45, public and both orders", scores, "different words", changed)
    assert not changed and min(scores[1:]) >= scores[0]


if __name__ == "__main__":
    if sys.argv[1] == "--compare":
        compare(*map(Path, sys.argv[2:]))
    else:
        run(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4])
