# SPDX-License-Identifier: Apache-2.0
"""Do two earlier requests with different headers alter a later answer?

Run qwen_history.py first FILE URL on a fresh local server and repeat with
second in place of first on a fresh start of the same build and settings.
Use the four-card Qwen4 pack and --drafts 0. Add --plain to both runs to
exercise completions with disjoint first tokens on other models.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/bench"))
from prompts import ASK, Text
from stream import Server


# Public benchmark passages, fixed at the offsets and lengths of the failure.
PASSAGES = {
    "prose": (1798614041609677131, 0, 3819),
    "law": (1798614041617474998, 11738, 3866),
    "code": (1798614041623919398, 23523, 3960),
    "reasoning": (1798614041629325795, 35402, 3866),
}


def ask(server: Server, text: str, limit: int, plain: bool) -> tuple[list[int], list[int], int]:
    request = {"prompt": text} if plain else {"messages": [{"role": "user", "content": text}]}
    path = "/v1/completions" if plain else "/v1/chat/completions"
    result = server.request(path, dict(request, model=server.model, temperature=0, seed=1, max_tokens=limit, return_token_ids=True))
    choice, = result["choices"]
    prompt = (choice if plain else result)["prompt_token_ids"]
    answer, usage = choice["token_ids"], result["usage"]
    if not (len(prompt) == usage["prompt_tokens"] > 0 and 0 < len(answer) == usage["completion_tokens"] <= limit
            and all(type(x) is int for x in prompt + answer)):
        raise ValueError("Incomplete token IDs")
    return prompt, answer, usage["prompt_tokens_details"]["cached_tokens"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", choices=["first", "second"])
    parser.add_argument("file", type=Path)
    parser.add_argument("url")
    parser.add_argument("--plain", action="store_true")
    args = parser.parse_args()
    server = Server(args.url, "")
    source = Text(server).all
    first = args.run == "first"
    stamp = 1798616675999442249 if first else 1798616720469002830
    history, _, cached = ask(server, f"# {stamp}\n" + source[:19978], 1, args.plain)
    if cached:
        raise ValueError("Restart the server before each run")
    print(f"{server.model}, {len(history)} earlier tokens")
    prompts, answers = {}, {}
    for name, (header, start, length) in PASSAGES.items():
        body = f"# {header}\n" + source[start:start + length] + "\n\n---\n\n" + ASK[name]
        if args.plain:
            body = name + "\n" + body
        prompt, answer, cached = ask(server, body, 64, args.plain)
        print(f"{name}, {len(prompt)} input, {cached} cached, {len(answer)} output")
        if cached:
            raise ValueError(f"{name} reused {cached} tokens")
        prompts[name], answers[name] = prompt, answer
    if first:
        with args.file.open("x") as file:
            json.dump(dict(model=server.model, history=history, prompts=prompts, answers=answers), file)
        return
    old = json.loads(args.file.read_bytes())
    prior = old["history"]
    if old["model"] != server.model or old["prompts"] != prompts or len(prior) != len(history) or prior == history:
        raise ValueError("Need identical questions and distinct histories of equal length")
    failures = {}
    for name, answer in answers.items():
        before = old["answers"][name]
        if before != answer:
            failures[name] = next((i for i, (a, b) in enumerate(zip(before, answer), 1) if a != b), min(len(before), len(answer)) + 1)
    if failures:
        raise AssertionError(f"First changed token per answer {failures}")
    print(f"{sum(map(len, answers.values()))} identical answer tokens")


if __name__ == "__main__":
    main()
