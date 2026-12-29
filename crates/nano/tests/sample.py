# SPDX-License-Identifier: Apache-2.0
"""Compare the real Nano server at zero and three drafts, including mixed requests."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import http.client
import json
import math
from pathlib import Path
import threading

from serve import ANSWER, PROMPT, headers, verify


def compact_city(content: str, city: str) -> None:
    # JSON permits Unicode escapes in either literal. Decode only the
    # two strings. All three punctuation marks must be adjacent, so
    # whitespace, duplicate members and trailing text still fail.
    decoder = json.JSONDecoder()
    assert content.startswith("{"), content
    name, end = decoder.raw_decode(content, 1)
    assert name == "capital" and content[end:end+1] == ":", content
    value, end = decoder.raw_decode(content, end+1)
    assert value == city and content[end:] == "}", content
    assert json.loads(content) == {"capital": city}


def exercise(port: int, cut: bool = False, crowd: int = 0, swap_seeds: bool = False) -> list:
    expected = [116232] if cut else ANSWER
    def ask(body: dict, chat: bool = True) -> dict:
        conn = http.client.HTTPConnection("127.0.0.1", port)
        path = "/v1/chat/completions" if chat else "/v1/completions"
        try:
            data = dict(body, model="nano", return_token_ids=True)
            conn.request("POST", path, json.dumps(data), headers())
            response = conn.getresponse()
            reply = json.loads(response.read())
            if response.status != 200:
                raise AssertionError((path, response.status, reply))
            answer = reply["choices"][0]
            assert len(answer["token_ids"]) == reply["usage"]["completion_tokens"]
            answer["input_ids"] = (reply if chat else answer)["prompt_token_ids"]
            return answer
        finally:
            conn.close()

    greedy = dict(prompt=PROMPT, temperature=0, max_tokens=len(expected),
                  logprobs=3, return_tokens_as_token_ids=True)
    raw = ask(greedy, False)
    verify(raw["token_ids"], expected)
    logs = raw["logprobs"]
    assert logs["tokens"] == [f"token_id:{i}" for i in expected]
    for token, score, leaders in zip(logs["tokens"], logs["token_logprobs"], logs["top_logprobs"], strict=True):
        assert len(leaders) == 3 and score == leaders[token] == max(leaders.values()) <= 0
    print(f"Greedy scores match {len(expected)} reference IDs", flush=True)

    def question(country: str) -> dict:
        return dict(messages=[dict(role="user", content=f"Name the capital of {country}. Explain its history in detail.")],
                    chat_template_kwargs={"enable_thinking": False}, temperature=0.7, top_p=0.95, seed=7,
                    max_tokens=24, logprobs=True, top_logprobs=3, return_tokens_as_token_ids=True)

    def scored(body: dict) -> list:
        res = ask(body)
        ids, lines = res["token_ids"], res["logprobs"]["content"]
        # The chat endpoint scores content only. Plain completions name
        # every token, including the Tekken thinking delimiters 34 and 35.
        raw_body = {k: v for k, v in body.items() if k not in ("messages", "chat_template_kwargs", "top_logprobs")}
        raw = ask(dict(raw_body, prompt=res["input_ids"], logprobs=3), False)
        verify(raw["token_ids"], ids)
        table = raw["logprobs"]
        logs = list(zip(table["tokens"], table["token_logprobs"], table["top_logprobs"], strict=True))
        assert len(ids) == len(logs) == body["max_tokens"], (res["finish_reason"], ids, len(logs))
        visible = []
        thinking = False
        for word, (name, value, top) in zip(ids, logs, strict=True):
            assert name == f"token_id:{word}" and value == top[name]
            assert len(top) in (3, 4) and all(math.isfinite(x) and x <= 0 for x in top.values())
            leaders = sorted(top.items(), key=lambda item: -item[1])[:3]
            assert sum(math.exp(x) for _, x in leaders) <= 1.00001
            if word == 34:
                thinking = True
            elif word == 35:
                thinking = False
            elif not thinking:
                visible.append((name, value, leaders))
        assert len(visible) == len(lines), (ids, [line["token"] for line in lines])
        for (name, value, leaders), item in zip(visible, lines, strict=True):
            assert item["token"] == name and item["logprob"] == value
            assert [(l["token"], l["logprob"]) for l in item["top_logprobs"]] == leaders
        return [ids, table]

    base = question("France")
    penalized = dict(question("Italy"), frequency_penalty=0.5, presence_penalty=0.25,
                     repetition_penalty=1.1, top_k=32, min_p=0.05)
    single = [scored(base), scored(penalized)]
    assert scored(dict(base, seed=123))[0] != single[0][0]
    forced = ask(dict(greedy, max_tokens=1, logit_bias={str(ANSWER[5]): 100}), False)
    verify(forced["token_ids"], [ANSWER[5]])
    print("Seed, penalties, top-k/p, min-p and bias checked", flush=True)
    gate = threading.Barrier(3)

    def beside(which: int) -> list:
        gate.wait()
        if which == 2:
            return ask(dict(prompt=PROMPT, temperature=0, max_tokens=len(expected)), False)["token_ids"]
        return scored([base, penalized][which])

    with ThreadPoolExecutor(3) as pool:
        mixed = list(pool.map(beside, range(3)))
    verify(mixed[2], expected)
    for i in (0, 1):
        verify(mixed[i][0], single[i][0])
        assert mixed[i][1] == single[i][1], f"neighbours changed scores of chat {i}"
    print("Mixed greedy and sampled chats match separate IDs and scores", flush=True)

    # The plain route can put two speculative chains through the same
    # score exchange. Its seeds and positions must stay with each chat.
    unscored = {k: v for k, v in base.items() if k not in ("logprobs", "top_logprobs", "return_tokens_as_token_ids")}
    seeds = [7, 123, 19]
    verify(ask(unscored)["token_ids"], single[0][0])
    # Two seeds can give the same short, factual opening. Use the live
    # multi-chat temperature and enough history to distinguish all three.
    unscored.update(temperature=1, top_p=1, max_tokens=64)
    separate = [ask(dict(unscored, seed=seed))["token_ids"] for seed in seeds]
    for seed, ids in zip(seeds, separate, strict=True):
        reference = dict(base, seed=seed, temperature=1, top_p=1, max_tokens=64)
        verify(ids, scored(reference)[0])
    assert len({tuple(ids) for ids in separate}) == len(seeds), separate
    together = threading.Barrier(len(seeds))

    def plain(seed: int) -> list[int]:
        together.wait()
        return ask(dict(unscored, seed=seed))["token_ids"]

    with ThreadPoolExecutor(len(seeds)) as pool:
        for ids, merged in zip(separate, pool.map(plain, seeds), strict=True):
            verify(merged, ids)
    print("Plain draws retain distinct seeds beside other chains", flush=True)
    if crowd:
        # Use the benchmark's seeds. Only the number and order of
        # neighbours should change between the two sets of answers.
        batch = list(range(1, crowd + 1))
        alone = [ask(dict(unscored, seed=seed))["token_ids"] for seed in batch]
        assert len({tuple(ids) for ids in alone}) > 1, "inconclusive: indistinguishable seeds"
        together = threading.Barrier(crowd)
        with ThreadPoolExecutor(crowd) as pool:
            combined = list(pool.map(plain, reversed(batch)))
        if swap_seeds:
            alone = alone[1:] + alone[:1]
        for ids, merged in zip(reversed(alone), combined, strict=True):
            verify(merged, ids)
        print(f"All {crowd} seed streams match their solo IDs in reverse submission order", flush=True)
    shape = dict(type="object", properties={"capital": dict(type="string", enum=["Paris"])},
                 required=["capital"], additionalProperties=False)
    form = dict(type="json_schema", json_schema=dict(name="city", strict=True, schema=shape))
    constrained = ask(dict(base, response_format=form, max_tokens=64))
    compact_city(constrained["message"]["content"], "Paris")
    if not cut:
        assert constrained["message"]["content"] == '{"capital":"Paris"}', constrained["token_ids"]
    shape["properties"]["capital"]["enum"] = ["Paris, France"]
    spaced = ask(dict(base, response_format=form, max_tokens=64))
    compact_city(spaced["message"]["content"], "Paris, France")
    print("Strict JSON matched both schemas and preserved the space in a string", flush=True)
    return [*single, *separate, constrained["token_ids"], spaced["token_ids"]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", type=int)
    parser.add_argument("--cut", action="store_true")
    parser.add_argument("--crowd", type=int, choices=range(2, 25), default=0)
    parser.add_argument("--swap-seeds", action="store_true", help="rotate the expected answers to test detection")
    files = parser.add_mutually_exclusive_group()
    files.add_argument("--record", type=Path, help="save the responses from a run with drafts off")
    files.add_argument("--compare", type=Path, help="require the same responses with drafts on")
    args = parser.parse_args()
    if args.swap_seeds and not args.crowd:
        parser.error("--swap-seeds requires --crowd")
    observed = exercise(args.port, args.cut, args.crowd, args.swap_seeds)
    if args.record:
        with args.record.open("x") as file:
            json.dump(observed, file)
    if args.compare:
        reference = json.loads(args.compare.read_text())
        for actual, expected in zip(observed[:2], reference[:2], strict=True):
            verify(actual[0], expected[0])
            assert actual[1] == expected[1], "drafting changed log probabilities"
        for actual, expected in zip(observed[2:], reference[2:], strict=True):
            verify(actual, expected)
        print("All sampled words, scores and constrained IDs match with drafts off and on")
