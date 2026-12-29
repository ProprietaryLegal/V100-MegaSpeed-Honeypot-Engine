# SPDX-License-Identifier: Apache-2.0
"""Run against the local scripted door, then its Muse model and a paper server."""
from concurrent.futures import ThreadPoolExecutor
import json
import subprocess
import sys
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import jsonschema


def post(path="chat/completions", *, model="first", bad=None, **params):
    data = {"model": model, "messages": [{"role": "user", "content": "Hello"}], **params}
    if path == "completions":
        del data["messages"]
    try:
        with urlopen(Request(url + "/v1/" + path, json.dumps(data).encode(),
                             {"Content-Type": "application/json"})) as response:
            assert bad is None, data
            if data.get("stream"):
                return [json.loads(line[6:]) for line in response
                        if line.startswith(b"data: ") and b"[DONE]" not in line]
            return json.load(response)
    except HTTPError as exc:
        body = exc.read().decode()
        assert bad and exc.code == 400 and bad in body, (data, body)


def scripted():
    for stream in [False, True]:
        reply = post(stream=stream, logprobs=True, top_logprobs=2,
                     presence_penalty=-1, frequency_penalty=2, repetition_penalty=1.5,
                     logit_bias={"72": 10}, top_k=64, min_p=.01)
        choices = [r["choices"][0] for r in (reply if stream else [reply])]
        logs = [item for c in choices if c["logprobs"] for item in c["logprobs"]["content"]]
        assert bytes(b for item in logs for b in item["bytes"]).decode() == "Hello 🌍!"
        assert all(len(item["top_logprobs"]) == 2 and item["logprob"] < 0 for item in logs)
    # a client that compares words of the model asks for their numbers; without the setting the same words have names
    words = post(logprobs=True, top_logprobs=1, return_tokens_as_token_ids=True)["choices"][0]["logprobs"]["content"]
    assert all(name["token"].startswith("token_id:") for item in words for name in [item, *item["top_logprobs"]])
    assert bytes(b for item in words for b in item["bytes"]).decode() == "Hello 🌍!"
    for stop, text in [("lo", "Hel"), ("llx", "Hello 🌍!")]:
        item = post(stop=stop, logprobs=True)["choices"][0]
        assert item["message"]["content"] == text
        assert "".join(entry["token"] for entry in item["logprobs"]["content"]) == text
    for key, value in [("presence_penalty", 3), ("frequency_penalty", -3),
                       ("repetition_penalty", 0), ("logit_bias", {"72": 101}),
                       ("logit_bias", {"1114119": 1}), ("top_logprobs", 1),
                       ("guided_regex", "(?=a)")]:
        post(bad=key, **{key: value})
    post(bad="top_logprobs", logprobs=True, top_logprobs=21)
    # Messages takes no setting of another route: what it does not know it leaves alone, as for the hints newer clients send.
    assert "logprobs" not in post("messages", max_tokens=10, logprobs=True)


def formed():
    schema = {"type": "object", "properties": {"city": {"type": "string"}},
              "required": ["city"], "additionalProperties": False}
    user = lambda text: [{"role": "user", "content": text}]

    def chat(text="JSON", **options):
        return post(model="muse", messages=user(text), **options)["choices"][0]

    def check(body):
        data = json.loads(body)
        jsonschema.validate(data, schema)
        assert data == {"city": "Paris"}

    fmt = {"type": "json_schema", "json_schema": {"name": "place", "schema": schema, "strict": True}}
    for opts in [dict(response_format=fmt), dict(response_format={"type": "json_object"}),
                 dict(guided_json=schema), dict(guided_json=json.dumps(schema))]:
        item = chat(**opts, logprobs=True)
        assert item["finish_reason"] == "stop"
        check(item["message"]["content"])
        check(bytes(b for l in item["logprobs"]["content"] for b in l["bytes"]))
    spaced = chat("SPACE", guided_choice=[" "], logprobs=True)
    space, = spaced["logprobs"]["content"]
    assert space["bytes"] == [32], spaced
    assert chat("DIGIT", guided_choice=["7"])["message"]["content"] == "7"
    for opts in [dict(guided_regex="P[a-z]+"), dict(guided_choice=["Paris", "Tokyo"])]:
        assert chat("CHOOSE", **opts)["message"]["content"] == "Paris"
    check(post("messages", model="muse", max_tokens=128, output_config={
        "format": {"type": "json_schema", "schema": schema}})["content"][-1]["text"])
    named = {"type": "function", "function": {"name": "weather"}}
    tool = {"type": "function", "function": {"name": "weather", "strict": True, "parameters": schema}}
    other = {"type": "function", "function": dict(tool["function"], name="time")}
    free = chat("AUTO FREE UNCONSTRAINED", tools=[tool], tool_choice="auto")
    assert free["message"]["content"] == "Hello"
    for choice in [named, "required", "auto"]:
        item = chat("CALL WEATHER", tools=[other, tool], tool_choice=choice)
        assert item["finish_reason"] == "tool_calls"
        call, = item["message"]["tool_calls"]
        assert call["function"]["name"] == "weather"
        check(call["function"]["arguments"])
    for choice in [{"type": "any"}, {"type": "tool", "name": "weather"}]:
        reply = post("messages", model="muse", messages=user("CALL WEATHER"), max_tokens=128,
                     tools=[{"name": "weather", "strict": True, "input_schema": schema}], tool_choice=choice)
        assert reply["stop_reason"] == "tool_use"
        check(json.dumps(reply["content"][-1]["input"]))
    post(model="muse", bad="guided_choice", guided_choice=["Paris"], guided_json=schema)
    assert chat(response_format=fmt, max_tokens=3)["finish_reason"] == "length"
    ordinary = lambda: chat("UNCONSTRAINED", seed=7, return_token_ids=True)["token_ids"]
    expected = ordinary()
    with ThreadPoolExecutor(4) as pool:
        jobs = [pool.submit(ordinary) for _ in range(2)]
        check(pool.submit(chat, response_format=fmt).result()["message"]["content"])
        for job in jobs:
            assert job.result() == expected
    print("Muse HTTP, desk drafts, JSON Schema, tools, lengths and neighbours passed")


if __name__ == "__main__":
    with subprocess.Popen(sys.argv[1:], stdout=subprocess.PIPE, text=True) as server:
        try:
            url = server.stdout.readline().strip()
            (formed if len(sys.argv) > 2 else scripted)()
        finally:
            server.terminate()
