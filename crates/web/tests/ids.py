# SPDX-License-Identifier: Apache-2.0
"""python ids.py OUT/release/examples/scripted. Test both vLLM wire layouts."""
# https://github.com/vllm-project/vllm/blob/main/vllm/entrypoints/openai/completion/protocol.py
# https://github.com/vllm-project/vllm/blob/main/vllm/entrypoints/openai/chat_completion/protocol.py
import json
import subprocess
import sys
from urllib.request import Request, urlopen
from urllib.error import HTTPError

end = 0x110000
hello = list(map(ord, "Hello 🌍!"))


def post(chat, **args):
    path = "/v1/chat/completions" if chat else "/v1/completions"
    data = json.dumps(dict(model="first", **args)).encode()
    return urlopen(Request(base + path, data, {"Content-Type": "application/json"}), timeout=5)


def check(chat, stream, expected, text, finish, *, question="AB", **opts):
    prompt = list(map(ord, question))
    body = {"messages": [{"role": "user", "content": question}]} if chat else {"prompt": prompt}
    if stream:
        body.update(stream=True, stream_options={"include_usage": True})
    with post(chat, **body, return_token_ids=True, **opts) as reply:
        if stream:
            lines = [line[6:].strip() for line in reply if line.startswith(b"data: ")]
            assert lines.pop() == b"[DONE]"
            docs = [json.loads(line) for line in lines]
            final = docs.pop()
            assert final["choices"] == [] and "prompt_token_ids" not in final
            usage = final["usage"]
        else:
            docs = [json.load(reply)]
            usage = docs[0]["usage"]
    assert usage["prompt_tokens_details"]["cached_tokens"] == 2
    assert usage["completion_tokens"] == len(expected)
    choices = [doc["choices"][0] for doc in docs]
    assert [part["prompt_token_ids"] for part in (docs if chat else choices) if "prompt_token_ids" in part] == [prompt]
    assert (docs if chat else choices)[0]["prompt_token_ids"] == prompt
    assert [word for c in choices for word in c["token_ids"]] == expected
    assert choices[-1]["finish_reason"] == finish and all(c["finish_reason"] is None for c in choices[:-1])
    parts = [c["delta" if stream else "message"].get("content", "") if chat else c["text"] for c in choices]
    assert "".join(parts) == text, parts
    if stream and "🌍" in text:
        assert choices[parts.index("🌍")]["token_ids"] == [ord("🌍")]
    return [(p, c["token_ids"]) for p, c in zip(parts, choices)]


def scored():
    # Stop text is invisible. Its sampled words still appear in the plain IDs.
    for stream in (False, True):
        with post(False, prompt=[65, 66], stop="llo", return_token_ids=True,
                  return_tokens_as_token_ids=True, logprobs=1, stream=stream) as r:
            docs = [json.loads(line[6:]) for line in r if line.startswith(b"data: {")] if stream else [json.load(r)]
        choices = [d["choices"][0] for d in docs]
        assert "".join(c["text"] for c in choices) == "He"
        assert [i for c in choices for i in c["token_ids"]] == hello[:5]
        for c in choices:
            assert (c["logprobs"] or {}).get("tokens", []) == [f"token_id:{i}" for i in c["token_ids"]], c
        assert [n for c in choices for n in (c["logprobs"] or {}).get("text_offset", [])] == [0, 1, 2, 2, 2]

    # As in vLLM, a completion names every word, also an end that ends nothing here, and each part has the scores of its own words.
    # Hello 🌍! is eight words; behind the end the script begins again. A stop that may come holds a word and its score back together.
    for opts, words in [(dict(ignore_eos=True, max_tokens=11), hello + [end, 72, 101]), (dict(), hello + [end]),
                        (dict(ignore_eos=True, max_tokens=11, stop="llx"), hello + [end, 72, 101])]:
        for stream in (False, True):
            with post(False, prompt=[65, 66], return_token_ids=True, return_tokens_as_token_ids=True, logprobs=1, stream=stream, **opts) as r:
                docs = [json.loads(line[6:]) for line in r if line.startswith(b"data: {")] if stream else [json.load(r)]
            choices = [d["choices"][0] for d in docs]
            assert [i for c in choices for i in c["token_ids"]] == words
            told = [(c["logprobs"] or {"tokens": [], "text_offset": []}) for c in choices]
            for c, logs in zip(choices, told):
                assert logs["tokens"] == [f"token_id:{i}" for i in c["token_ids"]], c
            text = "".join(c["text"] for c in choices)
            places = [n for logs in told for n in logs["text_offset"]]
            assert [text[n:n + 1] for i, n in zip(words, places) if i != end] == [chr(i) for i in words if i != end], places


def single_tool():
    # A single allowed call limits the actions, even when sampling must continue.
    tool = dict(type="function", function=dict(name="weather", parameters=dict(type="object")))
    args = dict(messages=[dict(role="user", content="lookup")], tools=[tool], parallel_tool_calls=False,
                return_token_ids=True, ignore_eos=True)
    expected = list(map(ord, "Checking."))
    for city in ("Paris", "Tokyo"):
        expected += [end+2, *map(ord, '{"city":"' + city + '"}'), end+3]
    expected += [end, ord("C")]
    for stream in (False, True):
        with post(True, **args, max_tokens=len(expected), stream=stream) as r:
            if stream:
                choices = [json.loads(line[6:])["choices"][0] for line in r if line.startswith(b"data: {")]
                calls = [t for c in choices for t in c["delta"].get("tool_calls", []) if t.get("id")]
            else:
                choices = json.load(r)["choices"]
                calls = choices[0]["message"]["tool_calls"]
        assert choices[-1]["finish_reason"] == "length"
        assert [i for c in choices for i in c["token_ids"]] == expected
        assert [t["function"]["name"] for t in calls] == ["weather"]


def tests():
    single_tool()
    scored()
    for chat in (False, True):
        for stream in (False, True):
            check(chat, stream, hello + [end], "Hello 🌍!", "stop")
            after = check(chat, stream, hello + [end, 72, 101], "Hello 🌍!He", "length", ignore_eos=True, max_tokens=11)
            if stream:
                # vLLM sends one piece a step of the engine, with the numbers of that step, also when its text is empty or held back.
                assert after[-4:-1] == [("", [end]), ("H", [72]), ("e", [101])], after
            stopped = check(chat, stream, hello[:5], "Hel", "stop", stop="lo", ignore_eos=True, max_tokens=11)
            full_stop = check(chat, stream, hello[:5], "He", "stop", stop="llo", ignore_eos=True, max_tokens=11)
            if stream:
                # For "lo", the second l releases the first l. For "llo" none of the three has text. Each is told by its number when it comes.
                assert stopped[-3:] == [("", [108]), ("l", [108]), ("", [111])], stopped
                assert full_stop[-3:] == [("", [108]), ("", [108]), ("", [111])], full_stop
            check(chat, stream, hello[:4], "Hell", "length", stop="llo", max_tokens=4)
            held = check(chat, stream, hello, "Hello 🌍!", "length", stop="Hex", max_tokens=8)
            if stream:
                assert [part for part in held if part[1]][:3] == [("", [72]), ("", [101]), ("H", [108])], held
        for field in ("ignore_eos", "return_token_ids", "logprobs"):
            try:
                body = {"messages": [{"role": "user", "content": "AB"}]} if chat else {"prompt": "AB"}
                post(chat, **body, **{field: 6})
            except HTTPError as e:
                assert e.code == 400 and field in json.load(e)["error"]["message"]
            else:
                raise AssertionError(field)
    for value in (-1, 0x110006, 2.25, [65], False):
        try:
            post(False, prompt=[65, value])
        except HTTPError as e:
            assert e.code == 400 and json.load(e)["error"]["param"] == "prompt[1]"
        else:
            raise AssertionError(value)
    with post(False, prompt=[0, 0x110005, 65, 65], return_token_ids=True) as r:
        assert json.load(r)["choices"][0]["prompt_token_ids"] == [0, 0x110005, 65, 65]
    with post(False, prompt="AB", return_token_ids=False) as r:
        assert "token_ids" not in json.load(r)["choices"][0]
    prompt = list(range(1_000_000))
    with post(False, prompt=prompt, return_token_ids=True, max_tokens=1) as r:
        doc = json.load(r)
        assert doc["choices"][0]["prompt_token_ids"] == prompt
        assert doc["usage"]["prompt_tokens"] == len(prompt)
        assert doc["choices"][0]["token_ids"] == [72]
    print("one million numeric prompt IDs round-tripped in order")
    print("both routes: prompt, end, stop, length, held words, IDs and cached usage passed")


with subprocess.Popen([sys.argv[1]], stdout=subprocess.PIPE, text=True) as server:
    try:
        base = server.stdout.readline().strip()
        tests()
    finally:
        server.terminate()
