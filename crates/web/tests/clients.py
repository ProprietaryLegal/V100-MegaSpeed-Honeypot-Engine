# SPDX-License-Identifier: Apache-2.0
"""python clients.py OUT/release/examples/scripted"""
# https://developers.openai.com/api/reference/resources/chat
# https://developers.openai.com/api/reference/resources/completions/methods/create
# https://developers.openai.com/api/reference/resources/responses/methods/create
# https://platform.claude.com/docs/en/api/messages/create
# https://platform.claude.com/docs/en/api/messages/count_tokens
# https://platform.claude.com/docs/en/build-with-claude/streaming
import json
import subprocess
import sys

import anthropic
import openai

model = "first"
user = [{"role": "user", "content": "lookup"}]
schema = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
tool = {"type": "function", "function": {"name": "weather", "parameters": schema}}


def curl(url, path, body=None, status=200):
    args = ["curl", "--silent", "--show-error", "--max-time", "5", "--write-out", "\n%{http_code}", url + path]
    if body is not None:
        args.extend(["--json", json.dumps(body)])
    data, code = subprocess.check_output(args).rsplit(b"\n", 1)
    assert int(code) == status, (code, data)
    return data.decode() if path == "/metrics" else json.loads(data)


def check_chat(client):
    assert [m.id for m in client.models.list()] == [model, "second"]
    args = dict(model=model, messages=user, tools=[tool], tool_choice={"type": "function", "function": {"name": "weather"}},
                reasoning_effort="high", max_completion_tokens=100, parallel_tool_calls=False, n=1,
                temperature=0.5, top_p=0.7, seed=42, user="sdk", metadata={"run": "sdk"}, store=False,
                extra_body={"top_k": 7, "min_p": 0.1, "chat_template_kwargs": {"enable_thinking": True}})
    reply = client.chat.completions.create(**args)
    choice = reply.choices[0]
    assert choice.finish_reason == "tool_calls"
    assert choice.message.reasoning_content == "Plan"
    assert choice.message.reasoning == "Plan"
    assert choice.message.content == "Checking."
    call, = choice.message.tool_calls
    assert call.function.name == "weather" and json.loads(call.function.arguments) == {"city": "Paris"}
    assert reply.usage.prompt_tokens_details.cached_tokens == 2
    history = user + [choice.message.model_dump(),
                      {"role": "tool", "tool_call_id": call.id, "content": "17 C"}]
    follow = client.chat.completions.create(model=model, messages=history, tools=[tool], tool_choice="none")
    assert follow.choices[0].message.content == "Hello 🌍!"
    assert follow.usage.prompt_tokens == len('lookupPlanChecking.weather{"city":"Paris"}17 C')
    chunks = list(client.chat.completions.create(**args, stream=True, stream_options={"include_usage": True}))
    assert len({c.id for c in chunks}) == 1
    assert chunks[-1].choices == [] and chunks[-1].usage.completion_tokens > 0
    assert all(c.usage is None for c in chunks[:-1])
    assert chunks[-2].choices[0].finish_reason == "tool_calls"
    deltas = [c.choices[0].delta for c in chunks[:-1]]
    assert deltas[0].role == "assistant"
    assert "".join(getattr(d, "reasoning_content", "") or "" for d in deltas) == "Plan"
    assert "".join(getattr(d, "reasoning", "") or "" for d in deltas) == "Plan"
    assert "".join(d.content or "" for d in deltas) == "Checking."
    calls = [t for d in deltas for t in d.tool_calls or []]
    assert calls[0].id and calls[0].function.name == "weather" and {t.index for t in calls} == {0}
    assert json.loads("".join(t.function.arguments or "" for t in calls)) == {"city": "Paris"}
    args.update(tool_choice="required", parallel_tool_calls=True)
    calls = client.chat.completions.create(**args).choices[0].message.tool_calls
    assert [json.loads(c.function.arguments)["city"] for c in calls] == ["Paris", "Tokyo"]
    assert len({c.id for c in calls}) == 2
    args.update(tool_choice="none", reasoning_effort="none", extra_body={})
    answer = client.chat.completions.create(**args).choices[0]
    assert answer.finish_reason == "stop" and answer.message.content == "Hello 🌍!"
    assert not answer.message.tool_calls and not getattr(answer.message, "reasoning_content", None)
    settings = client.chat.completions.create(model=model, messages=[{"role": "user", "content": "settings"}],
              max_tokens=256, temperature=0.5, top_p=0.75, seed=42, extra_body={"top_k": 7, "min_p": 0.125})
    assert json.loads(settings.choices[0].message.content) == [256, 0.5, 0.75, 7, 0.125, 42]
    greedy = client.chat.completions.create(model=model, messages=[{"role": "user", "content": "settings"}],
              max_completion_tokens=75, temperature=0)
    assert json.loads(greedy.choices[0].message.content) == [75, "greedy"]
    assert client.completions.create(model="second", prompt="hello", max_tokens=100).choices[0].text == "Second"
    assert client.completions.create(model=model, prompt=[65, 66], max_tokens=2).choices[0].finish_reason == "length"
    plain = list(client.completions.create(model=model, prompt="hello", stream=True, stop="lo", stream_options={"include_usage": True}))
    assert "".join(c.choices[0].text for c in plain[:-1]) == "Hel"
    assert plain[-2].choices[0].finish_reason == "stop" and plain[-1].usage.completion_tokens == 5
    assert client.responses.create(model=model, input="hello", instructions="Be brief.", store=False).output_text == "Hello 🌍!"


def check_messages(client):
    # Messages request shape used by a coding client. Exercise the beta query,
    # cache hint, system blocks and a tool round trip on the same SDK client.
    result = client.beta.messages.create(
        model=model, messages=user, max_tokens=100, betas=["interleaved-thinking-2025-05-14"],
        system=[{"type": "text", "text": "Use tools.", "cache_control": {"type": "ephemeral"}}],
        tools=[{"name": "weather", "input_schema": schema}],
        tool_choice={"type": "auto", "disable_parallel_tool_use": True}, stream=True)
    blocks = [e.content_block for e in result if e.type == "content_block_start"]
    assert blocks[-1].type == "tool_use" and blocks[-1].name == "weather"
    args = dict(model=model, messages=user, system=[{"type": "text", "text": "Use tools."}],
                tools=[{"name": "weather", "input_schema": schema}], thinking={"type": "adaptive"},
                tool_choice={"type": "auto", "disable_parallel_tool_use": True})
    count = client.messages.count_tokens(**args)
    result = client.messages.create(**args, max_tokens=100)
    assert result.usage.cache_read_input_tokens == 2
    assert result.usage.input_tokens + 2 == count.input_tokens
    assert result.stop_reason == "tool_use"
    thought, text, call = result.content
    assert thought.thinking == "Plan" and thought.signature and text.text == "Checking."
    assert call.name == "weather" and call.input == {"city": "Paris"}
    history = user + [{"role": "assistant", "content": [part.model_dump() for part in result.content]},
                      {"role": "user", "content": [{"type": "tool_result", "tool_use_id": call.id, "content": "17 C"}]}]
    follow = client.messages.create(model=model, messages=history, max_tokens=40, thinking={"type": "disabled"})
    assert follow.content[0].text == "Hello 🌍!" and follow.stop_reason == "end_turn"
    assert follow.usage.input_tokens + 2 == len('lookupPlanChecking.weather{"city":"Paris"}17 C')
    with client.messages.stream(**args, max_tokens=20) as limited:
        assert limited.get_final_message().stop_reason == "max_tokens"
    stream = list(client.messages.create(**args, max_tokens=100, stream=True))
    events = [event.type for event in stream if event.type != "content_block_delta"]
    assert events == ["message_start"] + ["content_block_start", "content_block_stop"] * 3 + ["message_delta", "message_stop"]
    assert [e.index for e in stream if e.type == "content_block_start"] == [0, 1, 2]
    assert stream[0].message.usage.input_tokens == count.input_tokens - 2
    assert stream[-2].delta.stop_reason == "tool_use" and stream[-2].usage.output_tokens > 0
    assert [event.delta.type for event in stream if event.type == "content_block_delta" and event.index == 0][-1] == "signature_delta"
    with client.messages.stream(**args, max_tokens=100) as assembled:
        message = assembled.get_final_message()
        assert message.content[0].thinking == "Plan" and message.content[0].signature
        assert message.content[1].text == "Checking." and message.content[2].input == {"city": "Paris"}
    stopped = client.messages.create(model=model, messages=user, system="Be brief.", max_tokens=99, stop_sequences=["lo"])
    assert stopped.stop_reason == "stop_sequence" and stopped.stop_sequence == "lo"
    assert stopped.content[0].text == "Hel" and stopped.usage.output_tokens == 5
    args.update(tool_choice={"type": "tool", "name": "weather"}, thinking={"type": "disabled"})
    named = client.messages.create(**args, max_tokens=100)
    assert [c.input["city"] for c in named.content if c.type == "tool_use"] == ["Paris", "Tokyo"]


def check_http(url):
    assert curl(url, "/health")["status"] == "ok"
    replay = dict(role="assistant", reasoning="Plan", content="Done")
    assert curl(url, "/tokenize", dict(model=model, messages=[replay]))["count"] == len("PlanDone")
    replay.update(reasoning_content="Another plan")
    assert "conflicts" in curl(url, "/tokenize", dict(model=model, messages=[replay]), 400)["error"]["message"]
    ids = curl(url, "/tokenize", {"model": model, "prompt": "A🌍"})
    assert ids["tokens"] == [65, 127757] and ids["count"] == 2
    assert curl(url, "/tokenize", {"model": model, "prompt": "A🌍", "add_special_tokens": False}) == ids  # as clients of vLLM ask
    assert "add_special_tokens" in curl(url, "/tokenize", {"model": model, "prompt": "A🌍", "add_special_tokens": True}, 400)["error"]["message"]
    assert curl(url, "/detokenize", {"model": model, "tokens": ids["tokens"]})["prompt"] == "A🌍"
    base = dict(model=model, messages=user)
    for option, value in [("n", 2), ("temperature", -1), ("top_p", 0), ("min_p", 2), ("top_k", -2),
                          ("logprobs", 1), ("response_format", {"type": "json_object"}), ("misspelled", 1),
                          ("max_tokens", 0), ("stop", [""]), ("stream_options", {"include_usage": True})]:
        problem = curl(url, "/v1/chat/completions", base | {option: value}, 400)["error"]
        assert option in problem["message"], problem
    error = curl(url, "/v1/chat/completions", dict(base, model="absent"), 404)["error"]
    assert error["code"] == "model_not_found"
    error = curl(url, "/v1/messages", dict(base, max_tokens=3, model="absent"), 404)
    assert error["type"] == "error" and error["error"]["type"] == "not_found_error"
    for item, field in [
        ({"chat_template_kwargs": {"unknown": True}}, "chat_template_kwargs.unknown"),
        ({"tool_choice": {"type": "function", "function": {"name": "undeclared"}}}, "tool_choice"),
        ({"tools": [{"type": "function", "function": {"strict": True, "name": "weather"}}]}, "tools[0].function.strict"),
        ({"max_tokens": 4, "max_completion_tokens": 8}, "max_tokens"),
        ({"messages": [{"role": "user", "content": [{"type": "text", "text": 1}]}]}, "messages[0].content[0].text"),
        ({"messages": [{"role": "assistant", "content": "hello", "audio": {"id": "a"}}]}, "messages[0].audio"),
    ]:
        assert field in curl(url, "/v1/chat/completions", base | item, 400)["error"]["message"]
    assert "model" in curl(url, "/tokenize", {"prompt": "hello"}, 400)["error"]["message"]
    assert "tokens[0]" in curl(url, "/detokenize", dict(model=model, tokens=[-1]), 400)["error"]["message"]
    budget = dict(base, max_tokens=2048, thinking={"type": "enabled", "budget_tokens": 1024})
    assert curl(url, "/v1/messages", budget)["content"][0]["thinking"] == "Plan"
    for key, value in [("metadata", "bad"), ("cache_salt", "s"), ("vllm_xargs", {}),
                       ("thinking", {"type": "maybe"}), ("output_config", {"effort": "none"})]:
        assert key in curl(url, "/v1/messages", budget | {key: value}, 400)["error"]["message"]
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}
    data = {"model": model, "messages": [{"role": "user", "content": [image]}]}
    # this form would drop the picture, and a count without it would be wrong
    for path in ["/tokenize", "/v1/chat/completions"]:
        assert "image_url" in curl(url, path, data, 400)["error"]["message"]
    picture = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}}
    message = dict(base, max_tokens=1, messages=[{"role": "user", "content": [picture]}])
    refused = curl(url, "/v1/messages", message, 400)
    assert refused["type"] == "error" and "image" in refused["error"]["message"]
    for option, value in [("store", True), ("service_tier", "priority"), ("prompt_cache_retention", "24h"),
                          ("prompt_cache_key", "shared"), ("return_tokens_as_token_ids", True)]:
        problem = curl(url, "/v1/chat/completions", base | {option: value}, 400)["error"]
        assert problem["param"] == option and option in problem["message"]
    for ttl in ("5m", "1h"):
        hint = {"type": "ephemeral", "ttl": ttl}
        with_hints = dict(budget, system=[{"type": "text", "text": "Use tools.", "cache_control": hint}],
                          cache_control=hint, metadata={"user_id": "sdk"}, service_tier="standard_only",
                          context_management={"edits": []}, future_beta=True, output_config={"future": 1},
                          messages=[{"role": "user", "content": [{"type": "text", "text": "lookup",
                                    "cache_control": hint, "future": 2}], "future": 3}],
                          tools=[{"name": "weather", "input_schema": schema, "cache_control": hint,
                                  "defer_loading": False, "future": 4}])
        assert curl(url, "/v1/messages/count_tokens", with_hints)["input_tokens"] == len("Use tools.lookup") + 2
        assert curl(url, "/v1/messages", with_hints)["stop_reason"] == "tool_use"
    # The pin client asks for the IDs of its unchanged Messages request.
    path = "/v1/messages/tokenize"
    front = [{"type": "text", "text": s} for s in ("Read", "this")]
    warm = dict(model=model, messages=[dict(role="user", content=front)], max_tokens=1,
                stream=False, thinking={"type": "disabled"})
    prompt = curl(url, path, warm)
    assert prompt["ids"] == list(map(ord, "Readthis"))
    assert prompt["count"] == 8 and prompt["max_model_len"] >= 8
    assert curl(url, "/v1/messages", warm)["usage"]["input_tokens"] + 2 == 8
    for field, value in [("cache_salt", "s"), ("vllm_xargs", {}), ("max_tokens", 0)]:
        assert field in curl(url, path, warm | {field: value}, 400)["error"]["message"]
    pin = dict(model=model, prompt=prompt["ids"], max_tokens=1, vllm_xargs={"v41_store_pin": "warm"})
    assert "v41_store_pin" in curl(url, "/v1/completions", pin, 400)["error"]["message"]
    image["image_url"]["url"] = "data:image/png;base64,AB=="
    assert "base64" in curl(url, "/tokenize", data, 400)["error"]["message"]
    image["image_url"]["url"] = "https://example.org/photo"
    assert "image_url" in curl(url, "/tokenize", data, 400)["error"]["message"]
    assert "honeypot_requests_total" in curl(url, "/metrics")


if __name__ == "__main__":
    with subprocess.Popen([sys.argv[1]], stdout=subprocess.PIPE, text=True) as server:
        try:
            url = server.stdout.readline().strip()
            assert url.startswith("http://127.0.0.1:")
            check_http(url)
            with openai.OpenAI(api_key="local", base_url=url + "/v1", max_retries=0, timeout=5) as client:
                check_chat(client)
            with anthropic.Anthropic(api_key="local", base_url=url, max_retries=0, timeout=5) as client:
                check_messages(client)
            print(f"curl, openai {openai.__version__}, anthropic {anthropic.__version__} passed")
        finally:
            server.terminate()
