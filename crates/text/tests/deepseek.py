# SPDX-License-Identifier: Apache-2.0
"""Make public chat-witness rows directly from the 1214 publisher and vLLM tests."""
import ast
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

from tokenizers import Tokenizer

vllm, vocab, output = map(Path, sys.argv[1:4])
sys.path.insert(0, str(vllm / "third_party"))
from deepseek_v41 import encoding_1214 as ref, encoding_1214_lean as lean

tok = Tokenizer.from_file(str(vocab))
wrapped = SimpleNamespace(backend_tokenizer=tok)
# Read the reference's public conversation generator without importing its GPU tests.
source = vllm.parent / "tests/renderers/test_v41_front_lean.py"
tree = ast.parse(source.read_text())
parts = [s for s in tree.body if
         (isinstance(s, ast.FunctionDef) and s.name in ("chat", "words", "content", "tool"))
         or (isinstance(s, ast.Assign) and ast.unparse(s.targets[0]) == "WORDS")]
fixtures = dict(ref=ref, json=json)
exec(compile(ast.Module(parts, []), str(source), "exec"), fixtures)
rng = random.Random(1214)


def row(messages, tools, settings):
    actual = [dict(m, role="system" if m["role"] == "developer" else m["role"]) for m in messages]
    if "response_format" in settings:
        actual[0]["response_format"] = settings["response_format"]
    if tools:
        actual.insert(0, dict(role="system", tools=tools))
    effort = settings.get("reasoning_effort")
    thinking = settings.get("thinking", True) or settings.get("enable_thinking", False)
    options = dict(thinking_mode="thinking" if thinking and effort != "none" else "chat",
                   drop_thinking=settings.get("drop_thinking", True),
                   reasoning_effort={"none": None, "medium": 75, "xhigh": 100}.get(effort, effort))
    prompt = lean.encode_messages(actual, **options)
    original = ref.encode_messages(actual, **options)
    assert prompt == original and prompt.special_spans == original.special_spans
    ids = ref.tokenize_prompt(prompt, wrapped)
    return json.dumps([messages, tools, settings, str(prompt), ids], ensure_ascii=False) + "\n"


with (output / "deepseek.chats").open("w") as f:
    # Only cases 1 and 2 use the served text API. 3/4 use private tasks
    # and reminder roles. 5 is a vision request.
    publisher = Path(sys.argv[4])
    for i in (1, 2):
        case = json.loads((publisher / f"test_input_{i}.json").read_text())
        if isinstance(case, list):
            case = {"messages": case}
        for m in case["messages"]:
            for call in m.get("tool_calls", []):
                call.setdefault("id", "")
                call["function"]["arguments"] = json.loads(call["function"]["arguments"])
        f.write(row(case["messages"], case.get("tools", []), {"thinking": True}))
    for offered in ([], [fixtures["tool"](rng, 0)]):
        turns = [dict(role="user", content="Antarctica. " * 800)]
        for m in (dict(role="assistant", content="Yes.", reasoning_content="A"),
                  dict(role="user", content="Next"), dict(role="user", content="More"),
                  dict(role="assistant", content="And.", reasoning_content="B"),
                  dict(role="system", content="Now"), dict(role="assistant", content="Done.")):
            f.write(row(turns, offered, {}))
            turns.append(m)
        f.write(row(turns, offered, {}))
        turns[0]["content"] += "<think>"
        f.write(row(turns, offered, {}))
    for index in range(600):
        turns = fixtures["chat"](rng)
        tools = [fixtures["tool"](rng, 0)] if index % 3 == 0 else []
        public = []
        for m in turns:
            if m["role"] == "latest_reminder":
                continue
            # Only the text API's roles and fields. Send the same inputs to both.
            for key in ("task", "wo_eos", "tools", "content_blocks", "response_format"):
                m.pop(key, None)
            m["content"] = m["content"] or ""
            for call in m.get("tool_calls", []):
                args = call["function"]["arguments"]
                call["function"]["arguments"] = json.loads(args) if args != "not json" else {"arguments": args}
            public.append(m)
        settings = dict(thinking=index % 5 != 0, drop_thinking=index % 4 != 0,
                        reasoning_effort=[None, 1, 100, "low", "medium", "high", "xhigh", "max", "none"][index % 9])
        if index % 17 == 0 or not public:
            public = [dict(role="system", content="<think>我是 <｜User｜>")]
            settings["response_format"] = {"type": "object", "title": "<think>"}
        if index % 7 == 0:
            public.append(dict(role="developer", content="Give the result."))
        f.write(row(public, tools, settings))

# A request both SDKs can carry, including split text blocks and a tool error.
weather = dict(name="weather", description="Current weather", parameters={"type": "object"})
turns = [dict(role="system", content="Weather"), dict(role="user", content="Check\nParis"),
         dict(role="assistant", content="", reasoning_content="Look.", tool_calls=[
             dict(id="call_1", type="function", function=dict(name="weather", arguments={"city": "Paris"}))]),
         dict(role="tool", tool_call_id="call_1", content="No data\navailable"),
         dict(role="user", content="Continue.")]
with (output / "wire.chats").open("w") as f:
    efforts = ("low", "medium", "high", "xhigh", "max", "none")
    for effort, deferred in [(e, None) for e in efforts] + [("high", True), ("high", False)]:
        definition = weather if deferred is None else dict(weather, defer_loading=deferred)
        messages, tools, settings, _, ids = json.loads(row(turns, [dict(type="function", function=definition)], dict(reasoning_effort=effort)))
        call = messages[2]["tool_calls"][0]["function"]
        args = call["arguments"]
        call["arguments"] = json.dumps(args)
        hint = {"type": "ephemeral"}
        tool = tools[0]["function"]
        req = dict(system=[dict(type="text", text="x-anthropic-billing-header: test"),
                                       dict(type="text", text="Weather", cache_control=hint)],
                   tools=[dict(name="weather", description=tool["description"], input_schema=tool["parameters"])],
                   messages=[
                       dict(role="user", content=[dict(type="text", text=s) for s in ("Check", "Paris")]),
                       dict(role="assistant", content=[dict(type="thinking", thinking="Look.", signature="ok"),
                           dict(type="tool_use", id="call_1", name="weather", input=args)]),
                       dict(role="user", content=[dict(type="text", text="Continue."),
                           dict(type="tool_result", tool_use_id="call_1", is_error=True,
                                content=[dict(type="text", text=s) for s in ("No data", "available")])])])
        if deferred is not None:
            req["tools"][0]["defer_loading"] = deferred
        if effort == "none":
            req["thinking"] = {"type": "disabled"}
        else:
            req["thinking"] = {"type": "adaptive"}
            req["output_config"] = {"effort": effort}
        openai = dict(messages=messages, tools=tools, **settings)
        f.write(json.dumps([openai, req, ids]) + "\n")


for file in sys.argv[5:]:
    book = Path(file).read_text()
    ids = tok.encode(book, add_special_tokens=False).ids
    assert len(ids) >= 201024
    with (output / (Path(file).stem + ".long")).open("w") as f:
        history = []
        for start, end in ((0, 200000), (200000, 201024)):
            s = tok.decode(ids[start:end], skip_special_tokens=False)
            assert tok.encode(s, add_special_tokens=False).ids == ids[start:end]
            history.append(dict(role="user", content=s))
            f.write(row(history, [], {"thinking": False}))
            history.append(dict(role="assistant", content="Continue."))
