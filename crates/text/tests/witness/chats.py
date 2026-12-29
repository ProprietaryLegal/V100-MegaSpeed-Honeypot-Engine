# SPDX-License-Identifier: Apache-2.0
"""Use Transformers' own Jinja environment, including generation blocks and its JSON filter."""
import argparse
from pathlib import Path
import json

from tokenizers import Tokenizer
from transformers.utils.chat_template_utils import _compile_jinja_template

SCHEMA = {"type": "object", "properties": {
    "place": {"type": "string", "title": "Café <image>"},
    "n": {"type": "integer", "minimum": 0, "examples": [1, 2.0, 1e-7]},
}, "required": ["place"]}
CITY = {"name": "city", "description": "Québec & <|eot|>\n", "parameters": SCHEMA}
CLOCK = {"name": "clock", "parameters": {}}
ESCAPED = {"name": "x'\"<&>\n<|msg|>", "description": "", "parameters": {"additionalProperties": True}}
TOOLS = [{"type": "function", "function": f} for f in [CITY, CLOCK, ESCAPED]]
ARG = {"place": "  四日市 \n<|a|>  ", "n": 2, 'm"&': [1, None, "x"],
       "z": {"z": 0, "a": [True]}, "full": True, "slow": False, "a": None, "fraction": 0.375}
CALLS = [{"id": str(i), "type": "function", "function": {"name": t["name"], "arguments": a}}
         for i, (t, a) in enumerate([(CITY, ARG), (CLOCK, {}), (ESCAPED, {"<n>": "<video>"})])]
MEDIA = [{"type": "input_text", "text": "A & B <image>"}, {"type": "image_url"}, {"type": "text", "text": "✓"}]
SENTINELS = "Reasoning effort\nReasoning Effort\nreasoning effort\nREASONING EFFORT: 15. <|x|><video>"
NAMESPACES = [
    {"type": "namespace", "name": "Geo", "defer_loading": True, "description": "Nearby",
     "tools": [CITY, dict(CLOCK, defer_loading=False), dict(ESCAPED, defer_loading=True)]},
    dict(CLOCK, defer_loading=True), TOOLS[0],
    {"type": "namespace", "name": "a", "tools": [dict(CITY, defer_loading=True), TOOLS[1]]},
    {"type": "namespace", "name": "Geo", "defer_loading": True,
     "tools": [dict(CITY, defer_loading=False)]},
    {"type": "namespace", "name": "É", "defer_loading": True, "tools": []},
]


def cases(muse):
    yield [], [], {}
    yield [{"role": "system", "content": ""}], [], {"reasoning_effort": None}
    yield [{"role": "user", "content": "What time is it?"}], [], {}
    if not muse:
        for body in ("", [{"type": "text", "text": ""}]):
            yield [{"role": "assistant", "content": body, "name": "city", "tool_calls": CALLS[:1]}], TOOLS, {}
    for i in range(512):
        settings = {}
        msgs = []
        if i % 4:
            role = "developer" if muse and i % 7 == 1 else "system"
            msgs.append({"role": role, "content": [SENTINELS, "Be brief!", "", "Strength?"][i % 4]})
        tools = [[], TOOLS, TOOLS[1:], NAMESPACES if muse else TOOLS[:1], TOOLS[:2]][i % 5]
        media = MEDIA + ([{"type": "video"}] if muse and i % 2 else [])
        if muse:
            settings["reasoning_effort"] = ["low", "medium", "high", "xhigh"][i // 7 % 4]
            settings["current_date"] = [None, "", "2026-12-28"][i % 3]
            if i % 7 == 2:
                settings["cutoff_date"] = "2025-02-11"
            if i % 7 in (3, 6):
                settings["response_format"] = {"type": "json_schema", "json_schema": {"schema": SCHEMA}}
            if i % 7 == 4:
                settings["response_format"] = {"type": "json_object"}
            if i % 2:
                settings["deferred_render_mode"] = "tool_name_only"
            if i % 11 == 0:
                msgs.append({"role": "developer", "content": media})
            if i % 17 == 0:
                msgs.append({"role": "system", "content": media})
        else:
            settings["reasoning_effort"] = [None, "none", "minimal", "low", "medium", "high", "xhigh",
                                            "max", " low ", 0, 0.002, 1e-6, 0.99][i % 13]
        user = {"role": "user", "content": media if i % 2 else "<|eot|> What?\r\n<video> <image>"}
        if muse and i % 8 == 1:
            user.update(render_timestamp=True, timestamp="Sat\r\n<|eom|>")
        msgs.append(user)
        a = {"role": "assistant", "content": ["Answer!", "", None, "Let me check."][i // 2 % 4]}
        if i % 3:
            a["reasoning" if muse and i % 3 == 1 else "reasoning_content"] = "Check <|start|> first"
        if i % 5 in (1, 2, 4):
            a["tool_calls"] = CALLS[:1 + (i // 4) % 3]
            if not muse and len(a["tool_calls"]) == 1 and i % 2:
                a["name"] = "city"
        elif muse:
            a["recipient"] = ["self", "commentary", "user", "other\nx"][i // 3 % 4]
            a["end_turn"] = bool(i % 2)
            if i % 8 == 3:
                a["content"] = media
        msgs.append(a)
        if i % 3 == 1:
            msgs.append({"role": "assistant", "content": "Second"})
        for call in a.get("tool_calls", []):
            msgs.append({"role": "tool", "tool_call_id": call["id"], "content": media if i % 3 else "done"})
        if i % 9 == 0:
            msgs.append({"role": "tool", "tool_call_id": "outside", "content": ""})
        if i % 11 == 0:
            msgs.append({"role": "tool", "name": "a'b>&", "content": "ok"})
        if i % 6:
            msgs.append({"role": "user", "content": "Any news? " + str(i)})
        yield msgs, tools, settings
    if muse:
        for enabled in (False, True):
            yield [{"role": "user", "content": "Continue."}], [], {
                "add_generation_prompt": enabled, "current_date": None}


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("models", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--small", action="store_true")
    args = cli.parse_args()
    for family in ["muse", "inkling2"]:
        pack = args.models / family
        template = _compile_jinja_template((pack / "chat_template.jinja").read_text())
        cfg = json.loads((pack / "tokenizer_config.json").read_bytes())
        path = args.dest / f"{family}.json" if args.small else pack / "tokenizer.json"
        tok = Tokenizer.from_file(str(path))
        with (args.dest / f"{family}.chats").open("w") as out:
            for i, (messages, tools, settings) in enumerate(cases(family == "muse")):
                if args.small and i not in ((3, 6, 10) if family == "muse" else (3, 4, 5, 8, 12)):
                    continue
                options = {"add_generation_prompt": True, **settings}
                prompt = template.render(messages=messages, tools=tools, bos_token=cfg.get("bos_token"),
                                         eos_token=cfg.get("eos_token"), **options)
                ids = tok.encode(prompt, add_special_tokens=False).ids
                print(json.dumps([messages, tools, settings, prompt, ids], ensure_ascii=False), file=out)
        print(family, "complete")


if __name__ == "__main__":
    main()
