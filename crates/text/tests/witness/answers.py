# SPDX-License-Identifier: Apache-2.0
"""Derive an assistant's output tokens by continuing the actual rendered prompt."""
import json
from pathlib import Path
import sys
from tokenizers import Tokenizer
from transformers.utils.chat_template_utils import _compile_jinja_template

models, dest = map(Path, sys.argv[1:])
tool = {"name": "count", "parameters": {"properties": {"q": {"type": "string"}, "n": {"type": "integer"}}}}
history = [{"role": "user", "content": "Please count."}]
for family in ["muse", "inkling2"]:
    pack = models / family
    tok = Tokenizer.from_file(str(pack / "tokenizer.json"))
    template = _compile_jinja_template((pack / "chat_template.jinja").read_text())
    options = dict(tools=[tool], bos_token=json.loads((pack / "tokenizer_config.json").read_bytes()).get("bos_token"),
                   current_date=None)
    prompt = template.render(messages=history, add_generation_prompt=True, **options)
    with (dest / f"{family}.streams").open("w") as out:
        for i in range(36):
            q = ["true", " 0123 ", "多言語\n🌍", "contains </atem:parameter> in text", "null", 'a\\"}'][i % 6]
            args = {"q": q, "n": i, "extra": [{"a": {}, "b": False}, None]}
            thought = "考え中…" if i % 4 else ""
            text = "Counting 🔢" if i % 3 else ""
            message = {"role": "assistant", "reasoning_content": thought, "content": text}
            call = i < 30
            if call:
                message["tool_calls"] = [{"id": "id", "function": {"name": "count", "arguments": args}}]
            result = template.render(messages=history + [message], add_generation_prompt=False, **options)
            assert result.startswith(prompt)
            ids = tok.encode(result[len(prompt):], add_special_tokens=False).ids
            if family == "inkling2":
                args = dict(sorted(args.items()))
            print(json.dumps([ids, tool, thought, text, args if call else None], ensure_ascii=False), file=out)
