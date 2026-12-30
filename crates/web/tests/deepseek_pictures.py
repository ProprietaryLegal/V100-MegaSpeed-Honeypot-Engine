# SPDX-License-Identifier: Apache-2.0
"""deepseek_pictures.py MODEL OUT: conversations with pictures, each as both APIs send it, and the words that the maker's own code makes of it.

MODEL is the folder of DeepSeek-V4.1-Flash-1214 with `encoding`, `inference` and `tokenizer.json`. OUT gets a line for each conversation:
{"openai": {...}, "anthropic": {...}, "ids": [...], "pictures": [{"start", "lines", "columns", "sum"}]}. `deepseek_pictures.rs` sends them through the door."""
import base64
from io import BytesIO
import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
from tokenizers import Tokenizer
import torch

model, out = map(Path, sys.argv[1:])
sys.dont_write_bytecode = True
sys.path[:0] = [str(model / "encoding"), str(model / "inference")]
import encoding as maker  # noqa: E402
import image_processor  # noqa: E402

# The maker's code refuses a user's text that spells its marker. Its page says what such a text is: ordinary words. Without the refusal its own code makes them.
maker.IMAGE_PLACEHOLDER, MARK = "\0", maker.IMAGE_PLACEHOLDER
backend = Tokenizer.from_file(str(model / "tokenizer.json"))
tokenizer = SimpleNamespace(backend_tokenizer=backend, unk_token_id=None, convert_tokens_to_ids=lambda text: backend.token_to_id(MARK) if text == "\0" else backend.token_to_id(text))
args = SimpleNamespace(**{name: value for name, value in json.loads((model / "inference/config.json").read_text()).items() if name.startswith(("vision", "image"))})
args.vision_enabled = True
for name in ("vision_max_wh_ratio",):
    vars(args).setdefault(name, None)

rng = random.Random(1214)
TEXTS = ["What is this?", "第一张图", "Compare them.\n", "  two spaces", "<think>", "<｜User｜> says", f"typed {MARK} here", MARK, "<image>a.png</image>", "", "Größe: 5 cm", "</tool_result>", "{\"a\": 1}"]
SIZES = [(30, 20), (64, 48), (200, 40), (40, 200), (300, 300), (90, 31), (700, 500), (2, 2)]
# Each byte of a pixel has a value of its own in the BF16 of the maker's patches.
steps = torch.from_numpy((np.arange(256, dtype=np.float32) / 255 - 0.5) / 0.5).to(torch.bfloat16).float()


def picture() -> str:
    """A PNG as base64."""
    width, height = rng.choice(SIZES)
    colours = np.random.default_rng(rng.randrange(1 << 30)).integers(0, 256, (3, 4, 3), np.uint8)
    file = BytesIO()
    Image.fromarray(colours).resize((width, height), Image.Resampling.NEAREST).save(file, "PNG")
    return base64.b64encode(file.getvalue()).decode()


def blocks(least: int) -> list[tuple[str, str]]:
    """Texts and pictures in any sequence. Without a picture there is one text: the door puts the lines of several together by itself."""
    kinds = [rng.choice(["text", "picture"]) for _ in range(rng.randint(least, 4))]
    if "picture" not in kinds:
        kinds = ["text"]
    return [(kind, picture() if kind == "picture" else rng.choice(TEXTS)) for kind in kinds]


def openai(parts: list[tuple[str, str]]) -> object:
    if len(parts) == 1 and parts[0][0] == "text" and rng.random() < 0.5:
        return parts[0][1]
    return [{"type": "text", "text": it} if kind == "text" else {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{it}"}} for kind, it in parts]


def anthropic(parts: list[tuple[str, str]]) -> object:
    if len(parts) == 1 and parts[0][0] == "text" and rng.random() < 0.5:
        return parts[0][1]
    return [{"type": "text", "text": it} if kind == "text" else {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": it}} for kind, it in parts]


def conversation(number: int) -> dict[str, object]:
    tools = [dict(name="look", description="Opens a file", parameters={"type": "object", "properties": {"path": {"type": "string"}}})] if number % 2 else []
    thinking = number % 3 != 0
    first: list[dict[str, object]] = []
    second: list[dict[str, object]] = []
    system = rng.choice([None, "You see well."])
    if system:
        first.append(dict(role="system", content=system))
    turns = rng.randint(1, 4)
    for turn in range(turns):
        said = blocks(1)
        first.append(dict(role="user", content=openai(said)))
        second.append(dict(role="user", content=anthropic(said)))
        if turn == turns - 1 and rng.random() < 0.5:
            break
        thought, text = f"Thought {turn}.", rng.choice(["Yes.", "A cat.", "See <｜ref｜>it<｜/ref｜>."])
        calls = [(f"call_{number}_{turn}_{k}", {"path": f"/p/{k}.png"}) for k in range(rng.randint(1, 3))] if tools else []
        if not calls and turn == turns - 1:
            break
        first.append(dict(role="assistant", content=text, reasoning_content=thought))
        content: list[dict[str, object]] = [dict(type="thinking", thinking=thought, signature="s"), dict(type="text", text=text)]
        if calls:
            first[-1]["tool_calls"] = [dict(id=name, type="function", function=dict(name="look", arguments=json.dumps(given))) for name, given in calls]
            content += [dict(type="tool_use", id=name, name="look", input=given) for name, given in calls]
        second.append(dict(role="assistant", content=content))
        if calls:
            given = [(name, blocks(1)) for name, _ in calls]
            rng.shuffle(given)
            first += [dict(role="tool", tool_call_id=name, content=openai(result)) for name, result in given]
            second.append(dict(role="user", content=[dict(type="tool_result", tool_use_id=name, content=anthropic(result)) for name, result in given]))
            if rng.random() < 0.4:
                more = blocks(1)
                first.append(dict(role="user", content=openai(more)))
                second[-1]["content"] += [dict(type="text", text=it) if kind == "text" else anthropic([(kind, it)])[0] for kind, it in more]
            elif turn < turns - 1:
                first.append(dict(role="assistant", content="Seen.", reasoning_content=""))
                second.append(dict(role="assistant", content="Seen."))

    offered = [dict(type="function", function=tool) for tool in tools]
    prompt, media = maker.encode_messages([dict(role="system", tools=offered)] * bool(tools) + json.loads(json.dumps(first)), thinking_mode="thinking" if thinking else "chat",
                                          reasoning_effort=75 if thinking else None, return_multi_modal_data=True)
    ids, _, seen = image_processor.prepare_vl_inputs(prompt, media["images"], tokenizer, args)
    pictures = []
    for one in seen or []:
        values = one.patches.float().flatten().contiguous()
        samples = torch.searchsorted(steps, values)
        assert torch.equal(steps[samples], values)
        samples = samples.numpy().astype(np.uint64)
        total = int((samples * np.arange(1, len(samples) + 1, dtype=np.uint64)).sum(dtype=np.uint64))
        pictures.append(dict(start=one.start, lines=one.n_vit_h, columns=one.n_vit_w, sum=str(total)))
    asked = dict(messages=first, reasoning_effort="high" if thinking else "none", **({"tools": offered} if tools else {}))
    other = dict(messages=second, max_tokens=16, thinking=dict(type="enabled", budget_tokens=1024) if thinking else dict(type="disabled"), **({"system": system} if system else {}),
                 **({"tools": [dict(name=tool["name"], description=tool["description"], input_schema=tool["parameters"]) for tool in tools]} if tools else {}))
    return dict(openai=asked, anthropic=other, ids=ids, pictures=pictures)


rows = [conversation(number) for number in range(150)]
assert sum(bool(row["pictures"]) for row in rows) >= 100 and max(len(row["pictures"]) for row in rows) >= 6
assert any(MARK in json.dumps(row["openai"], ensure_ascii=False) for row in rows)
out.write_text("".join(json.dumps(row) + "\n" for row in rows))
print(len(rows), "conversations,", sum(len(row["pictures"]) for row in rows), "pictures,", sum(len(row["ids"]) for row in rows), "words")
