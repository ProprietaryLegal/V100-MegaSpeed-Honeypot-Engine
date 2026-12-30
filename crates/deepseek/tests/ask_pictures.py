# SPDX-License-Identifier: Apache-2.0
"""ask_pictures.py URL ASKED OUT WHAT...: questions about pictures to a running DeepSeek, over both APIs. ASKED is the folder made by pictures.py. OUT gets what was answered.

answers   every question and its second one as the next turn, at temperature 0 without thinking. NEED below gives the minimum count of correct answers for each kind of picture.
doors     one question sixteen ways: OpenAI or Anthropic, in the user's turn or in a tool's result, streamed or whole, with and without thinking. Full replies in OUT/doors.jsonl.
again     another question about a picture that was seen before, another picture of the same size, and the name of a picture's row typed by a user.
long      save descriptions of five pictures and five texts, about 120 words each, in OUT/long.jsonl.
pause     the longest pause of a chat that writes, beside a picture of a thousand rows and beside as many rows of text, five times each by turns.
crowd=M   M minutes of eight chats at once, with and without pictures, and callers who leave. Needs what answers left in OUT.
spoiled=C the answers when every second line of a picture's cells is exchanged with the next. C is the maker's folder `inference`. This must fail."""
from __future__ import annotations

import base64
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import hashlib
import http.client
import io
import json
import mimetypes
from pathlib import Path
import random
import re
import statistics
import sys
import threading
import time
from types import SimpleNamespace
from typing import Literal, TextIO
from urllib.parse import urlsplit

from PIL import Image, ImageOps

import pictures

PICTURE = 129264
STEP = 16  # a chat goes on at whole steps and reads one whole step again
NEED = {"photos": 8, "large text": 8, "scanned pages": 5, "tables and forms": 4, "charts": 5, "screenshots": 4, "small print": 2, "several pictures": 3}
TOOL = {"name": "open_file", "description": "Opens a file and shows what is in it.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}

Api = Literal["openai", "anthropic"]
Part = str | bytes  # words, or a picture's file


@dataclass
class Turn:
    who: Literal["user", "assistant", "tool"]
    parts: list[Part]
    call: dict[str, str] | None = None  # what the assistant asks of open_file


@dataclass
class Reply:
    text: str = ""
    thought: str = ""
    prompt: int = 0
    known: int = 0
    said: int = 0
    ids: list[int] = field(default_factory=list)  # the prompt's and the answer's, from the OpenAI side
    times: list[float] = field(default_factory=list)  # when each part of a stream came, from the request on
    seconds: float = 0


class Refused(Exception):
    pass


def events(api: Api, lines: Iterable[bytes]) -> Iterator[dict[str, object]]:
    """A closed socket is not the end marker of either API."""
    for raw in lines:
        if not raw.startswith(b"data:"):
            continue
        if api == "openai" and raw[5:].strip() == b"[DONE]":
            return
        event = json.loads(raw[5:])
        if "error" in event:
            raise Refused(str(event["error"])[:400])
        if api == "anthropic" and event["type"] == "message_stop":
            return
        yield event
    raise Refused(f"{api} stream closed before its end marker")


def of_openai(turn: Turn) -> dict[str, object]:
    parts: list[dict[str, object]] = []
    for part in turn.parts:
        if isinstance(part, str):
            parts.append({"type": "text", "text": part})
        else:
            parts.append({"type": "image_url", "image_url": {"url": f"data:{kind_of(part)};base64,{base64.b64encode(part).decode()}"}})
    if turn.who == "tool":
        return {"role": "tool", "tool_call_id": "call_1", "content": parts}
    if turn.call is not None:
        return {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": TOOL["name"], "arguments": json.dumps(turn.call)}}]}
    return {"role": turn.who, "content": turn.parts[0] if turn.who == "assistant" else parts}


def of_anthropic(turn: Turn) -> dict[str, object]:
    parts: list[dict[str, object]] = []
    for part in turn.parts:
        if isinstance(part, str):
            parts.append({"type": "text", "text": part})
        else:
            parts.append({"type": "image", "source": {"type": "base64", "media_type": kind_of(part), "data": base64.b64encode(part).decode()}})
    if turn.who == "tool":
        return {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call_1", "content": parts}]}
    if turn.call is not None:
        return {"role": "assistant", "content": [{"type": "tool_use", "id": "call_1", "name": TOOL["name"], "input": turn.call}]}
    return {"role": turn.who, "content": parts}


def kind_of(file: bytes) -> str:
    with Image.open(io.BytesIO(file)) as picture:
        return mimetypes.types_map[f".{str(picture.format).lower()}"]


class Server:
    def __init__(self, url: str) -> None:
        self.host = urlsplit(url).netloc
        self.model = self.get("/v1/models")["data"][0]["id"]

    def get(self, path: str) -> dict:
        line = http.client.HTTPConnection(self.host, timeout=60)
        line.request("GET", path)
        return json.loads(line.getresponse().read())

    def post(self, path: str, body: dict[str, object]) -> tuple[http.client.HTTPConnection, http.client.HTTPResponse]:
        line = http.client.HTTPConnection(self.host, timeout=600)
        line.request("POST", path, json.dumps(body), {"Content-Type": "application/json", "anthropic-version": "2023-06-01", "x-api-key": "none"})
        answer = line.getresponse()
        if answer.status != 200:
            raise Refused(f"{answer.status}: {answer.read().decode()[:400]}")
        return line, answer

    def body(self, api: Api, turns: list[Turn], most: int, think: bool, stream: bool, system: str = "", **more: object) -> tuple[str, dict[str, object]]:
        tools = any(t.call for t in turns)
        body: dict[str, object] = {"model": self.model, "max_tokens": most, "temperature": 0, "stream": stream, **more}
        if api == "openai":
            body["messages"] = [{"role": "system", "content": system}] * bool(system) + [of_openai(t) for t in turns]
            body |= {"reasoning_effort": "high" if think else "none", "return_token_ids": True}
            if stream:
                body["stream_options"] = {"include_usage": True}
            if tools:
                body["tools"] = [{"type": "function", "function": TOOL}]
            return "/v1/chat/completions", body
        body["messages"] = [of_anthropic(t) for t in turns]
        body["thinking"] = {"type": "enabled", "budget_tokens": 1024} if think else {"type": "disabled"}
        if system:
            body["system"] = system
        if tools:
            body["tools"] = [{"name": TOOL["name"], "description": TOOL["description"], "input_schema": TOOL["parameters"]}]
        return "/v1/messages", body

    def ask(self, turns: list[Turn], most: int = 200, api: Api = "openai", think: bool = False, stream: bool = True, system: str = "",
            heard: Callable[[int], bool] | None = None, **more: object) -> Reply:
        """`heard` gets the number of parts that came; when it says no, the caller hangs up."""
        path, body = self.body(api, turns, most, think, stream, system, **more)
        start, reply = time.monotonic(), Reply()
        line, answer = self.post(path, body)
        if not stream:
            whole = json.loads(answer.read())
            reply.seconds = time.monotonic() - start
            if api == "openai":
                message = whole["choices"][0]["message"]
                reply.text, reply.thought = message["content"] or "", message.get("reasoning_content") or message.get("reasoning") or ""
                reply.ids = whole["prompt_token_ids"] + whole["choices"][0]["token_ids"]
                openai_usage(reply, whole["usage"])
            else:
                reply.text = "".join(b["text"] for b in whole["content"] if b["type"] == "text")
                reply.thought = "".join(b["thinking"] for b in whole["content"] if b["type"] == "thinking")
                anthropic_usage(reply, whole["usage"])
            return reply
        for event in events(api, answer):
            text, thought = read_openai(reply, event) if api == "openai" else read_anthropic(reply, event)
            if text or thought:
                reply.times.append(time.monotonic() - start)
                reply.text, reply.thought = reply.text + text, reply.thought + thought
                if heard is not None and not heard(len(reply.times)):
                    line.close()
                    break
        reply.seconds = time.monotonic() - start
        return reply

    def ids(self, turns: list[Turn], system: str = "") -> list[int]:
        _, body = self.body("openai", turns, 1, False, False, system)
        _, answer = self.post("/tokenize", {k: body[k] for k in ("model", "messages", "reasoning_effort")})
        return json.loads(answer.read())["tokens"]


def openai_usage(reply: Reply, usage: dict) -> None:
    reply.prompt, reply.said = usage["prompt_tokens"], usage["completion_tokens"]
    reply.known = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0


def anthropic_usage(reply: Reply, usage: dict) -> None:
    if "input_tokens" in usage:
        reply.known = usage.get("cache_read_input_tokens") or 0
        reply.prompt = usage["input_tokens"] + reply.known + (usage.get("cache_creation_input_tokens") or 0)
    reply.said = usage.get("output_tokens", reply.said)


def read_openai(reply: Reply, event: dict) -> tuple[str, str]:
    reply.ids += event.get("prompt_token_ids") or []
    if event.get("usage"):
        openai_usage(reply, event["usage"])
    if not event["choices"]:
        return "", ""
    choice = event["choices"][0]
    reply.ids += choice.get("token_ids") or []
    delta = choice["delta"]
    return delta.get("content") or "", delta.get("reasoning_content") or delta.get("reasoning") or ""


def read_anthropic(reply: Reply, event: dict) -> tuple[str, str]:
    if event["type"] == "message_start":
        anthropic_usage(reply, event["message"]["usage"])
    elif event["type"] == "message_delta":
        anthropic_usage(reply, event["usage"])
    elif event["type"] == "content_block_delta":
        return event["delta"].get("text", ""), event["delta"].get("thinking", "")
    return "", ""


def plain(text: str) -> str:
    """Lower case, one kind of dash and quote, no marks of emphasis, numbers without separators."""
    text = re.sub("[‐‑‒–—]", "-", text.lower()).replace("’", "'")
    text = re.sub(r"[*_`\\]", "", text)
    return " ".join(text.replace(",", "").split())


def holds(reply: str, wanted: str) -> bool:
    """Whether every part of it (they are joined by &) stands in the reply as whole words or numbers."""
    return all(re.search(rf"(?<![\w.]){re.escape(part)}(?!\w|\.\d)", plain(reply)) for part in plain(wanted).split("&"))


def is_right(reply: str, right: list[str], wrong: list[str]) -> bool:
    return any(holds(reply, r) for r in right) and not any(holds(reply, w) for w in wrong)


def short(text: str, most: int = 90) -> str:
    text = " ".join(text.split())
    return text if len(text) <= most else text[: most - 3] + "..."


def went_on(first: Reply, after: Reply) -> int:
    """Exclude the last word drawn, round down, then reread a whole step."""
    shared = min(first.prompt + first.said, after.prompt) - 1
    return max(0, shared // STEP - 1) * STEP


class Judge:
    def __init__(self, server: Server, asked: Path, out: Path) -> None:
        self.server, self.asked, self.out = server, asked, out
        self.questions = [json.loads(line) for line in (asked / "questions.jsonl").read_text().splitlines()]
        self.failed: list[str] = []

    def check(self, what: str, good: bool) -> None:
        print(f"{'  ' if good else 'NO'} {what}", flush=True)
        if not good:
            self.failed.append(what)

    def picture(self, name: str) -> bytes:
        return (self.asked / name).read_bytes()

    def named(self, name: str) -> dict:
        return next(q for q in self.questions if q["name"] == name)

    def first_turn(self, q: dict, change: Callable[[bytes], bytes] = lambda file: file) -> Turn:
        return Turn("user", [*(change(self.picture(name)) for name in q["pictures"]), q["question"]])

    def answers(self, change: Callable[[bytes], bytes] = lambda file: file, name: str = "answers", turns: bool = True) -> None:
        counts: dict[str, int] = dict.fromkeys(NEED, 0)
        with (self.out / f"{name}.jsonl").open("w", buffering=1) as saved:
            for q in self.questions:
                turn = self.first_turn(q, change)
                reply = self.server.ask([turn])
                good = is_right(reply.text, q["right"], q["wrong"])
                counts[q["kind"]] += good
                line = {"name": q["name"], "good": good, "reply": reply.text, "ids": reply.ids, "prompt": reply.prompt, "known": reply.known, "first": reply.times[:1]}
                print(f"{'  ' if good else 'NO'} {q['kind']:17} {q['name']:15} {reply.prompt:5} rows, {reply.known:4} known, first word {reply.times[0] * 1000:5.0f} ms: {short(reply.text)}", flush=True)
                if turns and "then" in q:
                    after = self.server.ask([turn, Turn("assistant", [reply.text]), Turn("user", [q["then"]])])
                    good = is_right(after.text, q["then_right"], [])
                    expected = went_on(reply, after)
                    self.check(f"  next turn: {after.prompt} rows, {after.known} known, first word {after.times[0] * 1000:.0f} ms: {short(after.text)}", good and after.known == expected)
                    line |= {"then_good": good, "then_reply": after.text, "then_ids": after.ids, "then_prompt": after.prompt,
                             "then_known": after.known, "then_first": after.times[:1]}
                saved.write(json.dumps(line, ensure_ascii=False) + "\n")
        for kind, need in NEED.items():
            asked = sum(q["kind"] == kind for q in self.questions)
            self.check(f"{kind}: {counts[kind]} of {asked} right, {need} are needed", counts[kind] >= need)
        print(f"right in all: {sum(counts.values())} of {len(self.questions)}")

    def doors(self) -> None:
        with (self.out / "doors.jsonl").open("w", buffering=1) as saved:
            self.door_replies(saved)

    def door_replies(self, saved: TextIO) -> None:
        q = self.named("planets")
        file = self.picture(q["pictures"][0])
        for api in ("openai", "anthropic"):
            for tool in (False, True):
                turns = [Turn("user", [f"Open planets.png and answer. {q['question']}"]), Turn("assistant", [], {"path": "planets.png"}), Turn("tool", ["planets.png", file])]
                for stream in (True, False):
                    for think in (False, True):
                        reply = self.server.ask(turns if tool else [Turn("user", [file, q["question"]])], 4000, api, think, stream)
                        where, how = "a tool's result" if tool else "the user's turn", ("streamed" if stream else "whole") + (", thinking" if think else "")
                        good = is_right(reply.text, q["right"], q["wrong"]) and bool(reply.thought) == think
                        saved.write(json.dumps({"name": q["name"], "api": api, "tool": tool, "stream": stream, "thinking": think,
                                                "thought_letters": len(reply.thought), "reply": reply.text, "good": good}, ensure_ascii=False) + "\n")
                        self.check(f"{api}, {where}, {how}: {short(reply.text, 60)} ({len(reply.thought)} letters of thought)", good)

    def again(self) -> None:
        # Another question about a picture that was seen, in a chat of its own. Behind a short answer it goes on in the midst of the picture's rows.
        for name in ("planets", "terminal", "pie", "amounts"):
            q = self.named(name)
            file = self.picture(q["pictures"][0])
            both = [(len(self.server.ids([Turn("user", [file, words])])), words, right) for words, right in ((q["question"], q["right"]), (q["then"], q["then_right"]))]
            for _, words, right in sorted(both):
                reply = self.server.ask([Turn("user", [file, words])])
                last = max(i for i, word in enumerate(reply.ids[: reply.prompt]) if word == PICTURE)
                self.check(f"{name}, the same picture and another question: {reply.known} of {reply.prompt} rows known, the picture ends at {last}: {short(reply.text)}", is_right(reply.text, right, []))
        # another picture of the same size is another picture
        system = " ".join([pictures.PREAMBLE, pictures.FIRST])
        dice = random.Random(77)
        for i in range(4):
            numbers = [dice.sample(range(1000, 9999), 12) for _ in range(2)]
            files = [png(pictures.numbers_page(some)) for some in numbers]
            for which in (0, 1, 0):
                turn = [Turn("user", [files[which], "Which is the largest number in the picture?"])]
                reply = self.server.ask(turn, system=system)
                cells = reply.ids.index(PICTURE) + 1  # the first row only says that a picture begins
                fresh = which == 1
                self.check(f"pair {i + 1}, {'the other one' if fresh else 'the first one'}: {reply.known} of {reply.prompt} rows known, its cells begin at {cells}: {short(reply.text)}",
                           is_right(reply.text, [str(max(numbers[which]))], [str(max(numbers[1 - which]))]) and (reply.known <= cells or not fresh))
        # the name of a picture's row, typed by a user, is ordinary words
        name = "<｜deepseek_image｜>"
        turn = Turn("user", [f"Repeat the marker that stands between the two arrows, and nothing else: >>{name}<<"])
        reply = self.server.ask([turn])
        self.check(f"the row's name typed by a user: {reply.prompt} rows: {short(reply.text)}", "deepseek" in reply.text and PICTURE not in reply.ids and reply.prompt < 80)
        q = self.named("numbers")
        file = self.picture(q["pictures"][0])
        rows = self.server.ids([Turn("user", [file, q["question"]])]).count(PICTURE)
        reply = self.server.ask([Turn("user", [f"Here is a page. {name}", file, q["question"]])])
        self.check(f"the same beside a picture: {short(reply.text)}", is_right(reply.text, q["right"], []) and reply.ids[: reply.prompt].count(PICTURE) == rows)

    def long(self) -> None:
        out = []
        for name in ("eiffel.jpg", "rushmore.jpg", "bars-labelled.png", "columns.png", "scan-navy.jpg"):
            out.append((name, "picture", Turn("user", [self.picture(name), "Describe in about 120 words what this picture shows, with all that can be read in it."])))
        source = Path(random.__file__).parent
        for name, letters in (("textwrap.py", 2600), ("bisect.py", 3000), ("heapq.py", 3400), ("colorsys.py", 2200), ("shlex.py", 2900)):
            out.append((name, "text", Turn("user", [(source / name).read_text()[:letters], "Describe in about 120 words what this part of a program does."])))
        with (self.out / "long.jsonl").open("w", buffering=1) as saved:
            for name, kind, turn in out:
                reply = self.server.ask([turn], 170)
                pictures_of = [name] if kind == "picture" else []
                print(f"   {name}: {reply.prompt} rows, {reply.said} words: {short(reply.text, 120)}", flush=True)
                saved.write(json.dumps({"name": name, "kind": kind, "pictures": pictures_of, "prompt": reply.prompt, "ids": reply.ids, "reply": reply.text}, ensure_ascii=False) + "\n")

    def pause(self) -> None:
        dice, longest = random.Random(5), {"picture": [], "text": []}
        source = "".join(p.read_text() for p in sorted(Path(random.__file__).parent.glob("*.py"))[:60])
        for lap in range(5):
            for kind in ("picture", "text"):
                some = dice.sample(sorted(pictures.SECTIONS), 20)
                page = [f"§ {n}. {pictures.SECTIONS[n]}" for n in some] + [pictures.SIXTH, pictures.FOURTH]
                file = png(pictures.sheet((2500, 3200), page, pictures.font(pictures.SERIF, 31), margin=200))
                turn = Turn("user", [file, "Which section number is the first one on this page?"])
                rows = len(self.server.ids([turn]))
                if kind == "text":
                    at, low, high = dice.randrange(len(source) - 20000), 0, 20000
                    while low <= high:
                        letters = (low + high) // 2
                        turn = Turn("user", [source[at : at + letters], "Which function is defined first here?"])
                        size = len(self.server.ids([turn]))
                        if size == rows:
                            break
                        if size < rows:
                            low = letters + 1
                        else:
                            high = letters - 1
                    else:
                        raise SystemExit(f"INCONCLUSIVE: no text prefix found with {rows} rows in lap {lap + 1}")
                ready, done = threading.Event(), threading.Event()

                def heard(parts: int) -> bool:
                    if parts == 60:
                        ready.set()
                    return not done.is_set()

                with ThreadPoolExecutor(1) as other:
                    begun = time.monotonic()
                    story = f"Write a long story about a keeper of a lighthouse and his {lap + 2} cats. Do not stop before 3,000 words."
                    writer = other.submit(self.server.ask, [Turn("user", [story])], 6000, "openai", False, True, "", heard)
                    assert ready.wait(60), "the writer never began"
                    sent = time.monotonic() - begun
                    reply = self.server.ask([turn], 1)
                    came = sent + reply.seconds
                    time.sleep(0.3)
                    done.set()
                    times = writer.result().times
                if reply.prompt != rows:
                    raise SystemExit(f"INCONCLUSIVE: {kind} in lap {lap + 1} used {reply.prompt} rows, expected {rows}")
                quiet = max(b - a for a, b in zip(times[10:], times[11:]) if b < sent)
                gaps = [b - a for a, b in zip(times, times[1:]) if b > sent and a < came]
                longest[kind].append(max(gaps))
                print(f"   {kind}: {reply.prompt} rows, first word after {reply.seconds * 1000:.0f} ms, the writer's longest pause {max(gaps) * 1000:.0f} ms (alone {quiet * 1000:.0f}), {len(gaps)} parts meanwhile", flush=True)
        a, b = (statistics.median(longest[k]) for k in ("picture", "text"))
        self.check(f"the writer's longest pause: beside a picture {a * 1000:.0f} ms, beside text {b * 1000:.0f} ms in the middle", a <= 1.25 * b)

    def crowd(self, minutes: float) -> None:
        alone = {line["name"]: line["good"] for line in map(json.loads, (self.out / "answers.jsonl").read_text().splitlines())}
        texts = [(f"What is the capital of {state}?", capital) for state, capital in pictures.CAPITALS.items()]
        lock, until = threading.Lock(), time.monotonic() + 60 * minutes
        count = dict.fromkeys(("asked", "right", "graded as expected", "graded otherwise", "left", "refused"), 0)

        def chat(seat: int) -> None:
            dice = random.Random(1000 + seat)
            while time.monotonic() < until:
                api: Api = dice.choice(("openai", "anthropic"))
                if dice.random() < 0.3:
                    question, capital = dice.choice(texts)
                    turn, right, wrong, usual = Turn("user", [question]), [capital], [], True
                    name = question
                else:
                    q = dice.choice(self.questions)
                    turn, right, wrong, usual, name = self.first_turn(q), q["right"], q["wrong"], alone[q["name"]], q["name"]
                leaves = dice.random() < 0.12
                try:
                    if leaves:
                        path, body = self.server.body(api, [turn], 200, False, True)
                        line = http.client.HTTPConnection(self.server.host, timeout=600)
                        line.request("POST", path, json.dumps(body), {"Content-Type": "application/json", "anthropic-version": "2023-06-01", "x-api-key": "none"})
                        time.sleep(dice.random() * 0.4)
                        line.close()
                        with lock:
                            count["left"] += 1
                        continue
                    reply = self.server.ask([turn], 200, api)
                    good = is_right(reply.text, right, wrong)
                    with lock:
                        count["asked"] += 1
                        count["right"] += good
                        count["graded as expected" if good == usual else "graded otherwise"] += 1
                        if good != usual:
                            print(f"   {name} ({api}): {'right' if good else 'wrong'} beside others, expected {'right' if usual else 'wrong'}: {short(reply.text)}", flush=True)
                except (Refused, OSError, http.client.HTTPException) as error:
                    with lock:
                        count["refused"] += 1
                        print(f"   {name} ({api}): {type(error).__name__} {short(str(error), 200)}", flush=True)

        with ThreadPoolExecutor(8) as chats:
            list(chats.map(chat, range(8)))
        print("  ", ", ".join(f"{n} {what}" for what, n in count.items()))
        self.check(f"{minutes:g} minutes of eight chats: nobody was refused, nothing broke", count["refused"] == 0 and count["asked"] > 0)
        self.check("picture grades match the solo run and every state capital is right", count["graded otherwise"] == 0)


def png(picture: Image.Image) -> bytes:
    file = io.BytesIO()
    picture.save(file, "PNG")
    return file.getvalue()


def exchanged(maker: Path) -> Callable[[bytes], bytes]:
    """A picture at the size at which the model sees it, and every second line of its cells exchanged with the next."""
    sys.path.insert(0, str(maker))
    from image_processor import plan_image_grid  # noqa: PLC0415

    numbers = json.loads((maker / "config.json").read_text())
    args = SimpleNamespace(vision_max_wh_ratio=None, **{k: v for k, v in numbers.items() if k.startswith("vision_") and k != "vision_max_wh_ratio"})

    def change(file: bytes) -> bytes:
        picture = Image.open(io.BytesIO(file)).convert("RGB")
        lines, _, height, width = plan_image_grid(picture.width, picture.height, args)
        picture = ImageOps.pad(picture, (width, height), color=(127, 127, 127))
        assert plan_image_grid(width, height, args)[2:] == (height, width), "the model would see it at another size"
        cell = args.vision_patch_size * args.vision_downsample_ratio
        out = picture.copy()
        for line in range(0, lines - 1, 2):
            if (line + 2) * cell <= height:
                for here, there in ((line, line + 1), (line + 1, line)):
                    out.paste(picture.crop((0, there * cell, width, (there + 1) * cell)), (0, here * cell))
        return png(out)

    return change


def main() -> None:
    url, asked, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    judge = Judge(Server(url), asked, out)
    print(judge.server.model, "at", judge.server.host, hashlib.sha256((asked / "questions.jsonl").read_bytes()).hexdigest()[:12], time.strftime("%FT%TZ", time.gmtime()))
    for what in sys.argv[4:]:
        name, _, value = what.partition("=")
        print(f"== {what}", flush=True)
        if name == "crowd":
            judge.crowd(float(value))
        elif name == "spoiled":
            judge.answers(exchanged(Path(value)), "spoiled", turns=False)
        else:
            {"answers": judge.answers, "doors": judge.doors, "again": judge.again, "long": judge.long, "pause": judge.pause}[name]()
    print("FAILED: " + "; ".join(judge.failed) if judge.failed else "PASS", time.strftime("%FT%TZ", time.gmtime()))
    sys.exit(bool(judge.failed))


if __name__ == "__main__":
    main()
