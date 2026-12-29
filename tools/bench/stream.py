# SPDX-License-Identifier: Apache-2.0
"""Time the arrival of each nonempty streamed piece, including reasoning."""
import hashlib
import http.client
import json
import time
import urllib.parse
from dataclasses import dataclass
from threading import Event

Chat = list[dict[str, str]]


@dataclass(frozen=True)
class Answer:
    prompt: int
    tokens: int
    cached: int
    finish: str
    text: str
    start: float
    arrivals: list[float]

    @property
    def first(self) -> float:
        return self.arrivals[0] - self.start

    @property
    def speed(self) -> float:
        elapsed = self.arrivals[-1] - self.arrivals[0]
        if self.tokens < 2 or elapsed <= 0:
            raise ValueError("no writing interval")
        return (self.tokens - 1) / elapsed

    def record(self) -> dict:
        return dict(prompt=self.prompt, tokens=self.tokens, cached=self.cached,
                    finish=self.finish, first_s=self.first, start=self.start,
                    arrivals=self.arrivals, digest=hashlib.sha256(self.text.encode()).hexdigest())


class Server:
    def __init__(self, url: str, model: str):
        at = urllib.parse.urlsplit(url)
        if (at.scheme != "http" or at.hostname not in ("127.0.0.1", "localhost")
                or at.username is not None or at.query or at.fragment or at.path not in ("", "/")):
            raise ValueError("use a local http://127.0.0.1:PORT server")
        self.port = at.port or 80
        entries = self.request("/v1/models")["data"]
        self.info, = [item for item in entries if not model or item["id"] == model]
        self.model = self.info["id"]
        self.longest = self.count("One word")[1]

    def open(self) -> http.client.HTTPConnection:
        return http.client.HTTPConnection("127.0.0.1", self.port, timeout=900)

    def request(self, path: str, body: dict | None = None) -> dict:
        c = self.open()
        try:
            if body is None:
                c.request("GET", path)
            else:
                c.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
            r = c.getresponse()
            if r.status != 200:
                raise ValueError(f"{path} HTTP {r.status}")
            return json.loads(r.read())
        finally:
            c.close()

    def count(self, text: str) -> tuple[int, int]:
        d = self.request("/tokenize", {"model": self.model, "prompt": text})
        return d["count"], d["max_model_len"]

    def ask(self, chat: Chat, limit: int, temp: float = 0, effort: str = "",
            seed: int = 1, began: Event | None = None, full: bool = False) -> Answer:
        body = dict(model=self.model, messages=chat, max_tokens=limit, temperature=temp,
                    seed=seed, stream=True, stream_options={"include_usage": True})
        if effort:
            body["reasoning_effort"] = effort
        if full:  # to the limit, whatever the model says: for tuning, never for the page
            body["ignore_eos"] = True
        c = self.open()
        times, words = [], []
        finish, usage = "", {}
        try:
            start = time.monotonic()
            c.request("POST", "/v1/chat/completions", json.dumps(body),
                      {"Content-Type": "application/json"})
            r = c.getresponse()
            if r.status != 200:
                raise ValueError(f"chat HTTP {r.status}")
            for raw in r:
                if not raw.startswith(b"data:"):
                    continue
                data = raw[5:].strip()
                if data == b"[DONE]":
                    if r.read().strip():
                        raise ValueError("unexpected data after [DONE]")
                    break
                obj = json.loads(data)
                if "error" in obj:
                    raise ValueError("server error in stream")
                usage = obj.get("usage") or usage
                for choice in obj.get("choices", []):
                    delta = choice.get("delta", {})
                    piece = (delta.get("reasoning_content") or delta.get("reasoning") or "") + (
                        delta.get("content") or "")
                    if piece:
                        times.append(time.monotonic())
                        words.append(piece)
                        if began:
                            began.set()
                    finish = choice.get("finish_reason") or finish
            else:
                raise ValueError("stream lost before [DONE]")
        finally:
            c.close()
            if began:
                began.set()
        if not words or finish not in ("length", "stop"):
            raise ValueError(f"empty or incomplete answer, finish {finish!r}")
        tokens, prompt = usage["completion_tokens"], usage["prompt_tokens"]
        cached = usage["prompt_tokens_details"]["cached_tokens"]
        if not (all(type(x) is int for x in (tokens, prompt, cached))
                and 0 <= cached <= prompt and 0 < prompt <= self.longest
                and 0 < tokens <= limit and (finish != "length" or tokens == limit)):
            raise ValueError(f"invalid usage or short answer {tokens}/{limit}, cached {cached}/{prompt}")
        return Answer(prompt, tokens, cached, finish, "".join(words), start, times)
