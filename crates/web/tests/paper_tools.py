# SPDX-License-Identifier: Apache-2.0
"""Run with the release honeypot binary and the twelve-layer Muse pack."""
from contextlib import contextmanager
from http.client import HTTPConnection
import json
import os
import secrets
import subprocess
import sys
import time

import anthropic
import jsonschema
import openai


@contextmanager
def server(port, flag=False):
    key = secrets.token_hex(24)
    args = [sys.argv[1], "serve", sys.argv[2], "--card", "paper", "--room", str(10 << 30),
            "--name", "muse", "--chats", "4", "--windows", "4", "--longest", "4096", "--port", str(port)]
    env = dict(os.environ, HONEYPOT_API_KEY=secrets.token_hex(24) if flag else key)
    if flag:
        args.extend(["--api-key", key])
    with subprocess.Popen(args, env=env, stderr=subprocess.PIPE, text=True) as process:
        log = ""
        try:
            for line in process.stderr:
                log += line
                if "muse answers on " in line:
                    break
            else:
                raise AssertionError("server did not start")
            while process.poll() is None:
                conn = HTTPConnection("127.0.0.1", port)
                conn.request("GET", "/health")
                result = conn.getresponse()
                result.read()
                conn.close()
                if result.status == 200:
                    break
                assert result.status == 503
                time.sleep(.25)
            else:
                raise AssertionError("server not ready")
            yield process, key, f"http://127.0.0.1:{port}"
        finally:
            if process.poll() is None:
                process.terminate()
            log += process.stderr.read()
            if key in log or env["HONEYPOT_API_KEY"] in log:
                raise AssertionError("a key reached stderr")
            print(log, flush=True)


def access(port, key):
    for h in [{}, {"Authorization": "Basic " + key}, {"x-api-key": key[:-1]},
              {"x-api-key": key, "Authorization": "Bearer " + key}]:
        c = HTTPConnection("127.0.0.1", port)
        c.request("GET", "/metrics", headers=h)
        r = c.getresponse()
        assert r.status == 401 and key.encode() not in r.read()
        c.close()
    for h in [{"X-Api-Key": key}, {"authorization": "bearer " + key}]:
        c = HTTPConnection("127.0.0.1", port)
        c.request("GET", "/v1/models", headers=h)
        r = c.getresponse()
        assert r.status == 200
        r.read()
        c.request("GET", "/v1/models")
        assert c.getresponse().status == 401
        c.close()
    print("health, both keys, duplicate, bad, missing and keep-alive passed", flush=True)


def calls(url, key):
    schema = {"type": "object", "properties": {"city": {"type": "string", "enum": ["Paris"]}},
              "required": ["city"], "additionalProperties": False}
    args = dict(model="muse", messages=[{"role": "user", "content": "Use weather for Paris."}],
                max_tokens=96)
    with openai.OpenAI(api_key=key, base_url=url + "/v1", max_retries=0) as client:
        tool = {"type": "function", "function": {"name": "weather", "parameters": schema, "strict": True}}
        named = {"type": "function", "function": {"name": "weather"}}
        # Muse's 35 is "7". No constrained header can start with that word.
        free = client.chat.completions.create(
            **dict(args, max_tokens=1), tools=[tool], tool_choice="auto", temperature=0,
            logit_bias={"35": 100}, extra_body={"return_token_ids": True})
        assert free.choices[0].token_ids == [35], free
        print("Chat auto leaves first word free", flush=True)
        for choice, stream in [("required", False), (named, True)]:
            reply = client.chat.completions.create(**args, temperature=0, tools=[tool], tool_choice=choice, stream=stream)
            if stream:
                parts = [chunk.choices[0] for chunk in reply]
                pieces = [t for part in parts for t in part.delta.tool_calls or []]
                assert parts[-1].finish_reason == "tool_calls" and pieces[0].function.name == "weather", parts[-1]
                raw = "".join(t.function.arguments or "" for t in pieces)
            else:
                first = reply.choices[0]
                assert first.finish_reason == "tool_calls", first
                call, = first.message.tool_calls
                assert call.function.name == "weather"
                raw = call.function.arguments
            jsonschema.validate(json.loads(raw), schema)
            print("Chat", choice, stream, raw, flush=True)
    with anthropic.Anthropic(api_key=key, base_url=url, max_retries=0) as client:
        tool = {"name": "weather", "input_schema": schema, "strict": True}
        for choice, stream in [({"type": "any"}, False), ({"type": "tool", "name": "weather"}, True)]:
            kwargs = dict(**args, tools=[tool], tool_choice=choice)
            if stream:
                with client.messages.stream(**kwargs) as chunks:
                    reply = chunks.get_final_message()
            else:
                reply = client.messages.create(**kwargs)
            assert reply.stop_reason == "tool_use", reply
            call, = [block for block in reply.content if block.type == "tool_use"]
            assert call.name == "weather"
            jsonschema.validate(call.input, schema)
            print("Messages", choice, stream, call.input, flush=True)


def interrupted(port, key, model, interrupt):
    streams = []
    for route in ["chat/completions", "messages"]:
        c = HTTPConnection("127.0.0.1", port)
        body = {"model": model, "messages": [{"role": "user", "content": "slow-write"}],
                "stream": True, "max_tokens": 100, "temperature": 0}
        c.request("POST", "/v1/" + route, json.dumps(body),
                  {"x-api-key": key, "Content-Type": "application/json"})
        r = c.getresponse()
        assert r.status == 200
        streams.append((c, r, route))
    for _, r, _ in streams:
        while True:
            line = r.readline()
            assert line
            if line.startswith(b"data: "):
                break
    interrupt()
    for c, r, route in streams:
        rest = r.read()
        assert b"[DONE]" not in rest and b"message_stop" not in rest
        last = json.loads([line[6:] for line in rest.splitlines() if line.startswith(b"data: ")][-1])
        if route == "messages":
            assert b"event: error" in rest and last["error"]["type"] == "api_error"
        else:
            assert last["error"]["type"] == "server_error"
        assert c.sock.recv(1) == b""
        c.close()


def stop(port):
    with server(port, flag=True) as (p, key, _):
        access(port, key)
        interrupted(port, key, "muse", p.terminate)
        assert p.wait() == 0
        print("SIGTERM after first events, both error formats and EOF passed", flush=True)


if __name__ == "__main__":
    if sys.argv[2] == "fault":
        from urllib.parse import urlparse
        with subprocess.Popen([sys.argv[1], "--fault"], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child:
            try:
                def fail():
                    child.stdin.write(b"!")
                    child.stdin.flush()
                interrupted(urlparse(child.stdout.readline().decode().strip()).port, "unused", "first", fail)
                assert child.wait() == 71
                print("process exit, both errors and EOF passed")
            finally:
                if child.poll() is None:
                    child.terminate()
        sys.exit(0)
    port = int(sys.argv[3]) if len(sys.argv) > 3 else 18736
    if len(sys.argv) > 4:
        stop(port)
        sys.exit(0)
    with server(port) as (p, key, url):
        access(port, key)
        calls(url, key)
