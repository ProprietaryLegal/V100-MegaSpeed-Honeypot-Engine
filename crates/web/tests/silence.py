# SPDX-License-Identifier: Apache-2.0
"""python silence.py OUT/release/examples/scripted. Check real time over loopback."""
# https://html.spec.whatwg.org/multipage/server-sent-events.html
# https://platform.claude.com/docs/en/build-with-claude/streaming
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
import json
import subprocess
import sys
import time
from urllib.parse import urlparse


def listen(path, prompt):
    api = path == "/v1/messages"
    body = dict(model="first", stream=True, max_tokens=30)
    if path == "/v1/completions":
        body.update(prompt=prompt)
    else:
        body.update(messages=[dict(role="user", content=prompt)])
    if not api:
        body.update(return_token_ids=True, stream_options=dict(include_usage=True))
    conn = HTTPConnection(host, port=port, timeout=12)
    start = time.monotonic()
    try:
        conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
        reply = conn.getresponse()
        assert reply.status == 200
        assert time.monotonic() - start < 1, "stream headers waited for the engine"
        if prompt == "watch-fault":
            lines = [line for line in reply.read().splitlines() if line.startswith(b"data: ")]
            assert len(lines) == 1 and json.loads(lines[0][6:])["error"]["type"] == "server_error"
            assert time.monotonic() - start < 1
            print("Health::Fault sent a terminal error during prefill")
            return
        ticks = []
        docs = []
        done = False
        event = None
        for raw in reply:
            line = raw.strip()
            if not line:
                continue
            if line.startswith(b":"):
                assert not api
                ticks.append(time.monotonic() - start)
            elif line.startswith(b"event: "):
                assert api
                event = line[7:]
            elif line == b"data: [DONE]":
                assert not api
                done = True
            else:
                assert line.startswith(b"data: ")
                doc = json.loads(line[6:])
                if api:
                    assert event == doc["type"].encode()
                    if event == b"ping":
                        ticks.append(time.monotonic() - start)
                        continue
                docs.append(doc)
        expected = 2 if prompt == "slow-read" else 1
        assert len(ticks) == expected, (path, prompt, ticks)
        assert all(abs(t - 10*i) < 0.6 for i, t in enumerate(ticks, 1)), ticks
        if api:
            assert docs[0]["type"] == "message_start" and docs[-1]["type"] == "message_stop"
            assert docs[0]["message"]["usage"]["cache_read_input_tokens"] == 2
        else:
            assert done and docs[-2]["choices"][0]["finish_reason"] == "stop"
            assert docs[-1]["usage"]["prompt_tokens_details"]["cached_tokens"] == 2
            assert sum(len(d["choices"][0]["token_ids"]) for d in docs[:-1]) == 9
        print(f"{path} {prompt} seconds {ticks}")
    finally:
        conn.close()


if __name__ == "__main__":
    with subprocess.Popen([sys.argv[1]], stdout=subprocess.PIPE, text=True) as server:
        try:
            address = urlparse(server.stdout.readline().strip())
            host, port = address.hostname, address.port
            with ThreadPoolExecutor(6) as pool:
                jobs = [pool.submit(listen, path, prompt)
                        for prompt in ("slow-read", "slow-write")
                        for path in ("/v1/completions", "/v1/chat/completions", "/v1/messages")]
                for job in jobs:
                    job.result()
            listen("/v1/completions", "watch-fault")
        finally:
            server.terminate()
