# SPDX-License-Identifier: Apache-2.0
"""Real paper smoke test for the common server header. Pass the binary, Muse cut and port."""
import subprocess
import sys
import time
from http.client import HTTPConnection
import anthropic
import openai

exe, pack, port = sys.argv[1:]
base = "http://127.0.0.1:" + port
args = [exe, "serve", pack, "--card", "paper", "--room", str(10 << 30),
        "--longest", "4096", "--name", "muse", "--port", port, "--serving-tag", "example-1"]
with subprocess.Popen(args, stderr=subprocess.PIPE, text=True) as proc:
    try:
        for line in proc.stderr:
            print(line, end="", flush=True)
            if "answers on " in line:
                break
        else:
            raise RuntimeError("paper did not start")
        conn = HTTPConnection("127.0.0.1", int(port))
        # The listener precedes the paper worker's first health probe.
        while True:
            conn.request("GET", "/health")
            r = conn.getresponse()
            body = r.read()
            assert r.getheader("x-ds-kit") == "example-1"
            if r.status == 200:
                break
            assert r.status == 503 and b"is starting" in body, (r.status, body)
            time.sleep(int(r.getheader("Retry-After")))
        conn.request("GET", "/missing")
        r = conn.getresponse()
        assert r.status == 404 and r.getheader("x-ds-kit") == "example-1", (r.status, r.read())
        r.read()
        conn.close()
        user = [{"role": "user", "content": "Hi"}]
        with anthropic.Anthropic(base_url=base, api_key="local", max_retries=0) as client:
            counted = client.messages.with_raw_response.count_tokens(model="muse", messages=user)
            assert counted.headers["x-ds-kit"] == "example-1" and counted.parse().input_tokens > 0
            print("Anthropic count and header", flush=True)
        with openai.OpenAI(base_url=base + "/v1", api_key="local", max_retries=0) as client:
            r = client.chat.completions.with_raw_response.create(model="muse", messages=user,
                stream=True, temperature=0, max_tokens=1, stream_options={"include_usage": True},
                extra_body={"return_token_ids": True})
            assert r.headers["x-ds-kit"] == "example-1"
            chunks = list(r.parse())
            assert chunks[0].prompt_token_ids and chunks[-1].usage.completion_tokens == 1
            assert len([w for chunk in chunks for c in chunk.choices for w in c.token_ids]) == 1
            print("OpenAI stream, token ids, usage and header", flush=True)
    finally:
        if proc.poll() is None:
            proc.terminate()
        assert proc.wait() == 0
