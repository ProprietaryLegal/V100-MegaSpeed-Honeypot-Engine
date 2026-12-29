# SPDX-License-Identifier: Apache-2.0
"""Exercise the live HTTP program and drain real card workers with SIGTERM."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
import json
import socket
import subprocess
import sys


def run(args: list[str]) -> None:
    host = "127.0.0.1"
    with socket.socket() as choose:
        choose.bind((host, 0))
        port = choose.getsockname()[1]

    def request(route: str, data: dict[str, object] | None = None) -> dict:
        connection = HTTPConnection(host, port, timeout=30)
        try:
            if data is None:
                connection.request("GET", route)
            else:
                connection.request("POST", route, json.dumps(data), {"Content-Type": "application/json"})
            reply = connection.getresponse()
            result = json.loads(reply.read())
            assert reply.status == 200, (route, reply.status, result)
            return result
        finally:
            connection.close()

    server = subprocess.Popen([args[0], "serve", *args[1:], "--host", host, "--port", str(port)],
                              stderr=subprocess.PIPE, text=True)
    try:
        assert server.stderr is not None
        for line in server.stderr:
            print(line, end="", flush=True)
            if f"answers on http://{host}:{port}" in line:
                break
        else:
            raise RuntimeError(f"startup ended with {server.wait()}")
        assert request("/health")["status"] == "ok"
        model = request("/v1/models")["data"][0]["id"]

        def ask(n: int) -> str:
            reply = request("/v1/chat/completions", dict(model=model, temperature=0, max_tokens=12,
                            messages=[dict(role="user", content=f"Count to {n}.")]))
            assert reply["usage"]["completion_tokens"] > 0
            return reply["choices"][0]["message"]["content"]

        alone = [ask(n) for n in range(1, 5)]
        with ThreadPoolExecutor(4) as clients:
            together = list(clients.map(ask, range(1, 5)))
        assert alone == together and any(alone)
        # The soft cap is 20. A +100 bias must win on either vocabulary
        # shard, even if that word originally had the lowest score.
        for wanted in [65811, 137556]:
            one = request("/v1/completions", dict(model=model, temperature=0, prompt=[35], max_tokens=1,
                          logit_bias={str(wanted): 100}, logprobs=3, return_token_ids=True,
                          return_tokens_as_token_ids=True))["choices"][0]
            assert one["token_ids"] == [wanted], one
            top, = one["logprobs"]["top_logprobs"]
            assert max(top, key=top.get) == f"token_id:{wanted}", top
        print("bias and reported best score select either shard", flush=True)

        # The fixed assistant prefix and stop word live on different
        # ranks. The JSON grammar must permit just {} for the body.
        ids = [328, 76976, 200023, 14488, 200008]
        schema = {"type": "object", "properties": {}, "additionalProperties": False}
        form = {"type": "json_schema", "json_schema": {"name": "empty", "strict": True, "schema": schema}}
        one = request("/v1/chat/completions", dict(model=model, temperature=0, max_tokens=8,
                      messages=[dict(role="user", content="Answer with an empty JSON object.")],
                      return_token_ids=True, logit_bias={str(i): 100 for i in ids}, response_format=form,
                      logprobs=True, top_logprobs=3))["choices"][0]
        assert one["token_ids"] == ids and one["finish_reason"] == "stop", one
        assert json.loads(one["message"]["content"]) == {}, one
        log, = one["logprobs"]["content"]
        assert log["bytes"] == [123, 125] and log["top_logprobs"][0]["token"] == "{}", log
        print("structured response, stop ID and reported best token agree", flush=True)
        assert request("/health")["status"] == "ok"
        print("healthy before and after, four concurrent replies match the four individual replies")
    finally:
        if server.poll() is None:
            server.terminate()
        tail = server.communicate(timeout=30)[1]
        print(tail, end="")
        if server.returncode or "HONEYPOT-FAULT" in tail:
            raise RuntimeError(f"server exited with {server.returncode}")


if __name__ == "__main__":
    run(sys.argv[1:])
