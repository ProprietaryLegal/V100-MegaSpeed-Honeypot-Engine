# SPDX-License-Identifier: Apache-2.0
"""Start a private Muse server and check completions against muse_words.py results."""
import argparse
import http.client
import json
from pathlib import Path
import socket
import subprocess
import time


def verify(body: dict, ids: list[int], word: int) -> None:
    choice, = body["choices"]
    if choice["finish_reason"] != "length" or choice["token_ids"] != [word]:
        raise ValueError(f"wanted {word} from {len(ids)} tokens, got {choice}")
    if body["usage"]["prompt_tokens"] != len(ids) or body["usage"]["completion_tokens"] != 1:
        raise ValueError(f"incomplete usage for {len(ids)} tokens")


def trial(args: argparse.Namespace) -> None:
    expected = json.loads((args.reference / "expected").read_text())
    questions = [json.loads(s) for s in (args.reference / "questions").read_text().splitlines()]
    if [len(q["prompt"]) for q in questions] != [13, 4096]:
        raise ValueError("supply the short and long public reference prompts")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    cmd = [args.program, "serve", args.pack, "--name", "muse", "--host", "127.0.0.1",
           "--port", str(port), "--kernels", args.kernels, "--windows", "16",
           "--cache", str(args.cache), "--chats", str(args.chats)]
    for card in args.card:
        cmd += ["--card", card]
    if args.room:
        cmd += ["--room", str(args.room)]
    with subprocess.Popen(cmd, stderr=subprocess.PIPE, text=True) as server:
        try:
            for line in server.stderr:
                print(line.rstrip(), flush=True)
                if "answers on http" in line:
                    break
            else:
                raise RuntimeError(f"server ended before readiness, code {server.wait()}")
            for case in questions:
                ids = case["prompt"]
                word = expected[str(len(ids))]
                request = {"model": "muse", "prompt": ids, "temperature": 0, "max_tokens": 1, "return_token_ids": True}
                conn = http.client.HTTPConnection("127.0.0.1", port)
                try:
                    start = time.monotonic_ns()
                    conn.request("POST", "/v1/completions", json.dumps(request), {"Content-Type": "application/json"})
                    reply = conn.getresponse()
                    body = json.loads(reply.read())
                    elapsed = (time.monotonic_ns() - start) // 1000
                finally:
                    conn.close()
                if reply.status != 200:
                    raise RuntimeError(f"{reply.status} {body}")
                verify(body, ids, word)
                print(len(ids), "tokens, FP32 first word", word, "HTTP microseconds", elapsed, flush=True)
                if args.spoil:
                    verify(body, ids, word + 1)
        finally:
            if server.poll() is None:
                server.terminate()
            print(server.stderr.read(), flush=True)
            server.wait()
    if server.returncode:
        raise RuntimeError(f"server exited {server.returncode}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program", type=Path)
    parser.add_argument("pack", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--card", action="append", required=True)
    parser.add_argument("--kernels", type=Path, required=True)
    parser.add_argument("--room", type=int)
    parser.add_argument("--chats", type=int, default=1)
    parser.add_argument("--cache", type=int, choices=(8, 16), default=16)
    parser.add_argument("--spoil", action="store_true")
    options = parser.parse_args()
    options.program = options.program.resolve(strict=True)
    trial(options)
