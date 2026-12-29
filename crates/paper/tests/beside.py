# SPDX-License-Identifier: Apache-2.0
"""Run beside.py run HONEYPOT PACK --card paper > paper.json
then run again with --card BUS --kernels DIR > bus.json on the card host.
Use beside.py compare paper.json bus.json on either host. Python 3.10+.

questions.json holds Muse IDs including BOS. The four passages start at
tokens 100, 400, 800 and 1 of docs/v100/architecture.md from "## Boards
and clocks", with a question appended. The last prompt runs twice.
Each mode starts its own server so both get a cold and a warm reading.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from http.client import HTTPConnection
import json
from pathlib import Path
from subprocess import PIPE, Popen
import sys
from threading import Barrier, Thread
from time import monotonic, sleep

raw = Path(__file__).with_name("questions.json").read_bytes()
questions = json.loads(raw)
if list(map(len, questions.values())) != [12, 5, 40, 200, 900, 3000]:
    raise ValueError("wrong question lengths")
questions["repeat"] = questions["long"]
names = list(questions)
count = 8
modes = {"greedy": dict(temperature=0),
         "seeded": dict(temperature=1, top_p=0.95, top_k=64, seed=7)}
labels = [f"{mode} {name}" for mode in modes for name in names]


def wait_for_model(port):
    # Listening precedes the first completed card probe. Wait only while
    # health explicitly says Starting. Never resend a completion.
    while True:
        conn = HTTPConnection("127.0.0.1", port)
        conn.request("GET", "/health")
        response = conn.getresponse()
        data = json.loads(response.read())
        conn.close()
        if response.status == 200 and data == {"status": "ok"}:
            return
        if response.status != 503 or data["error"]["message"] != 'model "muse" is starting':
            raise RuntimeError((response.status, data))
        sleep(0.25)


def ask(mode, name, port, ready):
    prompt = questions[name]
    body = json.dumps(dict(model="muse", prompt=prompt, **modes[mode],
                           max_tokens=count, ignore_eos=True, return_token_ids=True))
    conn = HTTPConnection("127.0.0.1", port)
    ready.wait()
    start = monotonic()
    conn.request("POST", "/v1/completions", body, {"Content-Type": "application/json"})
    response = conn.getresponse()
    data = response.read()
    conn.close()
    if response.status != 200:
        raise RuntimeError((name, response.status, data))
    answer = json.loads(data)
    choice, = answer["choices"]
    cached = answer["usage"]["prompt_tokens_details"]["cached_tokens"]
    ids = choice["token_ids"]
    if choice["prompt_token_ids"] != prompt or len(ids) != count:
        raise ValueError(f"{name} prompt or answer length changed")
    # A shared beginning-of-text ID alone also produces a cache hit.
    if name == "repeat" and cached < len(prompt) // 16 * 16:
        raise ValueError(f"only {cached} cached tokens on second reading")
    print(f"{mode} {name} {len(prompt)} rows, {cached} cached, {monotonic()-start:.2f}s, {ids}", file=sys.stderr)
    return f"{mode} {name}", ids


def course(args, mode):
    cmd = [args.binary, "serve", args.pack, "--card", args.card, "--name", "muse",
           "--chats", "4", "--windows", "4", "--longest", "4096", "--port", str(args.port)]
    if args.kernels:
        cmd.extend(["--kernels", args.kernels])
    if args.card == "paper":
        cmd.extend(["--room", str(10 << 30)])
    answers = {}
    drain = None
    with Popen(cmd, stderr=PIPE, text=True) as proc:
        try:
            for line in proc.stderr:
                print(line, end="", file=sys.stderr)
                if "muse answers on http://" in line:
                    break
            else:
                raise RuntimeError(f"server exited {proc.wait()} before listening")
            drain = Thread(target=sys.stderr.writelines, args=(proc.stderr,))
            drain.start()
            wait_for_model(args.port)
            with ThreadPoolExecutor(4) as pool:
                for batch in (names[:1], names[1:5], names[5:6], names[6:]):
                    ready = Barrier(len(batch))
                    jobs = [pool.submit(ask, mode, name, args.port, ready) for name in batch]
                    answers.update(job.result() for job in jobs)
        finally:
            proc.terminate()
            proc.wait()
            if drain is not None:
                drain.join()
    return answers


def run(args):
    answers = {}
    for mode in modes:
        answers.update(course(args, mode))
    print(json.dumps(dict(card=args.card, questions=sha256(raw).hexdigest(),
                          modes=modes, answers=answers)))


def load(path):
    data = json.loads(path.read_bytes())
    if data["modes"] != modes or data["questions"] != sha256(raw).hexdigest() or set(data["answers"]) != set(labels):
        raise ValueError(f"{path} used different modes or questions")
    for ids in data["answers"].values():
        if len(ids) != count or any(type(i) is not int or i < 0 for i in ids):
            raise ValueError(f"{path} has an incomplete or invalid answer")
    return data


def compare(args):
    left, right = load(args.paper), load(args.bus)
    if left["card"] != "paper" or right["card"] == "paper":
        raise ValueError("expected paper then a bus")
    failed = False
    for name in labels:
        a, b = left["answers"][name], right["answers"][name]
        for i, (x, y) in enumerate(zip(a, b), 1):
            if x != y:
                print(f"{name} differs at word {i}, paper {x}, {right['card']} {y}")
                failed = True
                break
        else:
            print(f"{name} same {count} words")
    sys.exit(int(failed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    server = sub.add_parser("run")
    server.add_argument("binary")
    server.add_argument("pack")
    server.add_argument("--card", required=True)
    server.add_argument("--kernels")
    server.add_argument("--port", type=int, default=19382)
    server.set_defaults(action=run)
    check = sub.add_parser("compare")
    check.add_argument("paper", type=Path)
    check.add_argument("bus", type=Path)
    check.set_defaults(action=compare)
    options = parser.parse_args()
    options.action(options)
