# SPDX-License-Identifier: Apache-2.0
"""python paper.py HONEYPOT PACK [PORT] with Muse's tokenizer and real layers."""
from concurrent.futures import ThreadPoolExecutor
import json
import subprocess
import sys
import time
from urllib.error import HTTPError
from threading import Barrier
from urllib.request import Request, urlopen

import jsonschema


def ask(path, **body):
    data = {"model": "muse", "temperature": 0, "return_token_ids": True, **body}
    req = Request(url + "/v1/" + path, json.dumps(data).encode(), {"Content-Type": "application/json"})
    try:
        with urlopen(req) as response:
            return json.load(response)["choices"][0]
    except HTTPError as error:
        raise AssertionError(error.read()) from error


def constrained():
    schema = {"type": "object", "properties": {}, "additionalProperties": False}
    # Muse tokenizer IDs of ' to', '=user', '<|message|>', '{}', '<|eot|>'.
    ids = [328, 76976, 200023, 14488, 200008]
    form = {"type": "json_schema", "json_schema": {"name": "empty", "strict": True, "schema": schema}}
    item = ask("chat/completions", messages=[{"role": "user", "content": "Answer with an empty JSON object."}],
               logit_bias={str(i): 100 for i in ids}, logprobs=True, top_logprobs=3, response_format=form, max_tokens=8)
    assert item["token_ids"] == ids and item["finish_reason"] == "stop", item
    jsonschema.validate(json.loads(item["message"]["content"]), schema)
    log, = item["logprobs"]["content"]
    assert log["bytes"] == [123, 125] and log["top_logprobs"][0]["token"] == "{}", log
    print("validated JSON", ids, log, flush=True)


def odds(**penalties):
    # Paris and Tokyo are single Muse words. Both survive the second mask.
    ids = {"65811": 60, str(tokyo): 60}
    item = ask("completions", prompt=[35], guided_choice=["ParisParis", "ParisTokyo"],
               logit_bias=ids, logprobs=5, max_tokens=2, **penalties)
    assert item["token_ids"][0] == 65811, item
    top = item["logprobs"]["top_logprobs"][1]
    return top["Paris"] - top["Tokyo"]


def ordinary(prompt):
    item = ask("completions", prompt=prompt, seed=7, temperature=1, top_p=.95, top_k=64, min_p=.01,
               max_tokens=4, ignore_eos=True)
    assert len(item["token_ids"]) == 4
    return item["token_ids"]


def test():
    constrained()
    forced = ask("completions", prompt=[35], guided_choice=["7+7"], logprobs=3, max_tokens=6)
    assert forced["text"] == "7+7" and forced["finish_reason"] == "stop", forced
    assert "".join(forced["logprobs"]["tokens"]) == "7+7", forced
    print("forced", forced["token_ids"], flush=True)
    before = odds()
    after = odds(presence_penalty=1, frequency_penalty=.5)
    repeated = odds(repetition_penalty=2)
    assert abs(before - after - 1.5) < .07, (before, after)
    # A positive score of 60 plus the capped head value [-20, 20] is halved.
    assert 19.9 < before - repeated < 40.1, (before, repeated)
    print("Paris/Tokyo log odds", before, after, repeated, flush=True)
    prompts = [[35], [328, 35, 14488]]
    expected = [ordinary(p) for p in prompts]
    start = Barrier(3)

    def together(f, *args):
        start.wait()
        return f(*args)

    with ThreadPoolExecutor(3) as pool:
        others = [pool.submit(together, ordinary, p) for p in prompts]
        pool.submit(together, constrained).result()
        actual = [future.result() for future in others]
    assert actual == expected, (actual, expected)
    print("unchanged next to JSON", actual)


if __name__ == "__main__":
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(sys.argv[2] + "/tokenizer.json")
    tokyo, = tokenizer.encode("Tokyo", add_special_tokens=False).ids
    port = sys.argv[3] if len(sys.argv) > 3 else "18726"
    url = "http://127.0.0.1:" + port
    cmd = [sys.argv[1], "serve", sys.argv[2], "--card", "paper", "--room", str(10 << 30),
           "--name", "muse", "--chats", "4", "--windows", "4", "--longest", "4096", "--port", port]
    with subprocess.Popen(cmd, stderr=subprocess.PIPE, text=True) as server:
        try:
            for line in server.stderr:
                print(line, end="", file=sys.stderr)
                if "muse answers on " + url in line:
                    break
            else:
                raise RuntimeError("paper did not bind")
            while server.poll() is None:
                try:
                    with urlopen(url + "/health") as status:
                        assert json.load(status) == {"status": "ok"}
                    break
                except HTTPError as health:
                    if health.code != 503 or json.load(health)["error"]["message"] != 'model "muse" is starting':
                        raise
                    time.sleep(.25)
            else:
                raise RuntimeError("paper stopped before its first probe")
            test()
        finally:
            if server.poll() is None:
                server.terminate()
            sys.stderr.write(server.stderr.read())
