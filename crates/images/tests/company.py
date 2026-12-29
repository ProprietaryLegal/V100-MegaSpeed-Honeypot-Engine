# SPDX-License-Identifier: Apache-2.0
from concurrent.futures import ThreadPoolExecutor
from threading import Event
import json
import time


def company(args, request, ask, block, text):
    started = Event()
    times = []

    def writer():
        opts = dict(messages=[dict(role="user", content="Count upwards from one.")],
                    stream=True, max_tokens=256, ignore_eos=True, temperature=0,
                    reasoning_effort="none", return_token_ids=True)
        with request("/v1/chat/completions", opts) as stream:
            for line in stream:
                if line.startswith(b"data:") and line[5:].strip() != b"[DONE]":
                    v = json.loads(line[5:])
                    if any(c.get("token_ids") for c in v["choices"]):
                        times.append(time.monotonic())
                        started.set()

    photo = [dict(role="user", content=[block(0, False, folder="4096"), text("Describe.")])]
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(writer)
        future.add_done_callback(lambda _: started.set())
        started.wait()
        if future.done():
            future.result()
            raise ValueError("writer ended before picture")
        before = time.monotonic()
        result = ask(photo, False)
        after = time.monotonic()
        future.result()
    assert result["usage"]["prompt_tokens"] > 4096
    gaps = [b-a for a,b in zip(times, times[1:]) if b > before and a < after]
    print("picture seconds", after-before, "writer events", len(times), "overlap", len(gaps),
          "largest writer gap", max(gaps), flush=True)
    assert len(gaps) >= 20 and times[-1] > after
    args.output.write_text(json.dumps(dict(picture=result, writer_gaps=gaps), indent=2))
