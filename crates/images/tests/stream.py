# SPDX-License-Identifier: Apache-2.0
"""Local two-protocol witness, using the three lossless image inputs of eyes."""
import argparse
import base64
import json
import time
import zlib
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError


def request(path, body):
    return urlopen(Request(args.url + path, json.dumps(dict(model="muse-glimmer", **body)).encode(),
                           {"Content-Type": "application/json", "anthropic-version": "2023-06-01"}), timeout=300)


def altered(photo):
    # Change a real sample without changing the dimensions or PNG integrity.
    p, chunks = 8, []
    while p < len(photo):
        n = int.from_bytes(photo[p:p+4], "big")
        chunks.append((photo[p+4:p+8], photo[p+8:p+8+n]))
        p += n+12
    scan = bytearray(zlib.decompress(b"".join(d for tag, d in chunks if tag == b"IDAT")))
    scan[1] ^= 128
    def chunk(tag, data):
        return len(data).to_bytes(4, "big") + tag + data + zlib.crc32(tag+data).to_bytes(4, "big")
    return photo[:8] + chunk(*chunks[0]) + chunk(b"IDAT", zlib.compress(scan)) + chunk(b"IEND", b"")


def block(i, anthropic, change=False, folder="mixed"):
    raw = (args.ref / folder / f"{i}.png").read_bytes()
    data = base64.b64encode(altered(raw) if change else raw).decode()
    if anthropic:
        return dict(type="image", source=dict(type="base64", media_type="image/png", data=data))
    return dict(type="image_url", image_url=dict(url="data:image/png;base64," + data))


def text(s):
    return dict(type="text", text=s)


def ask(messages, anthropic):
    opts = dict(messages=messages, stream=True, max_tokens=args.tokens, temperature=0)
    if anthropic:
        opts.update(thinking={"type": "disabled"})
    else:
        opts.update(reasoning_effort="none", stream_options={"include_usage": True}, return_token_ids=True)
    words, plain, reasoning, usage = [], [], [], {}
    start = time.monotonic()
    with request("/v1/messages" if anthropic else "/v1/chat/completions", opts) as stream:
        for line in stream:
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                assert not anthropic
                break
            v = json.loads(payload)
            assert "error" not in v, v
            if anthropic:
                if v["type"] == "message_stop":
                    break
                usage.update(v.get("message", {}).get("usage", {}))
                usage.update(v.get("usage", {}))
                d = v.get("delta", {})
                plain.append(d.get("text", ""))
                reasoning.append(d.get("thinking", ""))
            else:
                usage.update(v.get("usage") or {})
                for choice in v["choices"]:
                    words.extend(choice.get("token_ids") or [])
                    d = choice["delta"]
                    plain.append(d.get("content") or "")
                    reasoning.append(d.get("reasoning_content") or "")
        else:
            raise ValueError("incomplete stream")
    assert usage and (words or anthropic and usage["output_tokens"] > 0), usage
    cached = usage.get("cache_read_input_tokens") if anthropic else (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    row = dict(words=words, text="".join(plain), thinking="".join(reasoning), cached=cached, usage=usage,
               seconds=time.monotonic()-start)
    print("messages" if anthropic else "chat", usage, row["seconds"], flush=True)
    return row


def check_boundary():
    def count(parts):
        with request("/tokenize", dict(messages=[dict(role="user", content=parts)])) as res:
            return json.load(res)["tokens"]
    parts = [block(0, False), text("Next."), block(1, False), text("Finally."), block(2, False)]
    ids = count(parts)
    assert ids.count(200092) == 107 and ids.count(200080) == ids.count(200081) == 3, len(ids)
    assert all(n < 202240 for n in ids)
    with request("/v1/messages/count_tokens", dict(messages=[dict(role="user", content=[
            block(0, True), text("Next."), block(1, True), text("Finally."), block(2, True)])])) as res:
        assert json.load(res)["input_tokens"] == len(ids)
    from limits import refusals
    refusals(args.ref, request, block, count)
    assert count(parts) == ids


def run():
    # Binding the port can precede completion of weight transfers.
    if not args.present:
        while True:
            try:
                with urlopen(args.url + "/health", timeout=30) as response:
                    assert response.status == 200
                break
            except HTTPError as exc:
                if exc.code != 503 or b"starting" not in exc.read():
                    raise
                time.sleep(.1)
    if args.company:
        from company import company
        return company(args, request, ask, block, text)
    if not args.present:
        check_boundary()
        if args.boundary:
            return
    if not args.present and not args.restored:
        changed = ask([dict(role="user", content=[block(0, False, True), text("Describe the photograph.")])], False)
        assert changed["cached"] == 0, changed
    results = {}
    expected = json.loads(args.compare.read_text()) if args.compare else None
    told = json.loads(args.beside.read_text()) if args.beside else expected
    for a in ([True, False] if args.restored else [False, True]):
        questions = ["Describe the photograph.", "Read the title of this page.", "What colors are in this strip?",
                     "Describe each of these images in order."]
        for i in ([2, 1, 0, 3] if args.restored else range(4)):
            q = questions[i]
            parts = [block(i, a)] if i < 3 else [block(0, a), text("Then"), block(1, a), text("Then"), block(2, a)]
            messages = [dict(role="user", content=parts + [text(q)])]
            key = f"{a}-{i}"
            first = results[key] = ask(messages, a)
            if not args.present:
                length = first["usage"].get("prompt_tokens") or first["usage"]["input_tokens"] + first["cached"]
                if args.restored:
                    assert first["cached"] == length - 1, (key, first)
                elif not a and i == 0:
                    assert first["cached"] < length - 24, "different photographs shared picture rows"
            previous = told[key] if told else first
            messages += [dict(role="assistant", content=previous["text"]), dict(role="user", content="What else do you see?")]
            second = results[key+"-next"] = ask(messages, a)
            if not args.present:
                assert second["cached"] >= length, (key, length, second)
            args.output.write_text(json.dumps(results, indent=2))
    if args.beside:
        # The tower adds in another order than the reference, so an answer may part from it at a near tie. Which is nearer to Meta's own numbers is measured by `eyes`.
        other = json.loads(args.beside.read_text())
        same = sum(all(other[key][field] == row[field] for field in ("words", "text", "thinking")) for key, row in results.items())
        for key, row in results.items():
            print(key, "| beside:", repr(other[key]["thinking"] + other[key]["text"]), "| ours:", repr(row["thinking"] + row["text"]), flush=True)
        print(f"{same} of {len(results)} answers as the reference gives them", flush=True)
    if expected:
        assert expected.keys() == results.keys()
        for key, row in results.items():
            for field in ("words", "text", "thinking"):
                assert expected[key][field] == row[field], (key, field, expected[key][field], row[field])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("url")
    p.add_argument("ref", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--tokens", type=int, default=32)
    p.add_argument("--present", action="store_true")
    p.add_argument("--boundary", action="store_true")
    p.add_argument("--compare", type=Path)
    p.add_argument("--beside", type=Path)
    p.add_argument("--restored", action="store_true")
    p.add_argument("--company", action="store_true")
    args = p.parse_args()
    try:
        run()
    except HTTPError as exc:
        print(exc.read(500))
        raise
