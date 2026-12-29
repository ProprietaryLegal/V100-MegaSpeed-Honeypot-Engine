# SPDX-License-Identifier: Apache-2.0
"""python load.py OUT/release/examples/scripted. Linux reads the server's live RSS."""
# https://www.rfc-editor.org/rfc/rfc9112#section-7.1
# https://developers.openai.com/api/reference/resources/chat
import asyncio
import json
import pathlib
import sys
import time
from urllib.parse import urlparse


def rss(pid):
    fields = pathlib.Path(f"/proc/{pid}/status").read_text().splitlines()
    return int(next(row for row in fields if row.startswith("VmRSS:")).split()[1])


async def post(port, prompt, streaming, keep=False):
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    body = json.dumps({"model": "first", "messages": [{"role": "user", "content": prompt}],
                       "stream": streaming, "max_tokens": 1024}).encode()
    writer.write(b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
                 + f"Connection: {'keep-alive' if keep else 'close'}\r\nContent-Length: {len(body)}\r\n\r\n".encode() + body)
    await writer.drain()
    return reader, writer


async def departure(server, port, prompt, streaming, pipeline=False):
    reader, writer = await post(port, prompt, streaming, pipeline)
    assert await server.stdout.readline() == b"waiting\n"
    if streaming:
        assert (await reader.readuntil(b"\r\n\r\n")).startswith(b"HTTP/1.1 200 ")
    if pipeline:
        writer.write(b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n")
        await writer.drain()
    start = time.monotonic()
    writer.close()
    await writer.wait_closed()
    assert await asyncio.wait_for(server.stdout.readline(), 1) == b"dropped\n"
    elapsed = time.monotonic() - start
    print(f"{prompt} stream={streaming} pipeline={pipeline} Listening dropped in {1000*elapsed:.1f} ms")
    # Include loopback, the worker waking up and the child stdout handoff.
    assert elapsed < 0.040, elapsed


async def flood(port, pid):
    count = 200
    pieces = [0] * count
    starts, ends, memory = [], [], []
    checkpoints = iter([100, 300, 500, 700])
    checkpoint = next(checkpoints)

    async def one(i):
        nonlocal checkpoint
        reader, writer = await post(port, "flood", True)
        try:
            head = await reader.readuntil(b"\r\n\r\n")
            assert head.startswith(b"HTTP/1.1 200 ") and b"Transfer-Encoding: chunked" in head
            finish = False
            while True:
                n = int(await reader.readline(), 16)
                assert n > 0
                data = await reader.readexactly(n)
                assert await reader.readexactly(2) == b"\r\n"
                if data == b"data: [DONE]\n\n":
                    assert finish and pieces[i] == 800
                    assert await reader.readexactly(5) == b"0\r\n\r\n"
                    assert await reader.read() == b""
                    ends.append(time.monotonic())
                    break
                assert data.startswith(b"data: ") and data.endswith(b"\n\n")
                choice, = json.loads(data[6:])["choices"]
                assert not finish
                if choice["finish_reason"] is not None:
                    assert choice["finish_reason"] == "stop"
                    finish = True
                elif "role" in choice["delta"]:
                    assert choice["delta"]["role"] == "assistant"
                else:
                    assert choice["delta"]["content"] == "x"
                    if not pieces[i]:
                        starts.append(time.monotonic())
                    pieces[i] += 1
                    if pieces[i] == checkpoint and min(pieces) == checkpoint:
                        memory.append(rss(pid))
                        checkpoint = next(checkpoints, None)
        finally:
            writer.close()
            await writer.wait_closed()

    await asyncio.gather(*(one(i) for i in range(count)))
    assert len(starts) == len(ends) == count and max(starts) < min(ends)
    print(f"{count} connections, {sum(pieces)} pieces. Last first word after {max(starts)-min(starts):.3f}s, "
          f"earliest finish after {min(ends)-min(starts):.3f}s. RSS KiB at 100/300/500/700 words: {memory}")
    assert len(memory) == 4 and max(memory) - min(memory) < 4096


async def run():
    server = await asyncio.create_subprocess_exec(sys.argv[1], stdout=asyncio.subprocess.PIPE)
    try:
        async with asyncio.timeout(20):
            port = urlparse((await server.stdout.readline()).decode().strip()).port
            await departure(server, port, "prefill", False, pipeline=True)
            await departure(server, port, "prefill", False)
            await departure(server, port, "prefill", True)
            await departure(server, port, "quiet", False)
            await departure(server, port, "quiet", True)
            await flood(port, server.pid)
    finally:
        if server.returncode is None:
            server.terminate()
        await server.wait()


asyncio.run(run())
