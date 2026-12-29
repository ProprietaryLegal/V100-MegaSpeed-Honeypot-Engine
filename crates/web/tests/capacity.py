# SPDX-License-Identifier: Apache-2.0
"""Run with the scripted example on Linux. Only connects to the child."""
from contextlib import ExitStack
from http.client import HTTPConnection
from pathlib import Path
from socket import create_connection, SOL_SOCKET, SO_RCVBUF
import subprocess
import sys
import time
from urllib.parse import urlsplit


def sample(label):
    proc = Path(f"/proc/{child.pid}")
    status = dict(line.split(":", 1) for line in (proc / "status").read_text().splitlines())
    print(label, "threads", status["Threads"].strip(), "RSS", status["VmRSS"].strip(),
          "files", len(list((proc / "fd").iterdir())), flush=True)


def health(c):
    c.request("GET", "/health")
    r = c.getresponse()
    assert r.status == 200 and r.read() == b'{"status":"ok"}'


def many():
    with ExitStack() as clients:
        for i in range(256):
            c = HTTPConnection(*addr, timeout=3)
            clients.callback(c.close)
            health(c)
            if i == 191:
                sample("192 idle")
            if i >= 192:
                c.request("POST", "/v1/completions", b'{"model":"first","prompt":"prefill","stream":true}')
                r = c.getresponse()
                clients.callback(r.close)
                assert r.status == 200 and r.chunked and child.stdout.readline() == b"waiting\n"
        sample("192 idle and 64 streams including scripted writers")
        extra = HTTPConnection(*addr, timeout=3)
        try:
            extra.request("GET", "/health")
            answer = extra.getresponse()
            assert answer.status == 503 and answer.getheader("Retry-After") == "1", answer.status
            assert answer.will_close and b"error" in answer.read()
        finally:
            extra.close()
    for _ in range(64):
        assert child.stdout.readline() == b"dropped\n"
    sample("all streams dropped")


def short():
    for share in (True, False):
        c = HTTPConnection(*addr, timeout=3)
        start = time.monotonic()
        for i in range(10_000):
            health(c)
            if i == 0:
                first = c.sock
            if share:
                assert c.sock is first and first is not None
            else:
                c.close()
        sample(f"10000 share={share} {time.monotonic() - start:.3f}s")
        c.close()


def minute():
    with create_connection(addr, 65) as idle, create_connection(addr, 65) as slow, create_connection(addr, 65) as unread:
        unread.setsockopt(SOL_SOCKET, SO_RCVBUF, 4096)
        # Returning one million six-digit IDs exceeds the local socket buffer.
        body = (b'{"model":"first","prompt":[' + b'100000,' * 999999 +
                b'100000],"return_token_ids":true,"stream":true}')
        unread.sendall(b"POST /v1/completions HTTP/1.1\r\nHost: local\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
        slow.sendall(b"POST /tokenize HTTP/1.1\r\nHost: local\r\nContent-Length: 100\r\n\r\n")
        start = time.monotonic()
        for i in range(60):
            slow.sendall(b" ")
            if i in (0, 5, 59):
                sample(f"minute second {i}")
                check = HTTPConnection(*addr, timeout=3)
                health(check)
                check.close()
            time.sleep(max(0, start + i + 1 - time.monotonic()))
        assert slow.recv(1024).startswith(b"HTTP/1.1 408 ")
        assert idle.recv(1) == b""
        sample("minute over")
        check = HTTPConnection(*addr, timeout=3)
        check.request("GET", "/metrics")
        assert b"honeypot_active_answers 0\n" in check.getresponse().read()
        check.close()


with subprocess.Popen([sys.argv[1]], stdout=subprocess.PIPE) as child:
    try:
        addr = ("127.0.0.1", urlsplit(child.stdout.readline().decode().strip()).port)
        sample("start")
        many()
        short()
        minute()
    finally:
        child.terminate()
