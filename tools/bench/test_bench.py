# SPDX-License-Identifier: Apache-2.0
"""Exercise the commands through a local HTTP server and a pretend nvidia-smi."""
import ast
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent


class Door(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path != "/v1/models":
            self.send_error(404)
            return
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"data":[{"id":"clock","capacity_tokens":87888}]}')

    def do_POST(self):
        b = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert b["model"] == "clock"
        self.send_response(200)
        self.end_headers()
        if self.path == "/tokenize":
            self.wfile.write(json.dumps({"count": len(b["prompt"]) // 3,
                                         "max_model_len": 87888}).encode())
            return
        assert self.path == "/v1/chat/completions" and b["stream"]
        msgs = b["messages"]
        text = msgs[0]["content"]
        prompt = sum(len(m["content"]) // 3 for m in msgs) + 20
        cached = self.server.seen.setdefault(text, 0)
        self.server.seen[text] = prompt - 16
        fault = self.server.fault
        limit = b["max_tokens"]
        quote = limit == 900
        delay = .15 if fault in ("default", "ends") and limit == 500 else .06
        dice = b["seed"] if fault == "ends" and limit == 500 and b["temperature"] == 1 else 0
        if dice:
            self.server.dice.append(dice)
        ended, copied = dice == 1, limit == 500 and (fault == "copied" or dice == 2)
        if quote:
            passage = text.split("BEGIN PASSAGE\n")[1].split("\nEND PASSAGE")[0]
        if limit == 500:
            assert b["reasoning_effort"] == "low"
            if fault == "fast":
                delay = .03
            if fault == "cache":
                cached = prompt - 1
            if fault == "short":
                limit -= 1
            if ended:
                limit = 402
        if fault == "slow" and limit == 500:
            self.server.writes += 1
            if self.server.writes == 3:
                delay = .35
        time.sleep(.06)
        def emit(obj):
            self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n")
        emit({"choices": [{"delta": {"reasoning_content": "start"}}]})
        if limit > 1:
            time.sleep(delay)
            content = passage if quote and fault != "copy" else " end"
            if copied:
                content = text[:400]
            emit({"choices": [{"delta": {"content": content}}]})
        emit({"choices": [{"finish_reason": "stop" if quote or ended else "length"}],
              "usage": {"prompt_tokens": prompt, "completion_tokens": 467 if quote else limit,
                        "prompt_tokens_details": {"cached_tokens": cached}}})
        if fault != "done":
            self.wfile.write(b"data: [DONE]\n\n")


class TestBench(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)
        self.door = ThreadingHTTPServer(("127.0.0.1", 0), Door)
        self.door.request_queue_size = 32
        self.door.socket.listen(32)
        self.door.seen = {}
        self.door.writes = 0
        self.door.dice = []
        threading.Thread(target=self.door.serve_forever, daemon=True).start()
        self.addCleanup(self.door.server_close)
        self.addCleanup(self.door.shutdown)

    def command(self, script, *args):
        return subprocess.run([sys.executable, "-B", HERE / script, *args], cwd=self.path,
                              env=dict(os.environ, PATH=str(self.path)), text=True, capture_output=True)

    def measure(self, fault="", *parts):
        self.door.fault = fault
        busy = f"echo '00000000:01:00.0, {os.getppid()}'" if fault == "busy" else ":"
        smi = self.path / "nvidia-smi"
        smi.write_text(f"""#!/bin/sh
case "$1" in
--query-compute-apps=*) echo '00000000:01:00.0, {os.getpid()}'; {busy};;
--query-gpu=pci.bus_id,index,name,power.limit,clocks.sm,clocks.mem) [ "$4" = 00000000:01:00.0 ] && echo '00000000:01:00.0, 0, pretend, 200.00, 1200, 1053';;
*) exit 1;;
esac
""")
        smi.chmod(0o755)
        if fault == "default":
            return self.command("bench.py", f"http://127.0.0.1:{self.door.server_port}")
        return self.command("bench.py", f"http://127.0.0.1:{self.door.server_port}",
                            "--out", fault or "ok", "--reads=", "--turns=", "--contexts=1000",
                            "--kinds=prose", "--quotes=", "--chats=", "--feel=", *parts)

    def test_default(self):
        r = self.measure("default")
        self.assertEqual(r.returncode, 0, r.stderr)
        result, = self.path.glob("bench-*.json")
        data = json.loads(result.read_text())
        self.assertEqual(len(data["laps"]), 2 * (4 + 1 + 16 + 2 + 3 + 9 + 3))
        for n in (1, 4, 8):
            for size in (100, 1000, 10000):
                self.assertIn(f"first {n} {size}", data["plan"])
                times = [x["value"] for x in data["laps"] if x["name"] == f"first {n} {size}"]
                self.assertEqual(len(times), 2)
                for seconds in times:
                    self.assertAlmostEqual(seconds, .06, delta=.025)
            pauses = [x["value"] for x in data["laps"] if x["name"] == f"pause {n}"]
            self.assertEqual(len(pauses), 2)
            for pause in pauses:
                self.assertAlmostEqual(pause, .15, delta=.025)

    def test_clock(self):
        r = self.measure("", "--reads=1000", "--quotes=1000", "--turns=900", "--chats=2")
        self.assertEqual(r.returncode, 0, r.stderr)
        data = json.loads((self.path / "ok").read_text())
        self.assertEqual(data["room"], 87888)
        self.assertEqual(len(data["laps"]), 12)
        for lap in data["laps"]:
            if lap["name"].startswith(("write", "together")):
                expected = 499 / .06 * (2 if lap["name"] == "together 2" else 1)
                self.assertAlmostEqual(lap["value"], expected, delta=expected * .12)
            if lap["name"].startswith("read"):
                self.assertAlmostEqual(lap["value"], lap["answers"][0]["prompt"] / .06,
                                       delta=2500)
        same = self.command("compare.py", "ok", "ok")
        self.assertEqual(same.returncode, 0, same.stderr)
        self.assertNotIn("faster", same.stdout)

    def test_ended(self):
        """The first dice make a model end after 402 words, the second make it quote its text. Writers are asked again with others; beside a long read they may do both."""
        r = self.measure("ends", "--chats=2", "--feel=2", "--sizes=100")
        self.assertEqual(r.returncode, 0, r.stderr)
        data = json.loads((self.path / "ends").read_text())
        words = {}
        for lap in data["laps"]:
            words.setdefault(lap["name"], []).append([x["tokens"] for x in lap["answers"]])
        self.assertEqual(words, {"write prose 1000 0": [[500]] * 2, "write prose 1000 1": [[500]] * 2, "together 2": [[500, 500, 1, 1]] * 2,
                                 "first 2 100": [[8, 8]] * 2, "pause 2": [[402, 500, 8]] * 2})

    def test_only_who_ended_rolls_again(self):
        """Of four writers two get dice that are no good. These two roll again and the others keep theirs: sixteen chats that all have to roll well in one throw would never be done."""
        r = self.measure("ends", "--contexts=", "--chats=4")
        self.assertEqual(r.returncode, 0, r.stderr)
        throws = [sorted(self.door.dice[i:i + 4]) for i in range(0, len(self.door.dice), 4)]
        self.assertEqual(throws, [[1, 2, 3, 4], [3, 4, 5, 6]] * 2)

    def test_compare(self):
        for mode in ("", "fast"):
            result = self.measure(mode)
            self.assertEqual(result.returncode, 0, result.stderr)
        pair = self.command("compare.py", "ok", "fast")
        self.assertEqual(pair.returncode, 0, pair.stderr)
        self.assertIn("faster", pair.stdout)
        self.assertIn("slower", self.command("compare.py", "fast", "ok").stdout)
        self.assertNotEqual(self.command("compare.py", "fast", "missing").returncode, 0)

    def test_spoiled(self):
        for fault, reason in [("busy", "shared card"), ("short", "499"), ("done", "DONE"),
                              ("cache", "cached"), ("slow", "spread"), ("copy", "passage"),
                              ("copied", "copied")]:
            with self.subTest(fault=fault):
                r = self.measure(fault, "--quotes=1000")
                self.assertNotEqual(r.returncode, 0)
                self.assertIn("INCONCLUSIVE", r.stderr)
                self.assertIn(reason, r.stderr)
                self.assertEqual(r.stdout, "")

    def test_whoever_borrows_from_here_finds_it(self):
        """Scripts all over the tree take names from these modules, and most of them only run beside cards: a name that has gone would be noticed there."""
        has = {}
        for name in ("prompts", "stream", "workloads"):
            has[name] = set()
            for node in ast.parse((HERE / f"{name}.py").read_text()).body:
                if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                    has[name].add(node.name)
                elif isinstance(node, (ast.Import, ast.ImportFrom)):
                    has[name] |= {a.asname or a.name for a in node.names}
                elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                    has[name] |= {t.id for t in (node.targets if isinstance(node, ast.Assign) else [node.target]) if isinstance(t, ast.Name)}
        root = HERE.parents[1]
        borrowed = 0
        for part in ("crates", "kernels", "tools"):
            for file in (root / part).rglob("*.py"):
                text = file.read_text()
                if file.parent != HERE and '"bench"' not in text and "tools/bench" not in text:
                    continue  # tools/witness has a prompts.py of its own
                for node in ast.walk(ast.parse(text)):
                    if isinstance(node, ast.ImportFrom) and node.module in has:
                        for name in node.names:
                            borrowed += 1
                            self.assertIn(name.name, has[node.module], f"{file.relative_to(root)} takes it from {node.module}.py")
        self.assertGreater(borrowed, 10)


if __name__ == "__main__":
    unittest.main()
