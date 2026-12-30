# SPDX-License-Identifier: Apache-2.0
"""The measure is measured: against a server that pauses for a known time, a program that says itself how long it ran and when it called, and timelines written by hand."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import outside
import rounds
import timeline
from callers import Ask, Broken, Crowd, Rest
from driver import Moment, Watcher

FIRST, NEXT = .06, .03  # what the pretended server waits before its first word and between two


class Door(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):
        pass

    def chunk(self, data: bytes) -> None:
        self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))

    def do_POST(self):
        asked = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.send_response(200)
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        try:
            for k in range(asked["max_tokens"]):
                time.sleep(NEXT if k else FIRST)
                event = b"data: " + json.dumps({"choices": [{"delta": {"content": f"w{k} "}}]}).encode() + b"\n\n"
                self.chunk(event[:9])  # an event may come in two chunks
                self.chunk(event[9:])
            if asked.get("breaks"):
                return self.wfile.write(b"0")
            self.chunk(b"data: " + json.dumps({"choices": [{"finish_reason": "length"}], "usage": {"completion_tokens": asked["max_tokens"]}}).encode() + b"\n\n")
            self.chunk(b"data: [DONE]\n\n")
            self.wfile.write(b"0\r\n\r\n")
        except BrokenPipeError:
            self.server.left += 1


class TimingServer(ThreadingHTTPServer):
    # All eight callers can connect before the server thread first runs.
    # The default queue of five can drop a connection and delay the whole crowd.
    request_queue_size = 8


class Callers(unittest.TestCase):
    def setUp(self):
        self.server = TimingServer(("127.0.0.1", 0), Door)
        self.server.left = 0
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.answers = []

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def run_(self, *asks):
        def person(ask):
            self.answers.append((yield ask))
        Crowd(self.server.server_port).run([person(ask) for ask in asks])

    def test_words_and_pauses_are_those_of_the_server(self):
        self.run_(*[Ask({"max_tokens": 5}, keeps=True) for _ in range(8)])
        self.assertEqual(len(self.answers), 8)
        for a in self.answers:
            self.assertEqual((a.text, a.words, a.pieces, a.finish, a.left), ("w0 w1 w2 w3 w4 ", 5, 5, "length", False))
            self.assertTrue(FIRST <= a.first < FIRST + .02, a.first)
            self.assertTrue(all(NEXT - .01 < p < NEXT + .02 for p in a.pauses()), a.pauses())

    def test_who_leaves_and_who_is_deaf(self):
        self.run_(Ask({"max_tokens": 50}, leaves_after=2), Ask({"max_tokens": 8}, deaf=.5))
        left, deaf = self.answers
        self.assertTrue(left.left and left.pieces == 2)
        self.assertEqual(deaf.words, 8)
        self.assertGreaterEqual(max(deaf.pauses()), .5)  # the words waited for the caller
        time.sleep(.2)
        self.assertEqual(self.server.left, 1)

    def test_an_answer_that_breaks_off_is_no_answer(self):
        with self.assertRaises(Broken):
            self.run_(Ask({"max_tokens": 2, "breaks": True}))

    def test_a_person_rests(self):
        times = []

        def person():
            times.append(time.perf_counter())
            yield Rest(.1)
            times.append(time.perf_counter())
        Crowd(self.server.server_port).run([person()])
        self.assertTrue(.1 <= times[1] - times[0] < .13)


class Outside(unittest.TestCase):
    def test_processor_time_is_what_the_program_says_itself(self):
        source = ("import threading,time,sys\n"
                  "def burn():\n while time.thread_time() < .4: pass\n"
                  "print('ready', flush=True); sys.stdin.readline()\n"
                  "t = threading.Thread(target=burn, name='burner'); t.start(); t.join()\n"  # this thread is gone when somebody looks
                  "print(time.process_time(), flush=True); sys.stdin.readline()\n")
        with subprocess.Popen([sys.executable, "-c", source], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as p:
            p.stdout.readline()
            before = outside.look(p.pid)
            p.stdin.write("\n")
            p.stdin.flush()
            itself = float(p.stdout.readline())
            use = outside.between(before, outside.look(p.pid))
            self.assertTrue(.4 - .03 <= use.ran <= itself + .03, (use.ran, itself))
            before = outside.look(p.pid)
            time.sleep(.5)
            self.assertLess(outside.between(before, outside.look(p.pid)).ran, .02)
            self.assertTrue(1 < outside.memory(p.pid)["VmRSS"] < 100)
            p.stdin.write("\n")

    def test_the_process_at_a_port(self):
        with ThreadingHTTPServer(("127.0.0.1", 0), Door) as server:
            self.assertEqual(outside.listener(server.server_port), os.getpid())
        with self.assertRaises(LookupError):
            outside.listener(1)


class Timeline(unittest.TestCase):
    # card 0: 10000-20000, a long copy beside it to 25000, a letter of 1500 while it waits, then 525000-600000; card 1 works from 9000 to 500900 and has more in line at once
    LINES = "0 round 10000 20000\n0 copy 15000 25000\n0 copy 30000 31500\n0 round 525000 600000\n1 launch 9000 500900\n1 round 501500 600000\n1 fi"

    def work(self, text):
        with tempfile.NamedTemporaryFile("w") as file:
            file.write(text)
            file.flush()
            return timeline.read(Path(file.name), 10_000, 600_000)

    def test_gaps(self):
        work = self.work(self.LINES)
        self.assertEqual(work, {0: [(10_000, 25_000), (525_000, 600_000)], 1: [(10_000, 600_000)]})
        idle = timeline.idle(0, work[0], 10_000, 600_000)
        self.assertAlmostEqual(idle.share, 500_000 / 590_000)
        self.assertEqual(idle.above(100), [500.0])
        self.assertEqual([timeline.around(work[0], at) for at in (500, 15_000, 26_000, 700_000)], [None, 0, 500_000, None])
        self.assertEqual(rounds.still(work, [26_000]), [500.0])
        self.assertEqual(rounds.still({1: work[1]}, [26_000]), [0.0])  # nobody waited: it had more in line

    def test_lost_lines_are_a_fault(self):
        with self.assertRaises(ValueError):
            self.work(self.LINES + "\nlost 3\n")

    def test_turns(self):
        m = [Moment(what, thread, at, "") for what, thread, at in
             [("go", 1, 5), ("seen", 1, 10), ("seen", 2, 12), ("put", 1, 15), ("put", 2, 16), ("go", 1, 20), ("go", 2, 27), ("seen", 2, 50), ("seen", 1, 51), ("go", 2, 58), ("go", 1, 61), ("seen", 1, 90)]]
        self.assertEqual(rounds.turns(m, (0, 100)), [rounds.Turn(10, 15, 20, 27), rounds.Turn(50, 58, 58, 61)])


DRIVER = """
#include <unistd.h>
int cuGraphLaunch(void) { return 0; }
int cuMemcpyAsync(void) { usleep(300); return 0; }
int cuStreamSynchronize(void) { usleep(3000); return 0; }
"""
# It hears a question, works on ten rounds of a pretended card, and says when it did what.
PROGRAM = """
#include <stdio.h>
#include <time.h>
#include <unistd.h>
int cuGraphLaunch(void), cuMemcpyAsync(void), cuStreamSynchronize(void);
static long long now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1000000000ll + t.tv_nsec; }
int main(void) {
  char room[100]; long long at[10][3];
  puts("ready"); fflush(stdout);
  if (read(0, room, 100) != 100) return 1;
  long long heard = now();
  for (int k = 0; k < 10; k++) {
    cuStreamSynchronize(); at[k][0] = now();
    usleep(200); at[k][1] = now(); cuMemcpyAsync();
    usleep(100); at[k][2] = now(); cuGraphLaunch();
  }
  printf("%lld", heard);
  for (int k = 0; k < 10; k++) printf(" %lld %lld %lld", at[k][0], at[k][1], at[k][2]);
  putchar('\\n'); fflush(stdout);
  return read(0, room, 100) != 0;
}
"""


@unittest.skipUnless(shutil.which("bpftrace") and shutil.which("cc") and (os.geteuid() == 0 or subprocess.run(["sudo", "-n", "true"], stderr=subprocess.DEVNULL).returncode == 0),
                     "INCONCLUSIVE: the driver's calls can be watched only as root, with bpftrace and cc")
class Driver(unittest.TestCase):
    def test_moments_are_those_of_the_program(self):
        with tempfile.TemporaryDirectory() as name:
            room = Path(name)
            (room / "driver.c").write_text(DRIVER)
            (room / "program.c").write_text(PROGRAM)
            subprocess.run(["cc", "-shared", "-fPIC", "-Wl,-soname,libcuda.so.1", "driver.c", "-o", "libcuda.so.1"], cwd=room, check=True)
            subprocess.run(["cc", "program.c", "-o", "program", "./libcuda.so.1", f"-Wl,-rpath,{room}"], cwd=room, check=True)
            with subprocess.Popen([room / "program"], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as p:
                p.stdout.readline()
                with Watcher(p.pid) as watched:
                    p.stdin.write(bytes(100))
                    p.stdin.flush()
                    heard, *at = map(int, p.stdout.readline().split())
                    time.sleep(.1)
                p.stdin.close()
            seen, puts, goes = at[0::3], at[1::3], at[2::3]
            of = lambda what: [m.at for m in watched.moments if m.what == what]
            for what, true in (("heard", [heard]), ("seen", seen), ("put", puts), ("go", goes)):
                self.assertEqual(len(of(what)), len(true), what)
                for found, itself in zip(of(what), true):
                    self.assertLess(abs(found - itself), 60_000, what)  # nanoseconds: a probe costs a few microseconds itself
            self.assertEqual({call: n for (_, call), n in watched.calls.items()}, {"cuGraphLaunch": 10, "cuMemcpyAsync": 10})
            self.assertTrue(10 * 300_000 <= sum(watched.inside.values()) < 10 * 500_000)
            found = rounds.turns(watched.moments, (seen[0] - 100_000, goes[-1] + 100_000))
            self.assertEqual(len(found), 9)  # the last round has no end


if __name__ == "__main__":
    unittest.main()
