# SPDX-License-Identifier: Apache-2.0
"""Serve the 12-layer pack from a directory with the program `honeypot` and its kernels.
Usage: python3 host_http.py PACK CARD. CARD is the PCI bus ID of a free GPU."""
import http.client
import json
import pathlib
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time

pack, card = sys.argv[1:]
text = (pathlib.Path(__file__).resolve().parents[3] / "docs/v100/README.md").read_text()
question = json.dumps({"model": "muse-cut12", "messages": [{"role":"user", "content":text[:4000]}],
                       "max_tokens":1, "temperature":0})

def answer(folder, host_room, copies=None, kernels='kernels'):
    free = int(subprocess.check_output(["nvidia-smi","-i",card,"--query-gpu=memory.free","--format=csv,noheader,nounits"]))
    assert free >= 6400, free
    with socket.socket() as s:
        s.bind(("127.0.0.1",0))
        port = s.getsockname()[1]
    serve = ["./honeypot","serve",pack,"--card",card,"--pass","512","--longest","8192",
             "--windows","1","--chats","1","--port",str(port),"--room","5595000000",
             "--store",folder,"--host-room",str(host_room),"--kernels",str(kernels)]
    if copies is False:
        serve += ["--drafts", "0"]
    with subprocess.Popen(serve,stderr=subprocess.PIPE,text=True) as job:
        try:
            for line in job.stderr:
                print(line.rstrip(),flush=True)
                if "answers on http" in line:
                    break
            else:
                raise RuntimeError("server exited before readiness")
            while True:
                health = http.client.HTTPConnection("127.0.0.1",port)
                health.request("GET","/health")
                result=health.getresponse()
                state=result.read()
                health.close()
                if result.status==200:
                    break
                assert b"starting" in state, state
                time.sleep(0.01)
            def post(path, body):
                conn = http.client.HTTPConnection("127.0.0.1",port)
                conn.request("POST",path,body,{"Content-Type":"application/json"})
                reply=conn.getresponse()
                data=json.loads(reply.read())
                conn.close()
                assert reply.status==200, data
                return data
            if copies is None:
                data = post("/v1/chat/completions",question)
            else:
                # Force the target continuation so the cut model exercises two groups.
                prompt = " the"*128
                ids = post("/tokenize",json.dumps({"prompt":prompt}))["tokens"]
                assert len(set(ids[-100:])) == 1
                start = time.monotonic()
                data = post("/v1/completions",json.dumps({"model":"muse-cut12","prompt":prompt,
                            "logit_bias":{str(ids[-1]):100},"max_tokens":128,"temperature":0}))
                print("forced repeat words/s",128/(time.monotonic()-start),flush=True)
        finally:
            if job.poll() is None:
                job.terminate()
            log = job.stderr.read()
            print(log,flush=True)
            assert job.wait()==0
    if copies is not None:
        wide = int(re.search(r"(\d+) wide writes",log)[1])
        assert (wide > 0) == copies
        assert data["choices"][0]["text"] == prompt
        return
    used=data["usage"]
    print(used,flush=True)
    return data["choices"][0]["message"],used["prompt_tokens"],used["prompt_tokens_details"]["cached_tokens"]

with tempfile.TemporaryDirectory(dir=".") as folder:
    a,n,c=answer(folder,500000000)
    assert c==0 and n>512
    b,m,c=answer(folder,500000000)
    assert a==b and n==m and c==n-1
    b,m,c=answer(folder,400000000)
    assert a==b and n==m and c==0
    with tempfile.TemporaryDirectory(dir=".") as private:
        libs = pathlib.Path(private)
        for source in pathlib.Path("kernels").glob("*.so"):
            shutil.copyfile(source, libs / source.name)
        # An ELF trailer changes the bytes without changing the computation.
        with next(libs.glob("*.so")).open("ab") as f:
            f.write(b"\0")
        b,m,c=answer(folder,400000000,kernels=libs)
        assert a==b and n==m and c==0
    print("HTTP termination, restart, changed layout and kernel verified")
    for enabled in [False, True]:
        with tempfile.TemporaryDirectory(dir=".") as cold:
            answer(cold,500000000,copies=enabled)
