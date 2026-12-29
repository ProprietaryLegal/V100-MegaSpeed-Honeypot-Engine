# SPDX-License-Identifier: Apache-2.0
"""Exercise the same executable and HTTP surface for the cut and full packs."""
import argparse
import concurrent.futures
import http.client
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

# Independent FP32 reference.py generation, 28 Dec 2026, preview 001e8a39.
PROMPT=[2599,9056,1398,10188,1460]
ANSWER=[13125,1046,1879,9056,1398,26048,1460,19639,1046,1879,9056,1398,36096,1460,32709,1046,
        1879,9056,1398,48179,1460,22484,1046,1879,9056,1398,1327,10836,33061,1460,19585,1046]


def verify(words, expected):
    if words!=expected:
        i=next((i for i,(x,y) in enumerate(zip(words,expected)) if x!=y),min(len(words),len(expected)))
        raise AssertionError(f"word {i+1}: got {words[i:i+1]}, expected {expected[i:i+1]}")


def greedy(program,options,cut):
    # First seven positions and the shared head. head.py uses the HF hidden rows.
    target=[116232] if cut else ANSWER
    question=dict(name="France",prompt=PROMPT,most=len(target),ends=[])
    result=subprocess.run([program,"words",*options],input=json.dumps(question)+"\n",text=True,stdout=subprocess.PIPE,check=True)
    answer=json.loads(result.stdout)
    assert answer["end"]=="length" and answer["name"]=="France",answer
    verify(answer["words"],target)
    print("Greedy reference exact",answer,flush=True)


def chat(port,prompt,cut,gate):
    body=dict(prompt,model="nano",max_tokens=8 if cut else 64,temperature=0,
              stream=True,return_token_ids=True,stream_options={"include_usage":True})
    conn=http.client.HTTPConnection("127.0.0.1",port)
    times=[]
    finish=used=prompt_ids=None
    try:
        gate.wait()
        start=time.monotonic()
        conn.request("POST","/v1/chat/completions",json.dumps(body),headers())
        response=conn.getresponse()
        if response.status!=200: raise AssertionError((response.status,response.read()))
        for line in response:
            if not line.startswith(b"data:"): continue
            data=line[5:].strip()
            if data==b"[DONE]":
                # Consume the terminal chunk before closing the connection.
                assert not response.read().strip()
                break
            event=json.loads(data)
            if "error" in event: raise RuntimeError(event["error"])
            if event.get("usage"): used=event["usage"]
            if event.get("prompt_token_ids"): prompt_ids=event["prompt_token_ids"]
            for part in event["choices"]:
                times.extend([time.monotonic()]*len(part["token_ids"]))
                if part["finish_reason"]: finish=part["finish_reason"]
        else:
            raise ValueError("chat stream closed before DONE")
    finally:
        conn.close()
    assert finish in ("stop","length") and used and times and prompt_ids
    assert used["completion_tokens"]==len(times) and used["prompt_tokens"]==len(prompt_ids)
    if not cut: assert len(prompt_ids)==8000
    return len(times),times[0]-start,times[-1]-times[0]


def headers():
    fields={"Content-Type":"application/json"}
    if "HONEYPOT_API_KEY" in os.environ:
        fields["Authorization"]="Bearer "+os.environ["HONEYPOT_API_KEY"]
    return fields


def http_test(program,options,port,cut):
    def request(path,body=None,status=200):
        conn=http.client.HTTPConnection("127.0.0.1",port)
        try:
            if body is None:
                conn.request("GET",path)
            else:
                conn.request("POST",path,json.dumps(dict(model="nano",**body)),headers())
            response=conn.getresponse()
            data=json.loads(response.read())
            if response.status!=status: raise AssertionError((path,response.status,data))
            return data
        finally:
            conn.close()
    def relay(pipe):
        for line in pipe:
            print(line.rstrip(),file=sys.stderr,flush=True)
    args=[program,"serve",*options,"--port",str(port),"--host","127.0.0.1"]
    with subprocess.Popen(args,stderr=subprocess.PIPE,text=True) as server:
        assert server.stderr
        try:
            for line in server.stderr:
                print(line.rstrip(),file=sys.stderr,flush=True)
                if f"answers on http://127.0.0.1:{port}" in line: break
            else:
                raise RuntimeError(f"server stopped before listening ({server.wait()})")
            drain=threading.Thread(target=relay,args=(server.stderr,))
            drain.start()
            assert request("/health")["status"]=="ok"
            assert request("/tokenize",dict(prompt="The capital of France is"))["tokens"]==PROMPT
            def message(text):
                return dict(messages=[dict(role="user",content=text)],chat_template_kwargs={"enable_thinking":False})
            base=message("The capital of France is")
            assert request("/tokenize",base)["tokens"]==[1,3,*PROMPT,4]
            request("/v1/chat/completions",dict(base,temperature=-1,max_tokens=1),400)
            request("/v1/chat/completions",dict(base,temperature=1,seed=7,max_tokens=1))
            if not cut:
                from sample import exercise
                exercise(port)
            countries=("France","Italy","Germany","Spain","Portugal","Sweden","Denmark","Austria")
            for count in (1,4,8):
                gate=threading.Barrier(count)
                prompts=[]
                for i in range(count):
                    # Different leading words prevent a shared prompt from hiding read costs.
                    question=f"Name the capital of {countries[i]}. Explain its history in detail."
                    if not cut or count==1:
                        heading=f"Review {count}.{i+1}. Explain how Python parses a command line.\n"
                        source=Path(argparse.__file__).read_text(encoding="utf8")
                        ids=request("/tokenize",dict(prompt=heading+source))["tokens"][:7997]
                        passage=request("/detokenize",dict(tokens=ids))["prompt"]
                        assert request("/tokenize",message(passage))["tokens"]==[1,3,*ids,4] and len(ids)==7997
                        if not cut: question=passage
                    prompts.append(message(question))
                with concurrent.futures.ThreadPoolExecutor(count) as pool:
                    start=time.monotonic()
                    answers=list(pool.map(lambda p:chat(port,p,cut,gate),prompts))
                    seconds=time.monotonic()-start
                tokens=sum(n for n,_,_ in answers)
                print(f"HTTP {count} chats, {tokens} output tokens, {tokens/seconds:.2f} tokens/s including prompt",flush=True)
                print(f"First token (s) {[round(t,4) for _,t,_ in answers]}",flush=True)
                if all(duration>0 for _,_,duration in answers):
                    rates=[(n-1)/duration for n,_,duration in answers]
                    print(f"After first token, sum of rates {sum(rates):.2f}, slowest {min(rates):.2f} tokens/s",flush=True)
                else:
                    print("INCONCLUSIVE decode rate, fewer than two deliveries in a chat",flush=True)
        finally:
            if server.poll() is None:
                server.terminate()
            code=server.wait()
            if code and sys.exc_info()[0] is None:
                raise subprocess.CalledProcessError(code,args)


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--cut",action="store_true")
    cli.add_argument("program",type=Path)
    cli.add_argument("port",type=int)
    cli.add_argument("pack",type=Path)
    cli.add_argument("options",nargs=argparse.REMAINDER)
    a=cli.parse_args()
    assert 0<a.port<65536
    with (a.pack/"rank0.hpk").open("rb") as f:
        prefix=f.read(24)
        assert prefix[:8]==b"HONEYPK\0"
        head=json.loads(f.read(int.from_bytes(prefix[12:16],"little")))
    assert head["family"]=="mistral5"
    assert head["cards"]==a.options.count("--card")== (2 if a.cut else 4)
    assert head["sizes"].get("test_layers")== (7 if a.cut else None)
    common=[a.pack,*a.options,"--name","nano","--chats","8","--drafts","3",
            "--pass","128" if a.cut else "1024","--longest","1024" if a.cut else "8192"]
    subprocess.run([a.program,"check",*common],check=True)
    greedy(a.program,common,a.cut)
    subprocess.run([a.program,"time",*common,"--behind","16" if a.cut else "1000"],check=True)
    http_test(a.program,common,a.port,a.cut)


if __name__=="__main__":
    main()
