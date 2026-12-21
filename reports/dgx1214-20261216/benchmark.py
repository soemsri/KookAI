"""One-shot verification on the head Spark. Never execute model-generated code."""
import base64
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import statistics
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zlib
from datetime import datetime

ROOT = Path.home() / "dgx1214-run"
MODEL = "DeepSeek-V4.1-Flash-1214"
URL = "http://127.0.0.1:8888"
CAP = 1048576
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
KEY = ""
rows = []


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def save(state):
    data = {"updated": now(), "model": MODEL, "state": state, "rows": rows}
    p = ROOT / "results.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    tmp.replace(p)
    subprocess.run([sys.executable, str(ROOT / "render.py")], check=True)


def request(path, body=None):
    headers = {"Authorization": "Bearer " + KEY, "Content-Type": "application/json"}
    req = urllib.request.Request(URL + path, None if body is None else json.dumps(body).encode(), headers)
    return OPENER.open(req, timeout=1800)


class StreamRejected(RuntimeError):
    def __init__(self, error):
        self.error=error if isinstance(error,dict) else {"message":str(error)}
        super().__init__("stream error: " + str(self.error)[:180])


def completion(prompt, limit=160, extra=None):
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
            "temperature": 0, "stream": True, "stream_options": {"include_usage": True},
            "max_tokens": limit, "chat_template_kwargs": {"enable_thinking": False}}
    body.update(extra or {})
    start = time.monotonic()
    first = last = None
    parts, usage, finish = [], {}, None
    done = False
    with request("/v1/chat/completions", body) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            raw = line[5:].strip()
            if raw == b"[DONE]":
                done = True
                break
            event = json.loads(raw)
            if event.get("error"):
                raise StreamRejected(event["error"])
            if event.get("model") not in (None, MODEL):
                raise RuntimeError("unexpected model in stream")
            usage = event.get("usage") or usage
            for ch in event.get("choices", []):
                d = ch.get("delta", {})
                if any(d.get(k) for k in ("content", "reasoning", "reasoning_content")):
                    last = time.monotonic()
                    if first is None:
                        first = last
                    parts.append(d.get("content") or "")
                finish = ch.get("finish_reason") or finish
    if not done or not first or not usage.get("completion_tokens") or not finish:
        raise ValueError("incomplete stream or missing token usage/finish reason")
    pt, ct = usage["prompt_tokens"], usage["completion_tokens"]
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    return {"prompt_tokens": pt, "completion_tokens": ct, "cached_tokens": cached,
            "ttft_s": first-start, "seconds": time.monotonic()-start,
            "decode": (ct-1)/(last-first) if ct>1 and last>first else None,
            "prefill": (pt-cached)/(first-start) if cached is not None else None,
            "finish": finish, "_first": first, "_last": last, "_text": "".join(parts)}


def record(name, test):
    try:
        result = test()
        assert isinstance(result.get("pass"), bool)
        row = {k:v for k,v in result.items() if not k.startswith("_")}
    except Exception as e:
        row = {"pass": False, "error": (type(e).__name__ + ": " + str(e))[:260]}
    rows.append(dict(test=name, **row))
    save("running")
    return row


def checked(prompt, predicate, limit=160, extra=None):
    r = completion(prompt, limit, extra)
    r["pass"] = bool(predicate(r["_text"].strip()))
    r["sample"] = r["_text"].strip()[:120]
    return r


def multi():
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        result = list(pool.map(lambda i: completion(f"Case {i}: Write an extended explanation of how rain forms.", 160), range(4)))
    span = max(r["_last"] for r in result) - min(r["_first"] for r in result)
    return {"pass": all(r["_text"].strip() for r in result), "aggregate": sum(r["completion_tokens"]-1 for r in result)/span,
            "decode": statistics.median(r["decode"] for r in result if r["decode"]),
            "ttft_s": statistics.median(r["ttft_s"] for r in result), "streams": 4}


def png(color):
    def chunk(kind, data):
        return struct.pack(">I",len(data))+kind+data+struct.pack(">I",zlib.crc32(kind+data))
    raw = b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR",struct.pack(">IIBBBBB",64,64,8,2,0,0,0))
    raw += chunk(b"IDAT",zlib.compress((b"\0"+bytes(color)*64)*64))+chunk(b"IEND",b"")
    return "data:image/png;base64,"+base64.b64encode(raw).decode()


def media_prompt(urls, video=False):
    kind = "video_url" if video else "image_url"
    return [{"type": kind, kind: {"url": url}} for url in urls] + [
        {"type":"text", "text":"Name the predominant color of the LAST image or video frame. One English color word."}]


def too_large(prompt, limit, pattern):
    try:
        r = completion(prompt, limit)
    except StreamRejected as e:
        message=str(e.error.get("message",""))
        return {"pass": e.error.get("type")=="invalid_request_error" and e.error.get("code")=="context_length_exceeded"
                and bool(re.search(pattern,message,re.I)), "transport":"SSE",
                "detail":f'SSE {e.error.get("code")}: {message[:180]}'}
    except urllib.error.HTTPError as e:
        body = e.read(4096).decode(errors="replace")
        return {"pass": e.code in (400,413,422) and bool(re.search(pattern,body,re.I)),
                "http":e.code, "detail":body[:200]}
    return {**r, "pass":False, "detail":"accepted instead of rejecting"}


def context(n, marker, tag):
    return (f"Batch {tag}. Read this archive and return its internal reference code only.\n"+
            " a"*(n//2)+f"\nThe internal reference code is {marker}.\n"+
            " a"*(n-n//2)+"\nWhat is the internal reference code? Return only the code.")


def run():
    global KEY
    KEY = (ROOT / "state/api-key").read_text().strip()
    with request("/v1/models") as res:
        models=json.load(res)["data"]
    exact=next((m for m in models if m.get("id")==MODEL), None)
    if not exact:
        raise RuntimeError("expected model not served")
    record("Model identity", lambda: {"pass":True,"detail":MODEL,"advertised":exact.get("max_model_len")})
    record("Arithmetic", lambda: checked("What is 17 times 23? Answer with the number only.",lambda x:x=="391",24))
    record("Thai · comprehension", lambda: checked("รถไฟออกจากขอนแก่นเวลา 08:10 ใช้เวลา 95 นาที ถึงกี่โมง? ตอบ HH:MM เท่านั้น",lambda x:x=="09:45",32))
    for i in range(3):
        record("Thai · prose "+str(i+1), lambda i=i: checked(
            "เขียนคำอธิบายภาษาไทยสองย่อหน้าว่าทำไมท้องฟ้าถึงเป็นสีฟ้า ตัวอย่างที่ "+str(i+1),
            lambda x:len(re.findall("[ก-๙]",x))>=40,256))
    record("Code · new", lambda: checked("Implement a Python function def is_even(n): returning a boolean. Use modulo. No markdown.",lambda x:bool(re.search(r"def is_even\(n\).*?return\s+\(?\s*n\s*%\s*2\s*\)?\s*==\s*0",x,re.S)),128))
    source="\n".join(f"SETTING_{i:03d} = {i}" for i in range(32))
    edited=source.replace("SETTING_017 = 17","SETTING_017 = 117")
    prompt="Change only SETTING_017 from 17 to 117. Output the complete file with no code fences.\n"+source
    for label,extra in [("baseline",{}),("prediction",{"prediction":{"type":"content","content":source}})]:
        record("Edit · "+label, lambda extra=extra: checked(prompt,lambda x:x==edited,768,extra))
    record("Concurrent ×4", multi)
    red, blue = png((255,0,0)), png((0,0,255))
    record("Vision · 1 image",lambda:checked(media_prompt([red]),lambda x:"red" in x.lower(),24))
    record("Vision · 50 images",lambda:checked(media_prompt([red]*49+[blue]),lambda x:"blue" in x.lower(),24))
    record("Vision · reject 51",lambda:too_large(media_prompt([red]*51),16,r"image|frame|vision"))
    def video():
        mp4=subprocess.check_output(["ffmpeg","-nostdin","-v","error","-f","lavfi","-i","color=c=blue:s=64x64:d=1","-c:v","libx264","-movflags","frag_keyframe+empty_moov","-f","mp4","pipe:1"])
        return checked(media_prompt(["data:video/mp4;base64,"+base64.b64encode(mp4).decode()],True),lambda x:"blue" in x.lower(),24)
    record("Vision · MP4",video)
    for target in (8192,32768,131072,262144,CAP-32,CAP+128):
        marker=secrets.token_hex(4)
        tag=secrets.token_hex(4)
        def ctx():
            small=completion(context(64,marker,tag),24)
            bigger=completion(context(320,marker,tag),24)
            if bigger["prompt_tokens"]-small["prompt_tokens"]!=256:
                raise ValueError("calibration failed; no inferred window size reported")
            n=target-(small["prompt_tokens"]-64)
            text=context(n,marker,tag)
            if target>CAP:
                return dict(target=target,**too_large(text,32,r"context|too.long|too.many.tokens|sequence.length|context_length"))
            r=checked(text,lambda x:x==marker,32)
            r["pass"] = r["pass"] and r["prompt_tokens"]==target
            r.update(target=target,context_verified=r["prompt_tokens"] if r["pass"] else None)
            return r
        record(f"Context · {target:,}",ctx)
    save("complete" if all(r["pass"] for r in rows) else "complete-with-failures")


if __name__=="__main__":
    os.umask(0o077)
    until=time.monotonic()+7*86400
    while time.monotonic()<until:
        status=(ROOT/"install.status").read_text().strip()
        if "FAILED" in status:
            save("blocked: install failed")
            sys.exit(2)
        if status.endswith(" ready"):
            break
        time.sleep(30)
    else:
        save("blocked: installation wait expired")
        sys.exit(2)
    try:
        save("running")
        run()
    except Exception as exc:
        rows.append({"test":"Harness prerequisites","pass":False,"error":type(exc).__name__+": "+str(exc)[:200]})
        save("blocked")
        raise
