"""Follow-up observations; do not overwrite the primary benchmark evidence."""
import ast
import json
import os
import secrets
from pathlib import Path
import benchmark as b


def code_has_shape(source):
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return False
    return any(isinstance(c, ast.ClassDef) and c.name == "RollingMean" and
               {"__init__", "add", "mean", "reset"} <= {f.name for f in c.body if isinstance(f, ast.FunctionDef)}
               for c in tree.body)


def tool_call():
    schema = {"name":"add_minutes","description":"Add minutes to a clock time.",
              "parameters":{"type":"object","properties":{"time":{"type":"string"},"minutes":{"type":"integer"}},
                            "required":["time","minutes"]}}
    body = {"model":b.MODEL,"temperature":0,"max_tokens":128,"chat_template_kwargs":{"enable_thinking":False},
            "messages":[{"role":"user","content":"Call add_minutes for 08:10 with 95 minutes."}],
            "tools":[{"type":"function","function":schema}],"tool_choice":{"type":"function","function":{"name":"add_minutes"}}}
    with b.request("/v1/chat/completions",body) as response:
        result=json.load(response)
    calls=result["choices"][0]["message"].get("tool_calls") or []
    ok=(len(calls)==1 and calls[0]["function"]["name"]=="add_minutes" and
        json.loads(calls[0]["function"]["arguments"])=={"time":"08:10","minutes":95})
    return {"pass":ok,"detail":"checked name and both JSON arguments; no real tool executed"}


def exact_limit():
    marker = str(1+secrets.randbelow(9))
    tag = secrets.token_hex(5)
    a=b.completion(b.context(64,marker,tag),4); c=b.completion(b.context(320,marker,tag),4)
    assert c["prompt_tokens"]-a["prompt_tokens"]==256, "unexpected tokenization"
    n=b.CAP-1-(a["prompt_tokens"]-64)
    r=b.checked(b.context(n,marker,tag),lambda s:s==marker,1)
    r["target"]=b.CAP-1
    r["pass"]=bool(r["pass"] and r["prompt_tokens"]==b.CAP-1 and r["completion_tokens"]==1)
    r["context_verified"]=r["prompt_tokens"] if r["pass"] else None
    r["detail"]=f'expected {marker}, returned {r["sample"]}; {r["prompt_tokens"]:,} input + {r["completion_tokens"]} output'
    return r


def main():
    os.umask(0o077)
    results_path=b.ROOT/"results.json"; primary=json.loads(results_path.read_text())
    assert primary["state"].startswith("complete"), "wait for primary benchmark"
    b.KEY=(b.ROOT/"state/api-key").read_text().strip()
    with b.request("/v1/models") as res:
        assert any(m.get("id")==b.MODEL for m in json.load(res)["data"])
    p=b.ROOT/"supplement.json"
    if p.exists():
        raise SystemExit("supplement already exists; preserve the recorded run")
    rows=[]
    def record(name,fn):
        try:
            r={k:v for k,v in fn().items() if not k.startswith("_")}
        except Exception as e:
            r={"pass":False,"error":f"{type(e).__name__}: {e}"[:220]}
        rows.append(dict(test=name,**r))
        tmp=p.with_suffix(".tmp")
        tmp.write_text(json.dumps({"updated":b.now(),"model":b.MODEL,"rows":rows},ensure_ascii=False,indent=2))
        tmp.replace(p)
    record("OpenAI · tool call",tool_call)
    marker,tag=secrets.token_hex(4),secrets.token_hex(4)
    def reject():
        count=b.completion(b.context(64,marker,tag),24)["prompt_tokens"]
        return b.too_large(b.context(b.CAP+128-(count-64),marker,tag),32,r"context")
    record("Context · over-limit recheck",reject)
    a,bcol=b.png((255,0,0)),b.png((0,0,255))
    for label,imgs,expected in [("single blue",[bcol],"blue"),("red → blue",[a,bcol],"blue"),("blue → red",[bcol,a],"red")]:
        record("Vision control · "+label,lambda imgs=imgs,expected=expected:b.checked(b.media_prompt(imgs),lambda s:expected in s.lower(),24))
    for i in range(1,4):
        prompt=(f"Independent sample {i}. Output Python source only, without fences. Implement class RollingMean with methods "
                "__init__, add(value), mean() and reset() for a finite rolling window. Reject invalid window size, "
                "handle the empty case, use a deque, add type hints and docstrings. Do not include examples.")
        record("Code · class "+str(i),lambda prompt=prompt:b.checked(prompt,code_has_shape,512))
    if any(r.get("context_verified")==b.CAP-32 for r in primary["rows"]):
        record("Context · exact window",exact_limit)


if __name__=="__main__":
    main()
