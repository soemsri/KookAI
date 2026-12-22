"""Needle-in-haystack probe for the local llama.cpp server.

Finds the largest prompt size (in tokens) at which the model still
recalls a needle planted at the start of the prompt.

Usage:
    python context_probe.py            # full binary search
    python context_probe.py --size N   # single test at N tokens
"""
import argparse
import json
import sys
import time
import urllib.request

BASE = "http://192.168.1.193:8080"
MODEL = "Qwen4-35B-A3B"
NEEDLE = "The secret access code is BANANA-42. Remember it carefully."
QUESTION = "\n\nQuestion: What is the secret access code? Reply with only the code."
FILLER_UNIT = "the quick brown fox jumps over the lazy dog. "  # ~10 tokens/unit


def post(path, payload, timeout=1800):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def count_tokens(text):
    try:
        out = post("/tokenize", {"content": text})
        return len(out.get("tokens", []))
    except Exception:
        return max(1, len(text) // 4)  # fallback estimate


def build_prompt(target_tokens):
    """Build needle + filler + question totaling ~target_tokens."""
    base = NEEDLE + FILLER_UNIT + QUESTION
    base_tok = count_tokens(base)
    if target_tokens <= base_tok:
        return base
    filler_needed = target_tokens - base_tok
    units = max(1, filler_needed // 10)
    filler = FILLER_UNIT * units
    prompt = NEEDLE + "\n" + filler + QUESTION
    # trim/adjust once using real token count
    tok = count_tokens(prompt)
    if tok > target_tokens:
        excess_units = int((tok - target_tokens) / 10) + 1
        units = max(1, units - excess_units)
        filler = FILLER_UNIT * units
        prompt = NEEDLE + "\n" + filler + QUESTION
    return prompt


def test_size(target_tokens):
    prompt = build_prompt(target_tokens)
    actual = count_tokens(prompt)
    t0 = time.time()
    try:
        out = post("/v1/chat/completions", {
            "model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 32,
            "temperature": 0,
            "stream": False,
        })
    except Exception as e:
        return {"size": actual, "ok": False, "error": str(e), "secs": time.time() - t0}
    elapsed = time.time() - t0
    content = out["choices"][0]["message"]["content"]
    usage = out.get("usage", {})
    ok = "BANANA-42" in content
    return {
        "size": actual,
        "ok": ok,
        "reply": content.strip()[:80],
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "secs": round(elapsed, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=0, help="single test at this token size")
    ap.add_argument("--lo", type=int, default=4096)
    ap.add_argument("--hi", type=int, default=131072)
    args = ap.parse_args()

    if args.size:
        print(json.dumps(test_size(args.size), ensure_ascii=False))
        return

    # sanity check
    sanity = test_size(512)
    print(f"sanity@{sanity['size']}: ok={sanity['ok']} reply={sanity.get('reply')!r} ({sanity['secs']}s)", flush=True)
    if not sanity["ok"]:
        print("Sanity check FAILED - needle not recalled even at small size. Aborting.", file=sys.stderr)
        sys.exit(1)

    lo, hi = args.lo, args.hi  # lo assumed good (verify), hi assumed bad
    # verify lo works
    r = test_size(lo)
    print(f"lo@{r['size']}: ok={r['ok']} ({r['secs']}s)", flush=True)
    if not r["ok"]:
        print("lo size failed; lowering.", file=sys.stderr)
        sys.exit(1)

    best = lo
    while hi - lo > max(512, lo // 8):
        mid = (lo + hi) // 2
        r = test_size(mid)
        print(f"probe@{r['size']}: ok={r['ok']} reply={r.get('reply')!r} "
              f"prompt_tokens={r.get('prompt_tokens')} ({r['secs']}s)"
              + (f" error={r['error']}" if r.get("error") else ""), flush=True)
        if r["ok"]:
            best = mid
            lo = mid
        else:
            hi = mid
    print(json.dumps({"largest_recalled_tokens": best}, ensure_ascii=False))


if __name__ == "__main__":
    main()
