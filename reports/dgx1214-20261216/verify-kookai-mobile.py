"""Live verification of the KookAI mobile request path for DeepSeek-V4.1-Flash-1214.

Run on the KookAI host after restarting the server with KOOKAI_DGX1214_ENABLED=1.
Uses the same HTTP entry points the mobile app uses:
  GET  /api/models?include_local=true
  POST /api/chat-tasks  ->  GET /api/chat-tasks/{id}
  POST /api/upload-media  (for the vision case)
Also checks the legacy /api/models response and a Qwen4 regression case.
No prompt is sent to any cloud provider; nothing here touches the DGX API directly.
"""
import json
import os
import random
import secrets
import struct
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib

BASE = "http://127.0.0.1:8080"
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
REPO = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_ROOT = os.path.abspath(os.path.join(REPO, "..", ".."))
DGX_MODEL_ID = os.environ.get("KOOKAI_DGX1214_MODEL", "DeepSeek-V4.1-Flash-1214-Uncensored")
DGX_LABEL = f"{DGX_MODEL_ID} (Local)"
QWEN_LABEL_FRAGMENT = "Qwen4"
MARKER = os.path.join(WORKSPACE_ROOT, "dgx-e2e-marker.txt")
FAILURES = []


def check(cond, label, detail=""):
    print(("PASS " if cond else "FAIL ") + label + ((" | " + detail) if detail else ""))
    if not cond:
        FAILURES.append(label)


def request(method, path, body=None, raw=None, content_type="application/json", timeout=60):
    data = raw
    if body is not None:
        data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(BASE + path, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", content_type)
    req.add_header("Bypass-Tunnel-Reminder", "true")
    with OPENER.open(req, timeout=timeout) as resp:
        payload = resp.read()
        return resp.status, json.loads(payload) if payload else {}


def png_rgb(color):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    raw = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 96, 96, 8, 2, 0, 0, 0))
    raw += chunk(b"IDAT", zlib.compress((b"\0" + bytes(color) * 96) * 96)) + chunk(b"IEND", b"")
    return raw


def local_models():
    _, payload = request("GET", "/api/models?include_local=true")
    return [m for m in payload.get("models", []) if m.get("provider") == "local"], payload


def wait_for_model(label, timeout=45):
    deadline = time.time() + timeout
    last = []
    while time.time() < deadline:
        models, _ = local_models()
        last = [(m.get("label"), m.get("id")) for m in models]
        for m in models:
            if m.get("label") == label:
                return m
        time.sleep(2)
    raise AssertionError(f"model {label!r} never appeared in /api/models?include_local=true; saw {last}")


def poll_task(task_id, timeout=360, quiet=False):
    started = time.time()
    events_seen = []
    while time.time() - started < timeout:
        _, task = request("GET", f"/api/chat-tasks/{task_id}")
        events = task.get("events") or []
        for ev in events:
            msg = str(ev.get("message") or "")
            if msg and msg not in events_seen:
                events_seen.append(msg)
        status = task.get("status")
        if status not in ("running", "queued"):
            if not quiet:
                print(f"    events ({len(events_seen)}): " + " | ".join(events_seen[:12]))
            return task, round(time.time() - started, 1)
        time.sleep(2)
    raise AssertionError(f"task {task_id} did not finish in {timeout}s; events={events_seen[-5:]}")


def run_task(label, model, message, *, thinking=True, conversation_id=None, timeout=360,
             require_in_reply=(), require_tool_event=None):
    cid = conversation_id or f"temp_KookAI_e2e_{secrets.token_hex(4)}"
    body = {
        "message": message,
        "model": model["id"],
        "provider": "local",
        "workspace": "KookAI",
        "target": "Sandbox",
        "conversation_id": cid,
        "effort": "Medium",
        "speed": "Standard",
        "thinking": thinking,
    }
    started = time.time()
    _, started_payload = request("POST", "/api/chat-tasks", body=body)
    task_id = started_payload.get("task_id")
    check(bool(task_id), f"{label}: task started", str(started_payload)[:160])
    task, seconds = poll_task(task_id, timeout=timeout)
    result = task.get("result") or {}
    reply = str(result.get("reply") or "")
    events = [str(ev.get("message") or "") for ev in (task.get("events") or [])]
    check(task.get("status") == "success", f"{label}: status success", f"{task.get('status')} in {seconds}s")
    check(bool(reply.strip()), f"{label}: non-empty reply", reply[:160].replace("\n", " "))
    for needle in require_in_reply:
        check(needle.lower() in reply.lower(), f"{label}: reply contains {needle!r}", reply[:160].replace("\n", " "))
    if require_tool_event:
        joined = "\n".join(events)
        check(require_tool_event in joined, f"{label}: progress shows {require_tool_event!r}", " | ".join(events[:10]))
    return {"task": task, "result": result, "reply": reply, "events": events, "seconds": seconds,
            "provider": result.get("provider"), "model": result.get("model"),
            "thinking": result.get("thinking"), "conversation_id": result.get("conversation_id")}


def main():
    print("== 1. Catalog (mobile requests /api/models?include_local=true)")
    dgx = wait_for_model(DGX_LABEL)
    models, payload = local_models()
    labels = [m.get("label") for m in models]
    print("    local models:", [(m.get("id"), m.get("label"), m.get("local_endpoint"), m.get("description")) for m in models])
    check(DGX_LABEL in labels, "DGX model listed as local")
    check(any(QWEN_LABEL_FRAGMENT in (lbl or "") for lbl in labels), "existing Qwen4 local model still listed", str(labels))
    check(dgx.get("provider") == "local" and dgx.get("usage_bucket") == "local" and dgx.get("enabled") is True,
          "DGX model has mobile-valid provider/bucket/enabled", json.dumps({k: dgx.get(k) for k in ("provider", "usage_bucket", "enabled")}))
    check(dgx.get("local_endpoint") == "dgx1214", "DGX model tagged local_endpoint=dgx1214", str(dgx.get("local_endpoint")))
    check(dgx.get("capabilities", {}).get("thinking") is True and dgx.get("capabilities", {}).get("vision") is True,
          "DGX capabilities thinking+vision true", json.dumps(dgx.get("capabilities")))
    check(dgx.get("cli_model") == f"local/{DGX_MODEL_ID}", "DGX cli_model mapping", str(dgx.get("cli_model")))

    print("== 2. Legacy catalog must stay local-free")
    _, legacy = request("GET", "/api/models")
    legacy_local = [m for m in legacy.get("models", []) if m.get("provider") == "local"]
    check(legacy_local == [], "GET /api/models (no include_local) contains no local models", str(len(legacy_local)))

    print("== 3. /api/local/connect reports both local endpoints")
    try:
        _, connected = request("POST", "/api/local/connect")
        found = [m.get("label") for m in connected.get("models", [])]
        check(connected.get("status") == "ready", "/api/local/connect ready", str(connected.get("status")))
        check(DGX_LABEL in found and any(QWEN_LABEL_FRAGMENT in (x or "") for x in found),
              "/api/local/connect lists both local models", str(found))
        catalog_local = [m.get("label") for m in connected.get("catalog", {}).get("models", []) if m.get("provider") == "local"]
        check(DGX_LABEL in catalog_local, "/api/local/connect catalog includes DGX model", str(catalog_local))
    except Exception as exc:
        check(False, "/api/local/connect", f"{type(exc).__name__}: {exc}")

    print("== 4. DGX model via /api/chat-tasks (thinking on)")
    r_on = run_task("dgx thinking=on", dgx, "Reply with exactly one word: pong", thinking=True,
                    require_in_reply=("pong",), timeout=300)
    check(r_on["provider"] == "local" and r_on["model"] == dgx["id"], "dgx thinking=on result provider/model echo",
          f"{r_on['provider']}/{r_on['model']}")
    check(r_on["thinking"] is True, "dgx thinking=on echoes thinking=true", str(r_on["thinking"]))

    print("== 5. DGX model via /api/chat-tasks (thinking off)")
    r_off = run_task("dgx thinking=off", dgx, "Reply with exactly one word: pong", thinking=False,
                     require_in_reply=("pong",), timeout=300)
    check(r_off["thinking"] is False, "dgx thinking=off echoes thinking=false", str(r_off["thinking"]))

    print("== 6. DGX tool use (read marker file through DSH harness)")
    token = "DGX-TOOL-" + secrets.token_hex(4).upper()
    try:
        with open(MARKER, "w", encoding="utf-8") as fh:
            fh.write(token + "\n")
        r_tool = run_task(
            "dgx tool", dgx,
            "Use the read tool to read the file dgx-e2e-marker.txt in the workspace root. "
            "Reply with its exact contents and nothing else.",
            thinking=True, require_in_reply=(token,), require_tool_event="using read", timeout=360,
        )
    finally:
        try:
            os.unlink(MARKER)
        except OSError:
            pass

    print("== 7. DGX vision (upload image like the mobile app, then chat)")
    cid = f"temp_KookAI_e2e_img_{secrets.token_hex(4)}"
    uploaded_path = None
    try:
        upload_url = "/api/upload-media?" + urllib.parse.urlencode({"conversation_id": cid, "filename": "red.png"})
        _, up = request("POST", upload_url, raw=png_rgb((255, 0, 0)), content_type="application/octet-stream")
        uploaded_path = up.get("path")
        check(bool(uploaded_path) and os.path.isfile(uploaded_path), "uploaded red.png via /api/upload-media", str(uploaded_path))
        r_img = run_task(
            "dgx vision", dgx,
            "What is the predominant color of this image? Answer with one English color word only.",
            thinking=True, conversation_id=cid, require_in_reply=("red",), timeout=360,
        )
        check(any("read_image" in e or "upload" in e.lower() or "Attached" in e for e in [r_img["reply"]] + r_img["events"]),
              "dgx vision reply/flow mentions image handling", str(r_img["events"][:8]))
    finally:
        if uploaded_path:
            try:
                os.unlink(uploaded_path)
            except OSError:
                pass

    print("== 8. Qwen4 primary endpoint regression")
    qwen = None
    for m in models:
        if QWEN_LABEL_FRAGMENT in (m.get("label") or ""):
            qwen = m
            break
    if qwen:
        r_qwen = run_task("qwen4 primary", qwen, "Reply with exactly one word: pong", thinking=True,
                          require_in_reply=("pong",), timeout=420)
        check(r_qwen["provider"] == "local" and r_qwen["model"] == qwen["id"], "qwen4 result provider/model echo",
              f"{r_qwen['provider']}/{r_qwen['model']}")
    else:
        check(False, "qwen4 model found for regression")

    print("== SUMMARY: " + ("ALL CHECKS PASSED" if not FAILURES else f"{len(FAILURES)} FAILED: {FAILURES}"))
    return 1 if FAILURES else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"FATAL {type(exc).__name__}: {exc}")
        sys.exit(2)
