"""Windows desktop entry point: reports, a verified SSH forward, and an isolated dsh profile."""
import argparse
from contextlib import contextmanager
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shutil
import subprocess as sp
import sys
import tempfile
import time
import urllib.request

HERE = Path(__file__).resolve().parent
RUN = Path(os.environ["LOCALAPPDATA"]) / "KookAI" / "DGX1214"
SSH = str(Path(os.environ["WINDIR"]) / "System32/OpenSSH/ssh.exe")
HEAD = "super@192.168.1.200"
OPTS = ["-o", "StrictHostKeyChecking=yes", "-o", f"UserKnownHostsFile={RUN / 'known_hosts'}",
        "-o","BatchMode=yes","-o","ConnectTimeout=7","-o","ServerAliveInterval=20","-o","ServerAliveCountMax=3"]
MODEL = os.environ.get("KOOKAI_DGX1214_MODEL", "DeepSeek-V4.1-Flash-1214-Uncensored")
NO_WINDOW = getattr(sp, "CREATE_NO_WINDOW", 0)


def remote(cmd, data=None, timeout=60):
    r = sp.run([SSH,*OPTS,HEAD,cmd],input=data,capture_output=True,timeout=timeout,creationflags=NO_WINDOW)
    if r.returncode:
        raise RuntimeError(r.stderr.decode(errors="replace").strip()[:240] or f"SSH exit {r.returncode}")
    return r.stdout


def status():
    return remote("cat ~/dgx1214-run/install.status").decode().strip()


def sync_report():
    remote("python3 ~/dgx1214-run/render.py")
    for name in ["facts.json","results.json","evidence.json","report.html"]:
        data = remote(f"cat ~/dgx1214-run/{name}")
        if name.endswith(".json"):
            json.loads(data)
        elif not data.startswith(b"<!doctype html>"):
            raise ValueError("incomplete report")
        with tempfile.NamedTemporaryFile(dir=HERE,delete=False) as f:
            f.write(data)
        Path(f.name).replace(HERE/name)
    print("Report:", HERE / "report.html")


@contextmanager
def tunnel():
    # ExitOnForwardFailure prevents sending the cluster credential to another process already listening on this port.
    args=[SSH,*OPTS,"-T","-o","ExitOnForwardFailure=yes","-L","127.0.0.1:18888:127.0.0.1:8888",HEAD,
          "grep -q ' ready$' ~/dgx1214-run/install.status && cat ~/dgx1214-run/state/api-key && exec cat >/dev/null"]
    proc=sp.Popen(args,stdin=sp.PIPE,stdout=sp.PIPE,stderr=sp.PIPE,creationflags=NO_WINDOW)
    try:
        key=proc.stdout.readline(257).decode("ascii").strip()
        if not re.fullmatch(r"sk-tf-[A-Za-z0-9_-]{20,128}",key):
            raise RuntimeError("SSH tunnel could not start. Check cluster status or close the other copy of this launcher.")
        op=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        req=urllib.request.Request("http://127.0.0.1:18888/v1/models",headers={"Authorization":"Bearer "+key})
        with op.open(req,timeout=15) as response:
            if MODEL not in {e.get("id") for e in json.load(response)["data"]}:
                raise RuntimeError("Unexpected model on the authenticated tunnel. Harness was not started.")
        yield key
    finally:
        proc.stdin.close()
        try:
            proc.wait(timeout=5)
        except sp.TimeoutExpired:
            proc.terminate()
            proc.wait(timeout=5)


def harness(mode):
    phase=status()
    if not phase.endswith(" ready"):
        print("Model not ready; no fallback to cloud or the older DGX server.\n"+phase)
        return 3
    with tunnel() as key:
        env=os.environ.copy()
        env.update(DSH_HOME=str(RUN/"harness"), KOOKAI_DSH_LOCAL_API_KEY=key)
        env["NO_PROXY"]=env["no_proxy"]="127.0.0.1,localhost"+(","+env["NO_PROXY"] if env.get("NO_PROXY") else "")
        preload=Path.home()/".dsh/undici-long-context.mjs"
        if preload.is_file():
            env["NODE_OPTIONS"]=(env.get("NODE_OPTIONS","")+" --import "+preload.as_uri()).strip()
        dsh=shutil.which("dsh.cmd")
        if not dsh:
            raise FileNotFoundError("dsh.cmd not found on PATH")
        common=[dsh,mode,"--patch",str(RUN/"cluster.patch.yml")]
        if mode=="web":
            return sp.call([*common,"--host","127.0.0.1","--port","3084"],env=env,cwd=RUN/"workspace")
        t=time.monotonic()
        r=sp.run([*common,"--permission-mode","read-only","-"],input="Answer with only the digits: 53 multiplied by 7. Do not use tools.\n",
                 text=True,encoding="utf-8",errors="replace",capture_output=True,timeout=360,env=env,cwd=RUN/"workspace")
        ok=r.returncode==0 and r.stdout.strip()=="371"
        receipt={"test":"Windows · dsh headless","pass":ok,"seconds":time.monotonic()-t,
                 "detail":f"exit {r.returncode}; exact answer {'matched' if ok else 'not matched'}; endpoint model ID verified",
                 "updated":datetime.now().astimezone().isoformat(timespec="seconds")}
        remote("umask 077; cat > ~/dgx1214-run/client-check.tmp && mv ~/dgx1214-run/client-check.tmp ~/dgx1214-run/client-check.json",
               json.dumps(receipt).encode())
        print(receipt["detail"])
        return 0 if ok else 2


def watch():
    until=time.monotonic()+7*86400
    tested=False
    while time.monotonic()<until:
        try:
            phase=status()
            if "FAILED" in phase:
                sync_report()
                return 2
            if phase.endswith(" ready") and not tested:
                result=json.loads(remote("cat ~/dgx1214-run/results.json"))
                # Don't time an interactive harness request at the same time as a cluster throughput test.
                if result.get("state","").startswith(("complete","blocked")):
                    rc=harness("headless")
                    tested=True
                    sync_report()
                    return rc
            sync_report()
        except (OSError,ValueError,RuntimeError,sp.SubprocessError) as e:
            print(type(e).__name__,str(e)[:240],flush=True)
        time.sleep(180)
    return 3


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["web","report","sync","headless","watch"])
    parser.add_argument("--desktop",action="store_true")
    a=parser.parse_args()
    if a.action=="watch":
        return watch()
    if a.action in ("sync","report"):
        try:
            sync_report()
        except (OSError,RuntimeError,sp.SubprocessError) as e:
            if a.action=="sync" or not (HERE/"report.html").is_file():
                raise
            print("Offline: opening the previous snapshot.",e)
        if a.action=="report":
            os.startfile(HERE/"report.html")
        return 0
    return harness(a.action)


if __name__=="__main__":
    try:
        rc=main()
    except (OSError,ValueError,RuntimeError,sp.SubprocessError) as err:
        print(f"{type(err).__name__}: {str(err)[:300]}",file=sys.stderr)
        rc=1
    if rc and "--desktop" in sys.argv and os.environ.get("KOOKAI_DGX1214_TEST_LINK")!="1":
        try:
            input("Press Enter to close. ")
        except EOFError:
            pass
    sys.exit(rc)
