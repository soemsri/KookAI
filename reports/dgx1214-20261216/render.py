"""Render an offline Thai HTML report on the head without external assets."""
import html
import json
import statistics
import subprocess
from datetime import datetime
from pathlib import Path

ROOT = Path.home() / "dgx1214-run"
SRC = "https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/tree/"


def esc(value):
    return html.escape(str(value))


def num(value, digits=1):
    return "—" if value is None else f"{value:,.{digits}f}"


def read(name, fallback):
    p = ROOT / name
    return json.loads(p.read_text()) if p.exists() else fallback


def main():
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    f = read("facts.json", {})
    results = read("results.json", {"state":"queued","rows":[]})
    rows = list(results["rows"]) + read("supplement.json", {}).get("rows", [])
    client = read("client-check.json", {})
    if client:
        rows.append(client)
    gui = read("desktop-ui-check.json", {})
    if gui:
        rows.append(gui)
    revision = f.get("recipe", "")
    phase = (ROOT / "install.status").read_text().strip()
    dl = ROOT / "models"
    allocated = int(subprocess.check_output(["du","-s","-B1",str(dl)]).split()[0]) if dl.exists() else 0
    metrics = [r["decode"] for r in rows if r["test"].startswith("Thai · prose") and r.get("pass") and r.get("decode")]
    verified = [r for r in rows if r.get("context_verified") == r.get("prompt_tokens") and r.get("context_verified") and r.get("pass") is True]
    edge = max(verified,key=lambda r:r["prompt_tokens"]+r["completion_tokens"],default=None)
    total_window = edge["prompt_tokens"]+edge["completion_tokens"] if edge else None
    by_name = {r["test"]:r for r in rows if r.get("pass") is True}
    code = [r["decode"] for n,r in by_name.items() if n.startswith("Code · class ") and r.get("decode")]
    overview=[]
    if code:
        overview.append(f'<b>เขียนคลาส Python:</b> มัธยฐาน {num(statistics.median(code))} tok/s จาก {len(code)} รอบ ตรวจ syntax และชื่อเมธอด ไม่ได้ทดสอบการทำงานของโค้ด')
    if "Concurrent ×4" in by_name:
        c=by_name["Concurrent ×4"]
        overview.append(f'<b>รับพร้อมกัน 4 งาน:</b> รวม {num(c.get("aggregate"))} tok/s · มัธยฐานต่อสตรีม {num(c.get("decode"))} tok/s')
    if edge:
        overview.append(f'<b>บริบทยาวสุดที่ผ่าน:</b> ส่ง {edge["prompt_tokens"]:,} input + ได้ {edge["completion_tokens"]:,} output · รอโทเคนแรก {num(edge.get("ttft_s"))} วินาที')
    overview_html='<div class="split">'+''.join(f'<p>{v}</p>' for v in overview)+'</div>' if overview else ''
    timed=[r for r in rows if r["test"].startswith("Context · ") and r.get("prompt_tokens") and r.get("ttft_s")]
    longest=max((r["ttft_s"] for r in timed),default=1)
    bars="".join(f'<div class="barline"><span>{r["prompt_tokens"]:,} tok</span><i style="width:{max(1,68*r["ttft_s"]/longest):.2f}%"></i><strong>{num(r["ttft_s"],2)} s</strong></div>' for r in timed)
    chart=('<h2>เวลารอคำตอบแรก เมื่อบริบทยาวขึ้น</h2><div class="plot">'+bars+'</div>') if bars else ""
    over_rechecked = any(r["test"] == "Context · over-limit recheck" and r.get("pass") is True for r in rows)
    def initial_measurement_error(r):
        return over_rechecked and r["test"] == "Context · 1,048,704" and r.get("pass") is False and "stream error" in r.get("error", "")
    failures=[r for r in rows if r.get("pass") is False and not initial_measurement_error(r)]
    findings=("เคสที่ไม่ผ่าน: "+", ".join(esc(r["test"]) for r in failures)) if failures else ""
    if any(r["test"]=="Vision · 50 images" and not r.get("pass") for r in rows):
        findings+=" · เซิร์ฟเวอร์รับ 50 ภาพ แต่โมเดลตอบสีของภาพสุดท้ายผิด (49 ภาพแรกสีแดง ภาพสุดท้ายสีน้ำเงิน)"
    if any(initial_measurement_error(r) for r in rows):
        findings+=" · การปฏิเสธ 1,048,704 input tokens เป็นพฤติกรรมที่ถูกต้อง ตัววัดเดิมอ่านข้อผิดพลาดใน SSE ไม่ครบ; ทดสอบซ้ำแล้วผ่าน เก็บผลเดิมไว้ใน JSON"
    def verdict(r):
        if initial_measurement_error(r):
            return "note","ตัววัดเดิมผิด"
        if r.get("pass") is None:
            return "note","ยังไม่ยืนยัน"
        return ("pass","ผ่าน") if r["pass"] else ("fail","ไม่ผ่าน")
    load = read("load-snapshot.json", {})
    observations = {n["hostname"]:n for n in load.get("nodes",[])}
    def load_note(name):
        if name not in observations:
            return ""
        n=observations[name]
        return (f'<p><b>ขณะทดสอบบริบทเต็ม:</b> GPU {num(n["gpu_util_pct"],0)}% · {num(n["gpu_temp_c"],0)} °C · {num(n["gpu_reported_w"])} W'
                f'<br>RAM ที่ระบบรายงานว่าใช้เพิ่มได้ {num(n["available_gib"],2)} GiB</p>')
    hosts = "".join(f'<article><small>{esc(n["role"])}</small><h3>{esc(n["hostname"])}</h3>'
                    f'<p>{esc(n["gpu"])} · driver {esc(n["driver"])}</p><p>RAM รวม {esc(n["mem_gib"])} GiB · NVMe ว่าง {esc(n["disk_gib"])} GiB</p>'
                    f'<code>{esc(n["lan"])} / {esc(n["cx7"])}</code>{load_note(n["hostname"])}</article>' for n in f.get("nodes",[]))
    net=f.get("direct_tcp",{})
    network=(f'ทดสอบส่งข้อมูลจริง 512 MiB ทิศทางละหนึ่งครั้งผ่าน TCP สตรีมเดียว: เครื่องหลัก → รอง <b>{num(net.get("head_to_worker_Gbps"),2)} Gbit/s</b>, '
             f'เครื่องรอง → หลัก <b>{num(net.get("worker_to_head_Gbps"),2)} Gbit/s</b> · ping เฉลี่ย {num(net.get("ping_avg_ms"),3)} ms (8 ครั้ง) · ไม่ใช่การวัด RDMA หรือความเร็วโมเดล') if net else ""
    def row(r):
        detail = r.get("error") or r.get("detail") or r.get("sample") or ""
        if r.get("aggregate"): detail=f'รวม 4 สตรีม {num(r["aggregate"])} tok/s; คอลัมน์ decode คือมัธยฐานต่อสตรีม'
        if r.get("http"): detail=f'HTTP {r["http"]} · {str(detail)[:150]}'
        style, label = verdict(r)
        return (f'<tr><td>{esc(r["test"])}</td><td class="{style}">{label}</td>'
                f'<td>{num(r.get("prompt_tokens"),0)}</td><td>{num(r.get("completion_tokens"),0)}</td><td>{num(r.get("ttft_s"),2)}</td>'
                f'<td>{num(r.get("decode"))}</td><td>{num(r.get("prefill"))}</td><td class="detail">{esc(str(detail)[:200])}</td></tr>')
    body = "".join(map(row,rows)) or '<tr><td colspan="8" class="empty">ยังไม่มีผล inference จากคลัสเตอร์นี้ · ยังไม่สามารถสรุปความเร็วหรือขนาดบริบทที่ใช้ได้จริง</td></tr>'
    passes=sum(r.get("pass") is True for r in rows)
    assessed=passes+len(failures)
    trials=f'{passes} / {assessed}' if assessed else "ยังไม่ได้วัด"
    css = """
    *{box-sizing:border-box}body{margin:0;color:#1a3032;background:#f4f5f0;font:16px/1.65 "Leelawadee UI","Noto Sans Thai",Tahoma,sans-serif}
    main{max-width:1180px;margin:auto;padding:35px 32px 60px}header{border-top:7px solid #1c6762;border-bottom:1px solid #b2c2bc;padding:29px 0 25px}
    small,.k{color:#32635c;font:700 12px/1.6 Consolas,monospace;letter-spacing:.10em;text-transform:uppercase}
    h1{font-size:clamp(34px,5vw,66px);margin:8px 0 3px;line-height:1.1;letter-spacing:-.045em}h1 span{color:#34756b}h2{font-size:25px;margin:30px 0 10px}h3{font-size:22px;margin:3px 0}
    p{margin:5px 0}code,.mono{font:14px/1.5 Consolas,monospace;overflow-wrap:anywhere}.status{margin:16px 0;background:#fff4d9;border-left:4px solid #b97a20;padding:10px 15px}
    .stats,.nodes{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}.nodes{grid-template-columns:1fr 1fr}.stats>div,article{border:1px solid #cad3cb;border-radius:8px;padding:14px 18px;background:#fff}
    .stats b{font-size:30px;display:block;line-height:1.4;color:#164e46;font-variant-numeric:tabular-nums}.stats label{font-size:14px}.table{overflow:auto;border:1px solid #c3d0c9;border-radius:8px}
    table{border-collapse:collapse;width:100%;font-size:14px;background:white}th{background:#e1eae3;text-align:left;white-space:nowrap}td,th{padding:9px;border-bottom:1px solid #dee5dc}
    td:first-child{min-width:135px}td:not(:first-child){font-variant-numeric:tabular-nums}.detail{min-width:130px;max-width:260px;overflow-wrap:anywhere}
    .empty{padding:26px;text-align:center;color:#56665f}.pass{color:#24714f}.fail{color:#9d3a2d}.note{color:#4d625b}.split{border-left:3px solid #b2c9b8;padding-left:14px}a{color:#1e6358}
    .plot{border:1px solid #c3d0c9;background:white;border-radius:8px;padding:14px}.barline{display:flex;align-items:center;gap:10px;margin:5px 0;font:13px/1.6 Consolas,monospace}.barline span{width:104px;flex:none;text-align:right}.barline i{height:10px;background:#3a8379;border-radius:2px}.barline strong{white-space:nowrap}.finding{padding:9px 13px;background:#fff4df;color:#704521}.finding:empty{display:none}
    footer{border-top:1px solid #abbeb4;margin-top:27px;padding-top:12px;font-size:13px}@media(max-width:650px){main{padding:16px}.stats,.nodes{grid-template-columns:1fr}h1{font-size:36px}}
    @page{size:A4 portrait;margin:13mm 12mm}
    @media print{body{background:white;font-size:13px}main{max-width:none;padding:0}header{padding:14px 0}h2{font-size:20px}.table{overflow:visible}table{font-size:11px}td,th{padding:5px}tr,.nodes,.stats,.plot{break-inside:avoid}h2{break-after:avoid}.detail{min-width:55px}td:first-child{min-width:100px}}
    """
    out=f"""<!doctype html><html lang="th"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>DeepSeek 1214 | รายงาน DGX Spark</title><style>{css}</style><main><header><small>KOOKAI &nbsp; / &nbsp; LOCAL INFERENCE LAB &nbsp; / &nbsp; 01</small>
<h1>DeepSeek 1214 <span>× 2 Spark</span></h1><p>ผลทดสอบชุด EXL3 บนฮาร์ดแวร์ของคุณ · TensorFold / TP=2</p></header>
<div class="status"><b>สถานะการติดตั้ง</b> <code>{esc(phase)}</code> · สถานะชุดทดสอบ <code>{esc(results["state"])}</code><br>
พื้นที่ที่ไฟล์ checkpoint ใช้บนดิสก์เครื่องหลัก ณ เวลาสร้างรายงาน: {allocated/2**30:,.2f} GiB (ไม่ใช่เปอร์เซ็นต์ดาวน์โหลด)</div>
<div class="stats"><div><small>01 / Decode</small><b>{num(statistics.median(metrics)) if metrics else "—"}</b><label>tok/s · มัธยฐานคำตอบภาษาไทยที่ผ่าน</label></div>
<div><small>02 / Verified window</small><b>{num(total_window,0)}</b><label>tokens รวม input + output ที่ค้นรหัสคืนได้จริง</label></div>
<div><small>03 / Checks passed</small><b>{trials}</b><label>ผ่าน / เคสที่ตัดสินได้ ไม่นับตัววัดเดิมที่ผิดหรือเคสที่ยังไม่ยืนยัน</label></div></div>
<p class="finding">{findings}</p>{overview_html}{chart}
<h2>เครื่องและเส้นทางเชื่อมต่อ</h2><div class="nodes">{hosts}</div><p class="note">RoCE ที่ตรวจได้: {esc(f.get("rails","ไม่ทราบ"))} · ความเร็วพอร์ตที่ระบบรายงาน {esc(f.get("link","—"))} ไม่ใช่ throughput ที่วัดได้ · ตรวจเมื่อ {esc(f.get("observed","—"))}</p>
<p>{network}</p>{'<p class="note">GPU/อุณหภูมิ/วัตต์ อ่านจาก nvidia-smi ในช่วงประมวลผลบริบทยาว หนึ่งตัวอย่างต่อเครื่อง ไม่ใช่ค่าสูงสุด ค่าเฉลี่ย หรือกำลังไฟจากปลั๊ก</p>' if observations else ''}
<h2>ผลวัดแยกตามงาน</h2><div class="table"><table><thead><tr><th>งาน</th><th>ผล</th><th>Input</th><th>Output</th><th>TTFT (s)</th><th>Decode (tok/s)</th><th>Prefill* (tok/s)</th><th>หลักฐาน</th></tr></thead><tbody>{body}</tbody></table></div>
<p class="note">ชุดทดสอบ: คิดเลขและอ่านโจทย์ไทย · เขียนภาษาไทย 3 รอบ · เขียน/แก้โค้ด · พร้อมกัน 4 สตรีม · รูป 1/50/51 ภาพ และ MP4 · ค้นรหัสที่ 8K → ใกล้ 1M และลองเกินเพดาน · คำตอบผ่าน Windows dsh</p>
<h2>วิธีอ่านผล</h2><div class="split"><p><b>เวลารอ ≠ ความเร็วพิมพ์</b> · TTFT คือเวลาจากส่งคำขอถึงข้อมูลโทเคนแรก ส่วน decode ใช้ (โทเคนเอาต์พุต − 1) ÷ ช่วงเวลาระหว่างข้อมูลโทเคนแรกกับสุดท้าย คำนวณจากสตรีม SSE; ถ้าสตรีมรวบทุกโทเคนในครั้งเดียวจะไม่รายงานอัตรา</p>
<p>* Prefill เป็นค่าประมาณ (input − cached tokens) ÷ TTFT และเว้นว่างหากเซิร์ฟเวอร์ไม่แจ้ง cache hit ไม่ใช่ความเร็ว kernel ล้วน</p>
<p><b>เพดานที่ตั้งไว้: 1,048,576 tokens</b> รวม input และที่เผื่อให้ output ต่อสตรีม; แคชรวม 1,572,864 tokens สำหรับสูงสุด 4 สตรีม ผลค้นรหัสใช้ข้อความเติมซ้ำที่สอบเทียบกับ tokenizer จริง จึงเป็นการทดสอบความจุ ไม่ใช่คะแนนเข้าใจเอกสารทั่วไป</p>
<p>กรณีแก้ไฟล์เทียบร่างเดิมเดียวกัน ส่ง/ไม่ส่ง prediction จากไคลเอนต์; ทั้งคู่ใช้กลไกช่วยสร้างคำตอบของเซิร์ฟเวอร์ และจำนวน cached input ไม่เท่ากัน จึงไม่ใช่ข้อพิสูจน์ว่าเปิด prediction แล้วเร็วขึ้น กรณีเขียนโค้ดตรวจรูปแบบ ไม่ได้รันโค้ดจากโมเดล ภาพ/วิดีโอใช้สื่อสีทึบสังเคราะห์เพื่อให้ตรวจคำตอบได้</p></div>
<h2>เทียบกับผู้พัฒนา</h2><p>แล็บรายงาน 64.5 tok/s สำหรับ prose หนึ่งสตรีม และ 196.4 tok/s เมื่อคำทำนายตรงผลลัพธ์ ตัวเลขนี้ <b>ไม่ใช่ผลจากเครื่องของคุณ</b> ภาษา พรอมป์ การคิด และเครือข่ายอาจต่างกัน</p>
<footer>สร้างเมื่อ {esc(now)} · <a href="{SRC}{esc(revision)}">recipe {esc(revision[:8])}</a> · <a href="evidence.json">ผลรวมทุกเคส JSON</a> · <a href="results.json">การวัดชุดหลัก</a> · <a href="facts.json">ข้อมูลเครื่อง</a> · ไม่มีการโหลดสคริปต์หรือฟอนต์จากภายนอก</footer></main></html>"""
    p=ROOT/"report.html"
    import tempfile
    with tempfile.NamedTemporaryFile(dir=ROOT, delete=False, suffix=".json.tmp") as file:
        file.write(json.dumps({"updated":now,"recipe":revision,"model":results.get("model"),"passed":passes,"total":len(rows),
                               "load_snapshot":load,"max_verified_window_tokens":total_window,"max_verified_window_case":edge["test"] if edge else None,
                               "assessed":assessed,"failed":len(failures),"superseded":[r["test"] for r in rows if initial_measurement_error(r)],
                               "unverified":[r["test"] for r in rows if r.get("pass") is None],"rows":rows},ensure_ascii=False,indent=2).encode("utf-8"))
    Path(file.name).replace(ROOT/"evidence.json")
    with tempfile.NamedTemporaryFile(dir=ROOT, delete=False, suffix=".tmp") as tmp:
        tmp.write(out.encode("utf-8"))
    Path(tmp.name).replace(p)


if __name__=="__main__":
    main()
