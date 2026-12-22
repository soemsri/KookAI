from playwright.sync_api import sync_playwright
import fitz
url='https://youtu.be/_29sJbSrCro'
s="""<html lang=th><meta charset=utf-8><title>Local AI | คู่มือเลือกโมเดลตามหน่วยความจำ</title><style>
@page{size:A4;margin:0}*{box-sizing:border-box}body{margin:0;color:#152e47;font:16px/1.45 'Leelawadee UI'}section{height:1118px;padding:42px 46px;position:relative;break-after:page}
header{background:#112e46;color:white;padding:26px 30px;border-top:6px solid #22c7ac}small{font:bold 13px Arial;letter-spacing:2px;color:#77eed6}h1{font-size:34px;margin:9px 0 4px}h2{font-size:21px;margin:23px 0 9px}table{border-collapse:collapse;width:100%;font-size:15px}td{padding:10px 9px;border-bottom:1px solid #d6e3e7}tr:nth-child(odd){background:#f1f6f8}td:first-child,b,a{font-weight:bold;color:#006e65}tr:first-child td{background:#205269;color:white;font-weight:bold}aside{margin-top:19px;padding:15px 19px;background:#e2f7f1;border-left:4px solid #09a893}footer{position:absolute;bottom:32px;left:46px;right:46px;border-top:1px solid #adbec9;padding-top:12px;font:13px Arial;color:#526c80}a{white-space:nowrap}strong{float:right}p{margin:12px 0}</style>"""
def page(n,t,d):
 global s
 s+=f'<section><header><small>LOCAL AI   /   DEC 2026 <strong>0{n}   /   03</strong></small><h1>{t}</h1>{d}</header>'
def table(t,data):
 global s
 s+='<h2>'+t+'</h2><table>'
 for row in data.splitlines():
  s+='<tr>'
  for c in row.split('|'):
   if len(c)==5 and c[2]==':':
    c=f'<a href="{url}?t={int(c[:2])*60+int(c[3:])}">{c}</a>'
   s+='<td>'+c+'</td>'
  s+='</tr>'
 s+='</table>'
def end(note):
 global s
 s+=f'<aside>{note}</aside><footer><strong>YOUTUBE  /  16:52</strong><a href="{url}">The Best Local AI for Every Hardware Tier (Late 2026 Guide)</a></footer></section>'
page(1,'เลือกโมเดล AI ให้พอดีกับเครื่อง','เริ่มจากหน่วยความจำที่มี แล้วเลือกตามงานที่ทำบ่อยที่สุด')
table('ความเร็วที่คลิประบุเป็นโทเคนต่อวินาที','''เครื่อง / หน่วยความจำ|ราคาอ้างอิง|โมเดล|tok/s|เวลา
RX 9070 XT • 16 GB|—|Qwen 4.0 35B A3B|<b>>120</b>|06:02
Strix Halo • 128 GB|$3,449–3,800|GPT-OSS 120B|<b>>30</b>|12:43
Strix Halo • 128 GB|$3,449–3,800|Dense 70B ไม่ระบุรุ่น|<b>5–7</b>|11:06''')
s+='<p><b>เงื่อนไขของ RX 9070 XT</b> ใช้ 4 บิต เช่น IQ4_XS ร่วมกับการย้ายงานบางส่วนออกจาก GPU หรือลดความยาวบริบท ตัวเลขนี้ไม่ได้ใช้กับการ์ด 16 GB ทุกรุ่น</p>'
table('คำแนะนำในคลิป แบ่งตามหน่วยความจำ','''ระดับ|หน่วยความจำ|งานหลัก|โมเดลที่ผู้บรรยายแนะนำ|เวลา
01|8 GB|เรียกใช้เครื่องมือ / อ่านเอกสาร|Qwen 3.5 9B* / Gemma 4 E4B|02:09
02|12–16 GB|แชต / เขียนโค้ดที่ 16 GB|GPT-OSS 20B / Qwen 4.0 35B A3B|04:10
03|24–32 GB|วิเคราะห์เชิงลึก / เขียนโค้ดเร็ว|Qwen 3.8 27B / Qwen 4.0 35B A3B|06:51
04|64–128 GB|วิเคราะห์ข้อมูลบนเครื่อง 128 GB|GPT-OSS 120B|09:54
05|256 GB–1 TB+|งานขนาดใหญ่บนคลัสเตอร์|DeepSeek V4.1 Flash / Kimi K3.1 Pro|13:19''')
s+='<h2>ทำไมโมเดล 120B ถึงตอบเร็วกว่า 70B บนเครื่องเดียวกัน?</h2>ตามคำอธิบายในคลิป โมเดล Dense ใช้พารามิเตอร์ทั้งหมดทุกครั้งที่สร้างโทเคน ส่วน MoE เลือกใช้เฉพาะบางกลุ่ม จึงต้องแยกสองคำถามออกจากกัน คือหน่วยความจำพอเก็บโมเดลหรือไม่ และเครื่องอ่านข้อมูลที่ต้องใช้ต่อโทเคนได้เร็วแค่ไหน'
end('<b>วิธีอ่าน</b> กดเวลาเพื่อเปิดคลิปช่วงนั้น • — หมายถึงไม่ระบุ • $ = USD และ € = EUR<br>สรุปจากคำบรรยายที่แนบมาเท่านั้น ไม่มีภาพให้ตรวจเทียบ ราคาและผลทดสอบเป็นข้อมูลที่คลิปอ้าง ไม่ใช่ราคาตลาดล่าสุดหรือผลทดสอบอิสระ  * ตีความจากคำบรรยาย “3.59 billion”')
page(2,'การ์ดจอ 8–32 GB และ Mac รุ่นเริ่มต้น','ราคาการ์ดจอเป็นราคาเฉพาะการ์ด ส่วน Mac เป็นราคาทั้งเครื่อง')
table('รุ่นและราคาที่กล่าวถึง','''หน่วยความจำ|ฮาร์ดแวร์|ราคาในคลิป|เวลา
8 GB|RTX 4060 / 3070 / 3060 รุ่น 8 GB|—|02:21
8 GB|Radeon RX 9060 XT|≈ $450|02:29
12 GB|RTX 3060 มือสอง / RTX 4070 / Arc B580|เฉพาะ B580 ≈ €437|04:26
16 GB|RX 9060 XT / RTX 5060 Ti / RTX 5070 Ti|≈ $600 / $800 / $1,260|05:04
24 GB รวม|Mac mini M6 • ใช้กับ Qwen 4.0 35B A3B|$1,199|06:33
20–24 GB|Radeon รุ่นเรือธง / RTX 3090 และ 4090 มือสอง|—|07:00
36 GB รวม|Mac Studio M5 Max|เริ่ม ≈ $2,299|07:11
32 GB|RTX 5090 • แบนด์วิดท์เกือบ 1,800 GB/s|≈ $7,000–7,200 / >€7,500|00:07''')
table('โมเดลที่แนะนำสำหรับ 8–16 GB','''การ์ด|โมเดล|ใช้หน่วยความจำ|บริบท (โทเคน)|จุดเด่นตามคลิป
8 GB|Qwen 3.5 9B*|5.6 GB • 4 บิต|≈ 46,000|รับภาพ • BFCL v4 66.1
8 GB|Gemma 4 E4B|4.6 GB • 4 บิต|≈ 90,000|ข้อความ ภาพ เสียง
8 GB|Qwen 3.5 4B|<3 GB|135,000|สรุปหนังสือ
12 GB|Gemma 2 12B†|7.2 GB • 4 บิต|เกือบ 200,000|TauBench 69%
16 GB|GPT-OSS 20B|12.1 GB • MXFP4|>90,000|แชตและจัดรูปแบบข้อมูล''')
end('<b>จุดที่ควรตรวจสอบก่อนเลือกซื้อ</b> คลิปประเมินว่าการ์ด 8 GB เหลือให้ใช้ราว 7.2 GB หลังหักส่วนของระบบ ตัวเลขบริบทเป็นค่าประมาณ ไม่ใช่การรับประกันว่าจะใช้ได้เต็มทุกเครื่อง<br>† “Gemma 2 12B” เป็นชื่อตามคำบรรยายช่วง 04:46 ยังยืนยันรุ่นไม่ได้ • RTX 5090 มีราคาเปิดตัว $1,999 ตามคลิป ไม่ใช่ราคาขายที่แสดงในตาราง')
page(3,'เมื่อขยับไปใช้โมเดลขนาดใหญ่','เปรียบเทียบงานบนการ์ดใบเดียว เครื่องหน่วยความจำรวม และระบบหลายเครื่อง')
table('24–32 GB   /   เลือกความแม่นยำหรือความเร็ว','''โมเดล|ขนาด 4 บิต|ผลที่คลิปรายงาน|เวลา
Qwen 3.8 27B|19 GB|GPQA 89.2% • บริบท 262,000 โทเคน|07:59
Qwen 4.0 35B A3B|—|GPQA 86.9% • บริบทตามสเปก 1 ล้านโทเคน|08:21
Gemma 4 31B|18 GB|MMLU Pro 85.2% • AIME 2026 89.2%<br>LiveCodeBench v6 80%|09:06
Nemotron 3.5 Lightning 30B A3B|—|ใช้ attention แบบเดิม 6 จาก 52 ชั้น<br>คลิปอ้างว่ารับได้ 1 ล้านโทเคนบนการ์ด 32 GB|09:39''')
s+='<p><b>งานโค้ด</b> คลิประบุว่า Qwen 4 สร้างโค้ดเร็วกว่า Qwen 3.8 ราว 3.5 เท่า ที่ความแม่นยำใกล้กัน แต่ไม่บอก tok/s ของคู่นี้ ส่วนงานวิเคราะห์ข้อมูลแนะนำ Muse Glimmer 30B และ Inkling 2 Mini</p>'
table('128 GB   /   เทียบราคาและแบนด์วิดท์หน่วยความจำ','''เครื่อง|ราคา|GB/s|รายละเอียด|เวลา
Ryzen AI Max+ 395|$3,449–3,800|256|วัดได้ 215 • Linux จัดให้ GPU ได้ 120 GB|10:31
DGX Spark FE|$6,950|273|CUDA / ConnectX-7 • เปิดตัว $3,999|11:16
ThinkStation PGX|$5,859|—|รุ่นพันธมิตรของ Lenovo|11:37
Mac Studio M5 Max|$5,399|614|คลิปอ้างว่าสร้างโทเคนเร็วกว่า Spark >2.2 เท่า|11:59''')
table('256 GB ขึ้นไป   /   เครื่องเดี่ยวและคลัสเตอร์','''ระบบ|ราคา|งานและโมเดลที่กล่าวถึง
Mac Studio M3 / M5 Ultra<br>256 หรือ 512 GB|เริ่ม >€6,600<br>บางชุด >$10,000|รุ่น 512 GB ใช้วิเคราะห์ข้อมูล ค่ามัธยฐาน 13 วินาทีต่อข้อ ชื่อโมเดลในคำบรรยายไม่ตรงกัน
RTX 6000 × 4 • 384 GB ECC|—|DeepSeek V4.1 Flash 1017 • 2 บิต เริ่ม 163 GB รับภาพและบริบท 1 ล้านโทเคน
Mac Studio 512 GB × 2<br>หรือ DGX หลายโหนด|—|Kimi K3.1 Pro • 2.8 ล้านล้านพารามิเตอร์ ใช้ 104B ต่อโทเคน ต้องใช้คลัสเตอร์หรือสตรีมจาก SSD''')
end('<b>GB/s ไม่ใช่ tok/s</b> ค่าแรกบอกปริมาณข้อมูลที่รับส่งต่อวินาที ส่วนค่าหลังบอกจำนวนโทเคนที่สร้างได้ต่อวินาที จึงไม่ควรใช้แบนด์วิดท์คำนวณความเร็วตอบโดยตรง')
with sync_playwright() as pw:
 b=pw.chromium.launch(channel='chrome')
 a=b.new_page()
 a.set_content(s)
 a.add_style_tag(content='td{padding:8px 8px}section:last-child td{font-size:14px;padding:5px 7px}section:last-child h2{margin-top:16px}')
 print(a.evaluate('Array.from(document.querySelectorAll("section"),e=>e.querySelector("footer").getBoundingClientRect().top-e.querySelector("aside").getBoundingClientRect().bottom)'))
 data=a.pdf(format='A4',print_background=True)
 doc=fitz.open(stream=data,filetype='pdf')
 print(len(doc),[len(x.get_links()) for x in doc])
 for i,x in enumerate(doc):x.get_pixmap(matrix=fitz.Matrix(.52,.52)).save(f'.pdf29libs/{i}.png')
 open('Local-AI-Guide-TH.pdf','xb').write(data)

