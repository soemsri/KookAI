# DeepSeek 1214 · คู่มือใช้งานคลัสเตอร์

**เปิดบน Windows** — ดับเบิลคลิก **DeepSeek 1214 - DGX Harness** บน Desktop. ตัวเปิดตรวจ SSH host key, เปิด tunnel เฉพาะ loopback, ตรวจชื่อโมเดลจาก API แล้วจึงเปิด dsh web ที่พอร์ต 3084. ปิดหน้าต่าง launcher เพื่อจบการใช้งาน. ถ้ายังดาวน์โหลดจะไม่เปิด UI และไม่สลับไปโมเดลเก่าหรือ Cloud. ใช้ launcher ครั้งละหนึ่งหน้าต่าง. โปรไฟล์และ workspace ของ dsh แยกอยู่ใน `%LOCALAPPDATA%\KookAI\DGX1214`; ไม่เปลี่ยนลำดับ provider ของ KookAI.

**รายงาน** — ดับเบิลคลิก **DeepSeek 1214 - Cluster Report** เพื่อดึง snapshot ใหม่จากเครื่องหลักมาเปิดบน Windows. ถ้าเครื่องหลัก offline จะเปิด snapshot เดิมถ้ามี; ดูเวลาที่ท้ายรายงาน. JSON ของการทดสอบบนคลัสเตอร์คือ `results.json`, ข้อมูลเครื่องคือ `facts.json`. ผลทดสอบ dsh จาก Windows จะถูกเขียนเป็น `~/dgx1214-run/client-check.json` บนเครื่องหลักและแสดงร่วมใน HTML เมื่อมีผล. การทดสอบ scope นี้ไม่มีการส่ง prompt ไป Cloud.

## ติดตามบนเครื่องหลัก (ล็อกอินเป็น super)

```bash
cat ~/dgx1214-run/install.status
systemctl --user status kookai-dgx1214-{install,base,build,verify}
tail -f ~/dgx1214-run/install.log
```

- `install`: venv → ดาวน์โหลด EXL3 → เตรียม engine, sync, ดาวน์โหลด/pack Engram และสร้าง assets → start → smoke test. `ready` คือ smoke ของ recipe ผ่าน แต่ยังไม่เท่ากับ benchmark ผ่าน.
- `base` เป็น smoke test ของ CUDA ใน base image, `build` เป็นการ build engine ล่วงหน้า ไม่โหลดโมเดล. การเห็น daemon active ไม่ได้หมายถึง GPU smoke หรือ engine build สำเร็จ.
- `verify` รอ `ready` แล้วจึงทดสอบ API ภายในเครื่องหลัก เก็บผลทีละเคส. ไม่รันโค้ดที่โมเดลสร้าง. การเทียบอัตรา decode ใช้ tokens/s ไม่ใช่คำ/s. ตัวเลข context ที่พิสูจน์ได้เป็น **ขอบเขตล่างของ input ที่ผ่าน** ไม่ใช่การอ้างว่าทดสอบครบทุกขนาดหรือทุกชนิดเอกสาร.
- เครื่อง Windows มีตัวติดตามครั้งเดียวรอไม่เกินเจ็ดวันเพื่อ sync รายงานและทดสอบ dsh headless หลังชุดทดสอบ API เสร็จ ต้องเปิด Windows และเชื่อมต่อ LAN สำหรับส่วนนี้. หาก Windows ปิด งานฝั่ง Spark ยังดำเนินต่อ แต่ตัวติดตาม Windows ไม่เริ่มเองหลังรีบูต.
- งาน Spark เป็น transient user units; ไม่ได้ตั้งรันเมื่อบูต. อย่ารีบูตเครื่องระหว่างติดตั้ง. ถ้าติดตั้งหยุด ให้ตรวจสถานะ/เหตุผิดพลาดก่อน; **เมื่อยืนยันว่าไม่มี install ซ้ำและแก้สาเหตุแล้ว** เรียก `bash ~/dgx1214-run/install.sh` บนเครื่องหลักเพื่อใช้ไฟล์ดาวน์โหลดเดิม. หากเครื่องบูตใหม่หลังติดตั้งแล้ว ให้เปิดด้วย `cd ~/dgx-deepseek-1214-mia && ./start.sh`.
- หากต้องติดตามจาก Windows ใหม่: เปิด PowerShell ในโฟลเดอร์รายงานนี้ รัน `python desktop.py watch` เฉพาะเมื่อไม่มีตัวติดตามเดิม. `python desktop.py headless` ใช้ทดสอบ dsh ใหม่หลังโมเดลพร้อม และ `python desktop.py sync` ดึงรายงานโดยไม่เปิด browser.

## ตำแหน่งและการหยุด

**วิธีอ่านรายงานหลังติดตั้ง** — เปิด `report.html` สำหรับสรุปภาษาไทย หรือ `evidence.json` สำหรับผลรายเคสพร้อมหน่วยและวิธีนับ กลุ่ม `Context` ทดสอบค้นข้อมูลกลางข้อความสังเคราะห์: ช่อง input ไม่รวม output แต่การ์ด verified window รวมทั้งสอง ช่อง decode วัด output tokens/s หลังได้รับโทเคนแรก ไม่ใช่จำนวนคำต่อวินาที เลข 1M ไม่ได้หมายถึงรอคำตอบแรกเวลาเท่ากับแชตสั้น

**เปิด Harness ซ้ำ** — หากเปิดอยู่แล้ว ให้กลับไปที่หน้าต่าง **DeepSeek Harness** ใน Chrome; ไม่ต้องเปิด shortcut ซ้ำ ตัวเปิดไม่ยอมใช้พอร์ตที่โปรแกรมอื่นจับอยู่ หากต้องการรันทดสอบ headless แยกด้วยตัวเปิดเดียวกัน ให้ปิด launcher เดิมก่อน มิฉะนั้นอาจสร้าง tunnel ที่พอร์ตเดิมไม่ได้

| รายการ | ที่ตั้ง |
| --- | --- |
| Recipe ที่ตรึง revision / ค่าเฉพาะเครื่อง | head: `~/dgx-deepseek-1214-mia` / `scripts/local.sh` |
| น้ำหนัก, cache, state, logs, รายงาน | head: `~/dgx1214-run` |
| น้ำหนักและ assets ของ rank 1 | worker: `/home/hero/dgx1214-data` |
| API ของโมเดล | head loopback `127.0.0.1:8888`; Windows loopback `127.0.0.1:18888` เฉพาะเมื่อเปิด tunnel |

หยุดงานเบื้องหลังบน head ด้วย `systemctl --user stop kookai-dgx1214-{verify,install,build,base}.service` (unit ที่จบแล้วอาจหายไป). ถ้าเปิด model service แล้ว ใช้ `cd ~/dgx-deepseek-1214-mia && ./stop.sh` ตาม recipe. คำสั่งเหล่านี้ไม่ลบโมเดลที่ดาวน์โหลด. ถ้าจะหยุดตัวติดตามบน Windows ให้ตรวจชื่อและ command line ของ PID ใน `%LOCALAPPDATA%\KookAI\DGX1214\watch.pid` ว่าคือ `desktop.py watch` ของชุดนี้ก่อนจบ process. นำออกได้เฉพาะ shortcut ใหม่ทั้งสองโดยไม่แตะ shortcut เดิม. ไม่มีการตั้ง autostart ทั้งระบบหรือแก้ driver.
