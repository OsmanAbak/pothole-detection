#!/usr/bin/env python3
# Pothole RC - RPi DASHBOARD (Flask)
# Tek arayuz: canli kamera + skorlar + motor kontrolu + harita
# Arka planda fusion_gps mantigi (IMU+Kamera+GPS thread'leri) doner

import smbus2, time, math, threading, json, os, io
import numpy as np

from picamera2 import Picamera2
from libcamera import Transform
from ultralytics import YOLO
import serial, pynmea2
import cv2
from gpiozero import OutputDevice
from flask import Flask, Response, jsonify, request, send_from_directory

try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:
    import tensorflow as tf
    Interpreter = tf.lite.Interpreter

# ====== SABITLER ======
WINDOW_SIZE=60; SAMPLE_HZ=50; SAMPLE_DT=1.0/SAMPLE_HZ
MEAN_VAL=-0.021250; STD_VAL=1.212046; STD_BYPASS=0.25
IMU_THRESHOLD=0.50; IMU_MODEL="imu_model.tflite"; CALIB_PATH="imu_calib.json"
CAM_THRESHOLD=0.50; CAM_MODEL="best.pt"; CAM_IMGSZ=320
FUSION_WINDOW=5.0; W_IMU=0.4; W_CAM=0.6
GPS_PORT="/dev/serial0"; GPS_BAUD=9600
LOG_JSON="pothole_log.json"; SNAP_DIR="pothole_snapshots"
ADDR=0x68

# Motor pinleri (TC1508A)
M_IN1, M_IN2 = 17, 27   # arka/surus
M_IN3, M_IN4 = 22, 23   # on/direksiyon

# ====== PAYLASIMLI DURUM ======
lock = threading.Lock()
state = {
    "imu_score":0.0,"cam_score":0.0,
    "imu_positive_ts":0.0,"cam_positive_ts":0.0,
    "imu_score_ts":0.0,"cam_score_ts":0.0,
    "fusion_score":0.0,"is_pothole":False,"pothole_count":0,
    "lat":0.0,"lon":0.0,"gps_fix":False,
    "last_frame":None,"last_bboxes":[],"last_annotated":None,
}
running=True
pothole_log=[]

# ====== MOTOR ======
in1=OutputDevice(M_IN1); in2=OutputDevice(M_IN2)
in3=OutputDevice(M_IN3); in4=OutputDevice(M_IN4)
def motor_stop():
    in1.off(); in2.off(); in3.off(); in4.off()
def motor_cmd(c):
    # surus
    if c=="ileri": in1.on(); in2.off()
    elif c=="geri": in1.off(); in2.on()
    elif c=="sur_dur": in1.off(); in2.off()
    # direksiyon
    elif c=="sag": in3.on(); in4.off()
    elif c=="sol": in3.off(); in4.on()
    elif c=="duz": in3.off(); in4.off()
    elif c=="dur": motor_stop()

# ====== MPU6050 ======
def mpu_init(bus):
    bus.write_byte_data(ADDR,0x6B,0x80); time.sleep(0.1)
    bus.write_byte_data(ADDR,0x6B,0x01); time.sleep(0.1)
    bus.write_byte_data(ADDR,0x1A,0x04); time.sleep(0.05)
    bus.write_byte_data(ADDR,0x1C,0x00); time.sleep(0.1)
def to_signed(v): return v-65536 if v>=0x8000 else v
def read_z(bus):
    d=bus.read_i2c_block_data(ADDR,0x3B,6)
    return to_signed((d[4]<<8)|d[5])
def load_calib(bus):
    if os.path.exists(CALIB_PATH): return json.load(open(CALIB_PATH))
    print("Kalibrasyon: DUZ tut..."); time.sleep(1)
    sz=0
    for _ in range(100): sz+=read_z(bus); time.sleep(0.02)
    off={"off_z":sz/100-16384}; json.dump(off,open(CALIB_PATH,"w")); return off

# ====== FUZYON ======
def check_fusion(now):
    io_=state["imu_positive_ts"]>0 and (now-state["imu_positive_ts"]<FUSION_WINDOW)
    co=state["cam_positive_ts"]>0 and (now-state["cam_positive_ts"]<FUSION_WINDOW)
    return io_ and co
def calc_fusion_score():
    return min(max(state["imu_score"]*W_IMU+state["cam_score"]*W_CAM,0.0),1.0)
def save_pothole(no,imu_s,cam_s,fus_s):
    frame=state["last_frame"]; bboxes=list(state["last_bboxes"])
    lat,lon,fix=state["lat"],state["lon"],state["gps_fix"]
    rec={"no":no,"zaman":time.strftime("%Y-%m-%d %H:%M:%S"),
         "lat":lat,"lon":lon,"gps_fix":fix,
         "imu":round(imu_s,3),"cam":round(cam_s,3),"fusion":round(fus_s,3),
         "foto":f"{SNAP_DIR}/cukur_{no}.jpg"}
    pothole_log.append(rec)
    json.dump(pothole_log,open(LOG_JSON,"w"),ensure_ascii=False,indent=2)
    if frame is not None:
        img=frame.copy()
        for (x1,y1,x2,y2) in bboxes:
            cv2.rectangle(img,(int(x1),int(y1)),(int(x2),int(y2)),(255,0,0),2)
        cv2.putText(img,f"#{no} fus={fus_s*100:.0f}%",(10,25),cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,0,0),2)
        if fix: cv2.putText(img,f"{lat:.5f},{lon:.5f}",(10,50),cv2.FONT_HERSHEY_SIMPLEX,0.5,(255,0,0),1)
        cv2.imwrite(f"{SNAP_DIR}/cukur_{no}.jpg",cv2.cvtColor(img,cv2.COLOR_RGB2BGR))
def process_fusion_result():
    now=time.time(); pothole=check_fusion(now)
    state["fusion_score"]=calc_fusion_score()
    if pothole and not state["is_pothole"]:
        state["is_pothole"]=True; state["pothole_count"]+=1; no=state["pothole_count"]
        save_pothole(no,state["imu_score"],state["cam_score"],state["fusion_score"])
        print(f"*** CUKUR #{no} ***")
    elif not pothole:
        state["is_pothole"]=False

# ====== THREAD'LER ======
def imu_thread():
    bus=smbus2.SMBus(1); mpu_init(bus); off=load_calib(bus); OFF_Z=off["off_z"]
    interp=Interpreter(model_path=IMU_MODEL); interp.allocate_tensors()
    inp=interp.get_input_details()[0]; outp=interp.get_output_details()[0]
    insc,inzp=inp["quantization"]; osc,ozp=outp["quantization"]
    print("[IMU] basladi"); buf=[]
    while running:
        t0=time.time(); z=(read_z(bus)-OFF_Z)/16384.0; buf.append(z)
        if len(buf)>WINDOW_SIZE: buf.pop(0)
        if len(buf)==WINDOW_SIZE:
            w=np.array(buf,dtype=np.float32); w=w-w.mean(); s=w.std()
            if s<STD_BYPASS: imu_s=0.0
            else:
                w=w/s; w=(w-MEAN_VAL)/STD_VAL
                q=np.round(w/insc+inzp).clip(0,255).astype(np.uint8).reshape(1,WINDOW_SIZE,1)
                interp.set_tensor(inp["index"],q); interp.invoke()
                imu_s=(int(interp.get_tensor(outp["index"])[0][0])-ozp)*osc
            now=time.time()
            with lock:
                if imu_s>IMU_THRESHOLD:
                    state["imu_score"]=imu_s; state["imu_score_ts"]=now; state["imu_positive_ts"]=now
                elif now-state["imu_score_ts"]>FUSION_WINDOW: state["imu_score"]=imu_s
                process_fusion_result()
            buf=buf[WINDOW_SIZE//2:]
        dt=time.time()-t0
        if dt<SAMPLE_DT: time.sleep(SAMPLE_DT-dt)

def cam_thread():
    model=YOLO(CAM_MODEL)
    picam2=Picamera2()
    cfg=picam2.create_preview_configuration(main={"size":(640,480)},transform=Transform(hflip=1,vflip=1))
    picam2.configure(cfg); picam2.start(); time.sleep(2)
    print("[CAM] basladi")
    while running:
        frame=picam2.capture_array()[:,:,:3]
        results=model.predict(frame,imgsz=CAM_IMGSZ,conf=0.25,verbose=False)
        r=results[0]
        cam_s=max([float(b.conf) for b in r.boxes],default=0.0)
        bboxes=[b.xyxy[0].tolist() for b in r.boxes]
        annotated=frame.copy()
        for (x1,y1,x2,y2),b in zip(bboxes,r.boxes):
            cv2.rectangle(annotated,(int(x1),int(y1)),(int(x2),int(y2)),(255,0,0),2)
            cv2.putText(annotated,f"{float(b.conf):.2f}",(int(x1),int(y1)-5),
                        cv2.FONT_HERSHEY_SIMPLEX,0.5,(255,0,0),1)
        now=time.time()
        with lock:
            state["last_frame"]=frame; state["last_bboxes"]=bboxes; state["last_annotated"]=annotated
            if cam_s>CAM_THRESHOLD:
                state["cam_score"]=cam_s; state["cam_score_ts"]=now; state["cam_positive_ts"]=now
            elif now-state["cam_score_ts"]>FUSION_WINDOW: state["cam_score"]=cam_s
            process_fusion_result()

def gps_thread():
    try: port=serial.Serial(GPS_PORT,GPS_BAUD,timeout=1)
    except Exception as e: print(f"[GPS] yok: {e}"); return
    print("[GPS] basladi")
    while running:
        try:
            line=port.readline().decode("ascii",errors="replace").strip()
            if line.startswith("$GPGGA") or line.startswith("$GPRMC"):
                msg=pynmea2.parse(line)
                if hasattr(msg,"latitude") and msg.latitude!=0:
                    with lock:
                        state["lat"]=msg.latitude; state["lon"]=msg.longitude; state["gps_fix"]=True
        except Exception: pass

# ====== FLASK ======
app=Flask(__name__)

def mjpeg_gen():
    while True:
        with lock:
            ann=state["last_annotated"]
        if ann is not None:
            ok,jpg=cv2.imencode(".jpg",cv2.cvtColor(ann,cv2.COLOR_RGB2BGR))
            if ok:
                yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"+jpg.tobytes()+b"\r\n")
        time.sleep(0.1)

@app.route("/")
def index(): return DASHBOARD_HTML

@app.route("/stream")
def stream(): return Response(mjpeg_gen(),mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/durum")
def durum():
    with lock:
        return jsonify({
            "imu":round(state["imu_score"]*100),"cam":round(state["cam_score"]*100),
            "fusion":round(state["fusion_score"]*100),"cukur":state["pothole_count"],
            "is_pothole":state["is_pothole"],"gps_fix":state["gps_fix"],
            "lat":state["lat"],"lon":state["lon"],
        })

@app.route("/cukurlar")
def cukurlar():
    return jsonify(pothole_log)

@app.route("/motor/<cmd>")
def motor(cmd):
    motor_cmd(cmd); return jsonify({"ok":True,"cmd":cmd})

@app.route("/pothole_snapshots/<path:f>")
def snap(f): return send_from_directory(SNAP_DIR,f)


DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="tr"><head><meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Pothole RC</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
<style>
:root{--bg:#0f1419;--card:#1a2230;--ac:#e74c3c;--ok:#2ecc71;--tx:#e8eef5;--mut:#7a8a9a}
*{box-sizing:border-box;margin:0;padding:0}
body{background:var(--bg);color:var(--tx);font-family:system-ui,sans-serif;padding:14px}
h1{font-size:20px;margin-bottom:4px}h1 span{color:var(--ac)}
.sub{color:var(--mut);font-size:12px;margin-bottom:14px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px}
@media(max-width:800px){.grid{grid-template-columns:1fr}}
.card{background:var(--card);border-radius:12px;padding:14px}
.card h2{font-size:13px;color:var(--mut);text-transform:uppercase;letter-spacing:1px;margin-bottom:10px}
#cam{width:100%;border-radius:8px;display:block;background:#000;aspect-ratio:4/3;object-fit:cover}
.scores{display:grid;grid-template-columns:1fr 1fr 1fr;gap:8px;margin-top:12px}
.sc{background:#0f1622;border-radius:8px;padding:10px;text-align:center}
.sc .l{font-size:11px;color:var(--mut)}
.sc .v{font-size:22px;font-weight:700;margin:4px 0}
.bar{height:5px;background:#2a3340;border-radius:3px;overflow:hidden}
.bar>i{display:block;height:100%;width:0;background:var(--ac);transition:width .3s}
#alert{background:var(--ac);color:#fff;padding:12px;border-radius:8px;text-align:center;font-weight:700;margin-bottom:12px;display:none}
.stat{display:flex;justify-content:space-between;font-size:13px;padding:6px 0;border-bottom:1px solid #2a3340}
.stat b{color:var(--ac)}
#map{height:300px;border-radius:8px}
.pad{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;max-width:240px;margin:0 auto}
.pad button{padding:16px;font-size:18px;background:#2a3340;color:#fff;border:none;border-radius:8px;cursor:pointer;user-select:none}
.pad button:active{background:var(--ac)}
.pad .e{visibility:hidden}
.hint{font-size:11px;color:var(--mut);text-align:center;margin-top:8px}
</style></head><body>
<h1>Pothole <span>RC</span></h1>
<div class="sub">Raspberry Pi · IMU + Kamera Füzyon · GPS</div>
<div id="alert">⚠️ ÇUKUR TESPİT EDİLDİ</div>
<div class="grid">
  <div class="card">
    <h2>Canlı Kamera</h2>
    <img id="cam" src="/stream"/>
    <div class="scores">
      <div class="sc"><div class="l">IMU</div><div class="v" id="iv">0%</div><div class="bar"><i id="ib"></i></div></div>
      <div class="sc"><div class="l">Kamera</div><div class="v" id="cv">0%</div><div class="bar"><i id="cb"></i></div></div>
      <div class="sc"><div class="l">Füzyon</div><div class="v" id="fv">0%</div><div class="bar"><i id="fb"></i></div></div>
    </div>
  </div>
  <div class="card">
    <h2>Durum</h2>
    <div class="stat"><span>Tespit edilen çukur</span><b id="cnt">0</b></div>
    <div class="stat"><span>GPS</span><span id="gps">bekleniyor</span></div>
    <div class="stat"><span>Konum</span><span id="loc">—</span></div>
    <h2 style="margin-top:16px">Motor Kontrol</h2>
    <div class="pad">
      <div class="e"></div><button data-d="ileri">▲</button><div class="e"></div>
      <button data-d="sol">◄</button><button data-s="dur">■</button><button data-d="sag">►</button>
      <div class="e"></div><button data-d="geri">▼</button><div class="e"></div>
    </div>
    <div class="hint">Butonlar veya klavye: W/A/S/D · boşluk=dur</div>
  </div>
  <div class="card" style="grid-column:1/-1">
    <h2>Çukur Haritası</h2>
    <div id="map"></div>
  </div>
</div>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<script>
const map=L.map('map').setView([40.9055,31.1699],16);
L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',{maxZoom:19,attribution:'© OpenStreetMap'}).addTo(map);
let markers=[];
async function durum(){
  try{const r=await fetch('/durum');const d=await r.json();
    iv.textContent=d.imu+'%';cv.textContent=d.cam+'%';fv.textContent=d.fusion+'%';
    ib.style.width=d.imu+'%';cb.style.width=d.cam+'%';fb.style.width=d.fusion+'%';
    cnt.textContent=d.cukur;
    gps.textContent=d.gps_fix?'fix var':'bekleniyor';
    loc.textContent=d.gps_fix?d.lat.toFixed(5)+', '+d.lon.toFixed(5):'—';
    document.getElementById('alert').style.display=d.is_pothole?'block':'none';
  }catch(e){}
}
async function haritaYukle(){
  try{const r=await fetch('/cukurlar');const v=await r.json();
    markers.forEach(m=>map.removeLayer(m));markers=[];
    const b=[];
    v.forEach(p=>{if(p.gps_fix&&p.lat){
      const m=L.marker([p.lat,p.lon]).addTo(map);
      m.bindPopup('<b>Çukur #'+p.no+'</b><br>'+p.zaman+'<br>Füzyon %'+Math.round(p.fusion*100)+'<br><img src="/'+p.foto+'" width="180">');
      markers.push(m);b.push([p.lat,p.lon]);
    }});
    if(b.length)map.fitBounds(b,{padding:[40,40],maxZoom:17});
  }catch(e){}
}
function cmd(c){fetch('/motor/'+c);}
document.querySelectorAll('.pad button').forEach(btn=>{
  const d=btn.dataset.d,s=btn.dataset.s;
  if(d){btn.addEventListener('mousedown',()=>cmd(d));
        btn.addEventListener('mouseup',()=>cmd(d==='ileri'||d==='geri'?'sur_dur':'duz'));
        btn.addEventListener('touchstart',e=>{e.preventDefault();cmd(d)});
        btn.addEventListener('touchend',e=>{e.preventDefault();cmd(d==='ileri'||d==='geri'?'sur_dur':'duz')});}
  if(s){btn.addEventListener('click',()=>cmd('dur'));}
});
const keymap={w:'ileri',s:'geri',a:'sol',d:'sag'};
const keyup={w:'sur_dur',s:'sur_dur',a:'duz',d:'duz'};
document.addEventListener('keydown',e=>{if(keymap[e.key]&&!e.repeat)cmd(keymap[e.key]);if(e.key===' ')cmd('dur');});
document.addEventListener('keyup',e=>{if(keyup[e.key])cmd(keyup[e.key]);});
setInterval(durum,500);
setInterval(haritaYukle,3000);
durum();haritaYukle();
</script></body></html>"""


def main():
    global running
    os.makedirs(SNAP_DIR,exist_ok=True)
    motor_stop()
    for t in (imu_thread,cam_thread,gps_thread):
        threading.Thread(target=t,daemon=True).start()
    print("Dashboard: http://<RPi-IP>:5000  (Ctrl+C ile cik)")
    try:
        app.run(host="0.0.0.0",port=5000,threaded=True)
    except KeyboardInterrupt:
        running=False; motor_stop()

if __name__=="__main__":
    main()
