#!/usr/bin/env python3
# Cukur tespiti - FUZYON + GPS + SNAPSHOT
# IMU + Kamera paralel (ESP v4.5 mantigi), cukur onaylaninca:
#   GPS koordinati + bbox'li foto + skorlar kaydedilir (pothole_log.json + jpg)

import smbus2, time, math, threading, json, os
import numpy as np

from picamera2 import Picamera2
from libcamera import Transform
from ultralytics import YOLO
import serial, pynmea2
import cv2

try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:
    import tensorflow as tf
    Interpreter = tf.lite.Interpreter

# ====== SABITLER ======
WINDOW_SIZE = 60
SAMPLE_HZ   = 50
SAMPLE_DT   = 1.0 / SAMPLE_HZ
MEAN_VAL    = -0.021250
STD_VAL     = 1.212046
STD_BYPASS  = 0.25
IMU_THRESHOLD = 0.50
IMU_MODEL   = "imu_model.tflite"
CALIB_PATH  = "imu_calib.json"

CAM_THRESHOLD = 0.50
CAM_MODEL   = "best.pt"
CAM_IMGSZ   = 320

FUSION_WINDOW = 5.0
W_IMU = 0.4
W_CAM = 0.6

GPS_PORT = "/dev/serial0"
GPS_BAUD = 9600

LOG_JSON = "pothole_log.json"
SNAP_DIR = "pothole_snapshots"

ADDR = 0x68

# ====== PAYLASIMLI DURUM ======
lock = threading.Lock()
state = {
    "imu_score": 0.0, "cam_score": 0.0,
    "imu_positive_ts": 0.0, "cam_positive_ts": 0.0,
    "imu_score_ts": 0.0, "cam_score_ts": 0.0,
    "fusion_score": 0.0, "is_pothole": False, "pothole_count": 0,
    "lat": 0.0, "lon": 0.0, "gps_fix": False,
    "last_frame": None, "last_bboxes": [],
}
running = True
pothole_log = []


# ====== MPU6050 ======
def mpu_init(bus):
    bus.write_byte_data(ADDR, 0x6B, 0x80); time.sleep(0.1)
    bus.write_byte_data(ADDR, 0x6B, 0x01); time.sleep(0.1)
    bus.write_byte_data(ADDR, 0x1A, 0x04); time.sleep(0.05)
    bus.write_byte_data(ADDR, 0x1C, 0x00); time.sleep(0.1)

def to_signed(v): return v - 65536 if v >= 0x8000 else v
def read_z(bus):
    d = bus.read_i2c_block_data(ADDR, 0x3B, 6)
    return to_signed((d[4] << 8) | d[5])

def load_calib(bus):
    if os.path.exists(CALIB_PATH):
        return json.load(open(CALIB_PATH))
    print("Kalibrasyon: araci DUZ tut..."); time.sleep(1)
    sz = 0
    for _ in range(100):
        sz += read_z(bus); time.sleep(0.02)
    off = {"off_z": sz/100 - 16384}
    json.dump(off, open(CALIB_PATH, "w"))
    return off


# ====== FUZYON ======
def check_fusion(now):
    imu_ok = state["imu_positive_ts"] > 0 and (now - state["imu_positive_ts"] < FUSION_WINDOW)
    cam_ok = state["cam_positive_ts"] > 0 and (now - state["cam_positive_ts"] < FUSION_WINDOW)
    return imu_ok and cam_ok

def calc_fusion_score():
    return min(max(state["imu_score"]*W_IMU + state["cam_score"]*W_CAM, 0.0), 1.0)

def save_pothole(no, imu_s, cam_s, fus_s):
    # cagrilirken lock alinmis. Foto kaydini disarida (kopya ile) yapalim ki lock kisa kalsin.
    frame = state["last_frame"]
    bboxes = list(state["last_bboxes"])
    lat, lon, fix = state["lat"], state["lon"], state["gps_fix"]

    rec = {
        "no": no,
        "zaman": time.strftime("%Y-%m-%d %H:%M:%S"),
        "lat": lat, "lon": lon, "gps_fix": fix,
        "imu": round(imu_s, 3), "cam": round(cam_s, 3), "fusion": round(fus_s, 3),
        "foto": f"{SNAP_DIR}/cukur_{no}.jpg",
    }
    pothole_log.append(rec)
    json.dump(pothole_log, open(LOG_JSON, "w"), ensure_ascii=False, indent=2)

    # bbox'li foto kaydet
    if frame is not None:
        img = frame.copy()
        for (x1, y1, x2, y2) in bboxes:
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (255, 0, 0), 2)
        cv2.putText(img, f"#{no} fus={fus_s*100:.0f}%", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        if fix:
            cv2.putText(img, f"{lat:.5f},{lon:.5f}", (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
        cv2.imwrite(f"{SNAP_DIR}/cukur_{no}.jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

def process_fusion_result():
    now = time.time()
    pothole = check_fusion(now)
    state["fusion_score"] = calc_fusion_score()
    if pothole and not state["is_pothole"]:
        state["is_pothole"] = True
        state["pothole_count"] += 1
        no = state["pothole_count"]
        imu_s, cam_s, fus_s = state["imu_score"], state["cam_score"], state["fusion_score"]
        save_pothole(no, imu_s, cam_s, fus_s)
        g = f"{state['lat']:.5f},{state['lon']:.5f}" if state["gps_fix"] else "GPS yok"
        print(f"\n*** CUKUR #{no} | FUZ={fus_s*100:.0f}% | {g} | foto kaydedildi ***\n")
    elif not pothole:
        state["is_pothole"] = False


# ====== IMU THREAD ======
def imu_thread():
    bus = smbus2.SMBus(1); mpu_init(bus)
    off = load_calib(bus); OFF_Z = off["off_z"]
    interp = Interpreter(model_path=IMU_MODEL); interp.allocate_tensors()
    inp = interp.get_input_details()[0]; outp = interp.get_output_details()[0]
    in_scale, in_zp = inp["quantization"]; out_scale, out_zp = outp["quantization"]
    print("[IMU] basladi")
    buf = []
    while running:
        t0 = time.time()
        z_g = (read_z(bus) - OFF_Z) / 16384.0
        buf.append(z_g)
        if len(buf) > WINDOW_SIZE: buf.pop(0)
        if len(buf) == WINDOW_SIZE:
            w = np.array(buf, dtype=np.float32); w = w - w.mean(); s = w.std()
            if s < STD_BYPASS:
                imu_s = 0.0
            else:
                w = w/s; w = (w-MEAN_VAL)/STD_VAL
                q = np.round(w/in_scale + in_zp).clip(0,255).astype(np.uint8).reshape(1,WINDOW_SIZE,1)
                interp.set_tensor(inp["index"], q); interp.invoke()
                out = interp.get_tensor(outp["index"]); imu_s = (int(out[0][0])-out_zp)*out_scale
            now = time.time()
            with lock:
                if imu_s > IMU_THRESHOLD:
                    state["imu_score"]=imu_s; state["imu_score_ts"]=now; state["imu_positive_ts"]=now
                elif now - state["imu_score_ts"] > FUSION_WINDOW:
                    state["imu_score"]=imu_s
                process_fusion_result()
            buf = buf[WINDOW_SIZE//2:]
        dt = time.time()-t0
        if dt < SAMPLE_DT: time.sleep(SAMPLE_DT-dt)


# ====== KAMERA THREAD ======
def cam_thread():
    model = YOLO(CAM_MODEL)
    picam2 = Picamera2()
    cfg = picam2.create_preview_configuration(main={"size":(640,480)},
                                              transform=Transform(hflip=1, vflip=1))
    picam2.configure(cfg); picam2.start(); time.sleep(2)
    print("[CAM] basladi")
    while running:
        frame = picam2.capture_array()[:, :, :3]
        results = model.predict(frame, imgsz=CAM_IMGSZ, conf=0.25, verbose=False)
        r = results[0]
        cam_s = max([float(b.conf) for b in r.boxes], default=0.0)
        bboxes = [b.xyxy[0].tolist() for b in r.boxes]
        now = time.time()
        with lock:
            state["last_frame"] = frame
            state["last_bboxes"] = bboxes
            if cam_s > CAM_THRESHOLD:
                state["cam_score"]=cam_s; state["cam_score_ts"]=now; state["cam_positive_ts"]=now
            elif now - state["cam_score_ts"] > FUSION_WINDOW:
                state["cam_score"]=cam_s
            process_fusion_result()


# ====== GPS THREAD ======
def gps_thread():
    try:
        port = serial.Serial(GPS_PORT, GPS_BAUD, timeout=1)
    except Exception as e:
        print(f"[GPS] port acilamadi: {e}")
        return
    print("[GPS] basladi")
    while running:
        try:
            line = port.readline().decode("ascii", errors="replace").strip()
            if line.startswith("$GPGGA") or line.startswith("$GPRMC"):
                msg = pynmea2.parse(line)
                if hasattr(msg, "latitude") and msg.latitude != 0:
                    with lock:
                        state["lat"] = msg.latitude
                        state["lon"] = msg.longitude
                        state["gps_fix"] = True
        except (pynmea2.ParseError, UnicodeDecodeError):
            pass
        except Exception:
            pass


# ====== ANA ======
def main():
    global running
    os.makedirs(SNAP_DIR, exist_ok=True)
    for t in (imu_thread, cam_thread, gps_thread):
        threading.Thread(target=t, daemon=True).start()
    print("Fuzyon+GPS basladi. Ctrl+C ile cik.\n")
    try:
        while True:
            with lock:
                i=state["imu_score"]; c=state["cam_score"]; f=state["fusion_score"]
                cnt=state["pothole_count"]; fix=state["gps_fix"]
                lat=state["lat"]; lon=state["lon"]
            g = f"{lat:.5f},{lon:.5f}" if fix else "GPS bekle"
            print(f"IMU={i*100:4.0f}% CAM={c*100:4.0f}% FUZ={f*100:4.0f}% cukur={cnt} | {g}   ", end="\r")
            time.sleep(0.5)
    except KeyboardInterrupt:
        running = False
        print(f"\nbitti. Toplam {state['pothole_count']} cukur, {LOG_JSON} kaydedildi.")


if __name__ == "__main__":
    main()
