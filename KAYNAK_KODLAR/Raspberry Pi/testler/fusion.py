#!/usr/bin/env python3
# Cukur tespiti - FUZYON (IMU + Kamera)
# ESP pothole_mqtt_v6 v4.5 mantigi birebir:
#   - IMU thread (50Hz) ve Kamera thread (~5fps) bagimsiz/paralel calisir
#   - check_fusion: imu_ok AND cam_ok (ikisi de son 5sn pozitif)
#   - fusion_score = imu*0.4 + cam*0.6
#   - skor latch: pozitif skor FUSION_WINDOW boyunca yuksek tutulur
#   - yeni cukur: pothole && !is_pothole (edge, ayni cukuru tekrar saymaz)

import smbus2
import time
import math
import threading
import json
import os
import numpy as np

from picamera2 import Picamera2
from libcamera import Transform
from ultralytics import YOLO

try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:
    import tensorflow as tf
    Interpreter = tf.lite.Interpreter

# ====== SABITLER (ESP ile ayni) ======
# IMU
WINDOW_SIZE = 60
SAMPLE_HZ   = 50
SAMPLE_DT   = 1.0 / SAMPLE_HZ
MEAN_VAL    = -0.021250
STD_VAL     = 1.212046
STD_BYPASS  = 0.25
IMU_THRESHOLD = 0.50
IMU_MODEL   = "imu_model.tflite"
CALIB_PATH  = "imu_calib.json"

# Kamera
CAM_THRESHOLD = 0.50
CAM_MODEL   = "best.pt"
CAM_IMGSZ   = 320

# Fuzyon
FUSION_WINDOW = 5.0     # saniye (ESP FUSION_WINDOW_MS=5000)
W_IMU = 0.4
W_CAM = 0.6

ADDR = 0x68

# ====== PAYLASIMLI DURUM (thread-safe) ======
lock = threading.Lock()
state = {
    "imu_score": 0.0,
    "cam_score": 0.0,
    "imu_positive_ts": 0.0,
    "cam_positive_ts": 0.0,
    "imu_score_ts": 0.0,
    "cam_score_ts": 0.0,
    "fusion_score": 0.0,
    "is_pothole": False,
    "pothole_count": 0,
    "last_bboxes": [],
}
running = True


# ====== MPU6050 ======
def mpu_init(bus):
    bus.write_byte_data(ADDR, 0x6B, 0x80); time.sleep(0.1)
    bus.write_byte_data(ADDR, 0x6B, 0x01); time.sleep(0.1)
    bus.write_byte_data(ADDR, 0x1A, 0x04); time.sleep(0.05)   # DLPF 21Hz
    bus.write_byte_data(ADDR, 0x1C, 0x00); time.sleep(0.1)    # +-2g

def to_signed(v):
    return v - 65536 if v >= 0x8000 else v

def read_z(bus):
    d = bus.read_i2c_block_data(ADDR, 0x3B, 6)
    return to_signed((d[4] << 8) | d[5])

def load_calib(bus):
    if os.path.exists(CALIB_PATH):
        with open(CALIB_PATH) as f:
            return json.load(f)
    # yoksa kalibre et
    print("Kalibrasyon: araci DUZ tut...")
    time.sleep(1)
    sz = 0
    for _ in range(100):
        sz += read_z(bus); time.sleep(0.02)
    off = {"off_z": sz/100 - 16384}
    json.dump(off, open(CALIB_PATH, "w"))
    return off


# ====== FUZYON MANTIGI (ESP ile ayni) ======
def check_fusion(now):
    imu_ok = state["imu_positive_ts"] > 0 and (now - state["imu_positive_ts"] < FUSION_WINDOW)
    cam_ok = state["cam_positive_ts"] > 0 and (now - state["cam_positive_ts"] < FUSION_WINDOW)
    return imu_ok and cam_ok

def calc_fusion_score():
    return min(max(state["imu_score"] * W_IMU + state["cam_score"] * W_CAM, 0.0), 1.0)

def process_fusion_result():
    # lock zaten alinmis halde cagrilir
    now = time.time()
    pothole = check_fusion(now)
    state["fusion_score"] = calc_fusion_score()

    if pothole and not state["is_pothole"]:
        state["is_pothole"] = True
        state["pothole_count"] += 1
        no = state["pothole_count"]
        print(f"\n*** CUKUR #{no} | IMU={state['imu_score']*100:.0f}% "
              f"CAM={state['cam_score']*100:.0f}% "
              f"FUZ={state['fusion_score']*100:.0f}% "
              f"bbox={len(state['last_bboxes'])} ***\n")
        # TODO: GPS koordinati + snapshot burada kaydedilecek
    elif not pothole:
        state["is_pothole"] = False


# ====== IMU THREAD (50Hz) ======
def imu_thread():
    bus = smbus2.SMBus(1)
    mpu_init(bus)
    off = load_calib(bus)
    OFF_Z = off["off_z"]

    interp = Interpreter(model_path=IMU_MODEL)
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    outp = interp.get_output_details()[0]
    in_scale, in_zp = inp["quantization"]
    out_scale, out_zp = outp["quantization"]

    print("[IMU] thread basladi (50Hz)")
    buf = []
    while running:
        t0 = time.time()
        z_g = (read_z(bus) - OFF_Z) / 16384.0
        buf.append(z_g)
        if len(buf) > WINDOW_SIZE:
            buf.pop(0)

        if len(buf) == WINDOW_SIZE:
            w = np.array(buf, dtype=np.float32)
            w = w - w.mean()
            s = w.std()

            if s < STD_BYPASS:
                imu_s = 0.0          # duz/duragan -> bypass
            else:
                w = w / s
                w = (w - MEAN_VAL) / STD_VAL
                q = np.round(w / in_scale + in_zp).clip(0, 255).astype(np.uint8).reshape(1, WINDOW_SIZE, 1)
                interp.set_tensor(inp["index"], q)
                interp.invoke()
                out = interp.get_tensor(outp["index"])
                imu_s = (int(out[0][0]) - out_zp) * out_scale

            now = time.time()
            with lock:
                # latch (ESP v4.5)
                if imu_s > IMU_THRESHOLD:
                    state["imu_score"] = imu_s
                    state["imu_score_ts"] = now
                    state["imu_positive_ts"] = now
                elif now - state["imu_score_ts"] > FUSION_WINDOW:
                    state["imu_score"] = imu_s
                process_fusion_result()

            # %50 overlap: yarisini at
            buf = buf[WINDOW_SIZE // 2:]

        dt = time.time() - t0
        if dt < SAMPLE_DT:
            time.sleep(SAMPLE_DT - dt)


# ====== KAMERA THREAD (~5fps) ======
def cam_thread():
    model = YOLO(CAM_MODEL)
    picam2 = Picamera2()
    cfg = picam2.create_preview_configuration(
        main={"size": (640, 480)},
        transform=Transform(hflip=1, vflip=1)
    )
    picam2.configure(cfg)
    picam2.start()
    time.sleep(2)
    print("[CAM] thread basladi (~5fps)")

    while running:
        frame = picam2.capture_array()[:, :, :3]
        results = model.predict(frame, imgsz=CAM_IMGSZ, conf=0.25, verbose=False)
        r = results[0]
        n = len(r.boxes)
        cam_s = max([float(b.conf) for b in r.boxes], default=0.0)
        bboxes = [b.xyxy[0].tolist() for b in r.boxes]

        now = time.time()
        with lock:
            state["last_bboxes"] = bboxes
            if cam_s > CAM_THRESHOLD:
                state["cam_score"] = cam_s
                state["cam_score_ts"] = now
                state["cam_positive_ts"] = now
            elif now - state["cam_score_ts"] > FUSION_WINDOW:
                state["cam_score"] = cam_s
            process_fusion_result()


# ====== ANA ======
def main():
    global running
    ti = threading.Thread(target=imu_thread, daemon=True)
    tc = threading.Thread(target=cam_thread, daemon=True)
    ti.start()
    tc.start()

    print("Fuzyon basladi. Ctrl+C ile cik.\n")
    try:
        while True:
            with lock:
                i = state["imu_score"]; c = state["cam_score"]; f = state["fusion_score"]
                cnt = state["pothole_count"]
            print(f"IMU={i*100:4.0f}%  CAM={c*100:4.0f}%  FUZ={f*100:4.0f}%  cukur={cnt}", end="\r")
            time.sleep(0.5)
    except KeyboardInterrupt:
        running = False
        print("\nbitti")


if __name__ == "__main__":
    main()
