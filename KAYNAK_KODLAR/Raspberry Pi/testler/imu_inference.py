#!/usr/bin/env python3
# IMU cukur tespiti - Raspberry Pi inference
# Model: imu_model.tflite (94.ipynb, Z ekseni, 60 sample)
# Pipeline 94.ipynb ile birebir ayni:
#   Z oku -> pencere-ici z-score -> global mean/std -> quantize -> inference

import smbus2
import time
import math
import numpy as np
import json
import os

try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:
    try:
        import tflite_runtime.interpreter as tflite
        Interpreter = tflite.Interpreter
    except ImportError:
        import tensorflow as tf
        Interpreter = tf.lite.Interpreter

# --- sabitler (94.ipynb) ---
WINDOW_SIZE = 60
SAMPLE_HZ   = 50
SAMPLE_DT   = 1.0 / SAMPLE_HZ
MEAN_VAL    = -0.021250    # 94.ipynb global normalize
STD_VAL     = 1.212046
POTHOLE_THRESHOLD = 0.5    # cikis sigmoid, >0.5 = pothole
STD_BYPASS  = 0.25         # pencere std bu degerin altinda = duz/duragan -> skor 0 (ESP ile ayni)

MODEL_PATH = "imu_model.tflite"
CALIB_PATH = "imu_calib.json"

# --- MPU6050 ---
ADDR = 0x68

def mpu_init(bus):
    bus.write_byte_data(ADDR, 0x6B, 0x80); time.sleep(0.1)  # reset
    bus.write_byte_data(ADDR, 0x6B, 0x01); time.sleep(0.1)  # wake + PLL
    bus.write_byte_data(ADDR, 0x1A, 0x04); time.sleep(0.05)  # DLPF 21Hz (ESP ile ayni)
    bus.write_byte_data(ADDR, 0x1C, 0x00); time.sleep(0.1)  # accel +-2g

def to_signed(v):
    return v - 65536 if v >= 0x8000 else v

def read_accel(bus):
    d = bus.read_i2c_block_data(ADDR, 0x3B, 6)
    x = to_signed((d[0] << 8) | d[1])
    y = to_signed((d[2] << 8) | d[3])
    z = to_signed((d[4] << 8) | d[5])
    return x, y, z

def calibrate(bus, n=100):
    print("Kalibrasyon: araci DUZ ve SABIT tut...")
    time.sleep(1)
    sx = sy = sz = 0
    for _ in range(n):
        x, y, z = read_accel(bus)
        sx += x; sy += y; sz += z
        time.sleep(0.02)
    off = {"off_x": sx/n, "off_y": sy/n, "off_z": sz/n - 16384}
    with open(CALIB_PATH, "w") as f:
        json.dump(off, f)
    print(f"Kalibrasyon tamam: off_z={off['off_z']:.0f}")
    return off

def load_calib(bus):
    if os.path.exists(CALIB_PATH):
        with open(CALIB_PATH) as f:
            off = json.load(f)
        print(f"Kayitli kalibrasyon yuklendi (off_z={off['off_z']:.0f})")
        return off
    return calibrate(bus)


def main():
    bus = smbus2.SMBus(1)
    mpu_init(bus)
    off = load_calib(bus)

    # model
    interp = Interpreter(model_path=MODEL_PATH)
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    outp = interp.get_output_details()[0]
    in_scale, in_zp = inp["quantization"]
    out_scale, out_zp = outp["quantization"]

    print(f"Model yuklendi. in_scale={in_scale:.6f} zp={in_zp}")
    print("Cukur tespiti basladi. Ctrl+C ile cik.\n")

    buf = []
    OFF_Z = off["off_z"]

    try:
        while True:
            t0 = time.time()
            _, _, z_raw = read_accel(bus)
            # kalibreli z, g cinsinden (16384 = 1g)
            z_g = (z_raw - OFF_Z) / 16384.0
            buf.append(z_g)

            if len(buf) > WINDOW_SIZE:
                buf.pop(0)

            if len(buf) == WINDOW_SIZE:
                w = np.array(buf, dtype=np.float32)
                # 94.ipynb: pencere-ici z-score (gravity offset + birim normalize)
                w = w - w.mean()
                s = w.std()

                # bypass: duz yol / hareketsizlik (ESP ile ayni)
                # arac duruyorsa veya yol cok duzse std cok dusuk cikar -> modele sokma
                if s < STD_BYPASS:
                    print(f"yol temiz   skor=0.000 (duz, std={s:.3f})", end="\r")
                else:
                    if s > 1e-6:
                        w = w / s
                    # global normalize
                    w = (w - MEAN_VAL) / STD_VAL
                    # quantize
                    q = np.round(w / in_scale + in_zp).clip(0, 255).astype(np.uint8)
                    q = q.reshape(1, WINDOW_SIZE, 1)
                    interp.set_tensor(inp["index"], q)
                    interp.invoke()
                    out = interp.get_tensor(outp["index"])
                    prob = (int(out[0][0]) - out_zp) * out_scale

                    if prob > POTHOLE_THRESHOLD:
                        print(f"*** CUKUR! skor={prob:.3f} ***")
                    else:
                        print(f"yol temiz   skor={prob:.3f}", end="\r")

            # 50Hz ornekleme
            dt = time.time() - t0
            if dt < SAMPLE_DT:
                time.sleep(SAMPLE_DT - dt)
    except KeyboardInterrupt:
        print("\nbitti")


if __name__ == "__main__":
    main()
