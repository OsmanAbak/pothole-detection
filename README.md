## 🎯 Proje Mimarisi

Sistemin asıl çalışan hali **Raspberry Pi 5** üzerindedir: kameradan **YOLOv8** ile görsel çukur tespiti,IMU'dan (MPU6050) gelen veriyle birleştirilir (sensor fusion) ve GPS ile harita üzerinde konumlandırılır.

Ek olarak, IMU tabanlı tespit modelinin **TinyML** ile mikrodenetleyici üzerinde çalışıp çalışamayacağı **Seeed XIAO ESP32-S3 Sense** üzerinde denenmiştir. Model int8 olarak kuantize edilip (~15 KB) karta gömülmüş, düşük güçlü bir cihazda uçta (edge) çıkarım yapılabilirliği test edilmiştir.

                 ┌─────────────────────────────────────────┐
                 │           Raspberry Pi 5 (Ana Sistem)   │
Kamera ──────→   │  YOLOv8                                 │

                 │   └─→ Sensor Fusion ─→ GPS ─→ Dashboard │

  IMU ─────────→ │  (MPU6050)                   / Harita   │

                 └─────────────────────────────────────────┘            
                 ┌─────────────────────────────────────────┐
IMU ─────────→   │   ESP32-S3 Sense (TinyML Denemesi)      │

                 │   int8 1D-CNN modeli (~15 KB) ile       │

                 │  mikrodenetleyici üstünde çıkarım testi │

                 └─────────────────────────────────────────┘
## ⚙️ İki Katman

- **Ana sistem — Raspberry Pi 5:** YOLOv8 kamera tespiti + IMU sensor fusion + GPS konumlandırma + dashboard. Sistemin tam çalışan hali burada.
- **TinyML denemesi — ESP32-S3 Sense:** IMU tabanlı 1D-CNN modelinin int8 olarak kuantize edilip mikrodenetleyiciye gömülmesi ve uçta çalıştırılabilirliğinin test edilmesi.
