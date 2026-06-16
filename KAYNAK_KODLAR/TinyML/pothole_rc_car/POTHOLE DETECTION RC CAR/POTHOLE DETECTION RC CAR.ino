/*
 *  Donanım:
 *    - XIAO ESP32S3 Sense (kamera + PSRAM dahili)
 *    - MPU6050  : SDA→D4(GPIO5), SCL→D5(GPIO6)
 *    - TC1508A  : IN1→D0(GPIO1), IN2→D1(GPIO2),
 *                 IN3→D2(GPIO3), IN4→D3(GPIO4)
 *    - SD Kart  : XIAO Sense dahili SD slot
 *
 *  Modeller:
 *    - IMU    : imu_model_data.h (Flash, ~25KB) — 2 sınıf
 *    - Kamera : /pothole_int8.tflite (SD→PSRAM, ~3.1MB)
 *
 *  FreeRTOS:
 *    - Core 0 : WiFi AP + HTTP WebServer
 *    - Core 1 : IMU task + Kamera task
 *
 *  WiFi AP : SSID=PotholeRC, Pass=12345678
 *  Dashboard: http://192.168.4.1
 */

// INCLUDES 
#include <Arduino.h>
#include <Wire.h>
#include <WiFi.h>
#include <WebServer.h>
#include <SD.h>
#include <FS.h>
#include "esp_camera.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "imu_model_data.h"

// KONFİGÜRASYON
#define WIFI_SSID           "PotholeRC"
#define WIFI_PASS           "12345678"

// Motor pinleri (TC1508A)
#define MOTOR_A_IN1         1    // D0 — Drive
#define MOTOR_A_IN2         2    // D1 — Drive
#define MOTOR_B_IN3         3    // D2 — Steer
#define MOTOR_B_IN4         4    // D3 — Steer
#define PWM_FREQ            1000
#define PWM_RES             8
#define MOTOR_SPEED         200

// MPU6050
#define MPU6050_ADDR        0x68
#define MPU6050_PWR_MGMT_1  0x6B
#define MPU6050_ACCEL_CFG   0x1C
#define MPU6050_DLPF_CFG    0x1A
#define MPU6050_ACCEL_OUT   0x3B
#define MPU_LSB_4G          8192.0f   // ±4g range (test kodundan)

// IMU Quantization parametreleri (test kodundan — çalışan)
#define INPUT_SCALE         0.07067392f
#define INPUT_ZERO_POINT    119
#define OUTPUT_SCALE        0.00390625f
#define OUTPUT_ZERO_POINT   0
#define MEAN_VAL           -0.021250f
#define STD_VAL             1.212046f
#define IMU_STD_BYPASS      0.25f     // Düz yol / hareketsizlik eşiği

// IMU
#define WINDOW_SIZE         60
#define SAMPLE_RATE_HZ      50
#define SAMPLE_DELAY_MS     (1000 / SAMPLE_RATE_HZ)
#define IMU_THRESHOLD       0.50f
#define IMU_ARENA_KB        48

// Kamera modeli
#define CAM_INPUT_W         192
#define CAM_INPUT_H         192
#define CAM_ARENA_KB        2048
#define CAM_THRESHOLD       0.50f
#define CAM_INTERVAL_MS     3000
#define CAM_NUM_DET         756

// Füzyon
#define FUSION_WINDOW_MS    5000

// SD
#define LOG_FILE            "/pothole_log.csv"

// LED
#define LED_PIN             21

// Snapshot PSRAM buffer (VGA JPEG için yeterli)
#define SNAP_BUF_SIZE       (200 * 1024)

// Bbox
#define MAX_BBOX            5
#define BBOX_COLOR          0xF800   // Kırmızı (RGB565)
#define BBOX_THICKNESS      3        // Piksel kalınlık

// XIAO ESP32S3 Sense kamera pinleri
#define PWDN_GPIO_NUM       -1
#define RESET_GPIO_NUM      -1
#define XCLK_GPIO_NUM       10
#define SIOD_GPIO_NUM       40
#define SIOC_GPIO_NUM       39
#define Y9_GPIO_NUM         48
#define Y8_GPIO_NUM         11
#define Y7_GPIO_NUM         12
#define Y6_GPIO_NUM         14
#define Y5_GPIO_NUM         16
#define Y4_GPIO_NUM         18
#define Y3_GPIO_NUM         17
#define Y2_GPIO_NUM         15
#define VSYNC_GPIO_NUM      38
#define HREF_GPIO_NUM       47
#define PCLK_GPIO_NUM       13

// BBOX STRUCT 
struct BBox {
    float cx, cy, w, h, conf;
};

//  GLOBAL DEĞİŞKENLER
WebServer server(80);

// IMU buffer
float    imu_window[WINDOW_SIZE];
float    imu_window_snapshot[WINDOW_SIZE];
int      imu_buf_idx  = 0;
bool     imu_buf_full = false;

// IMU kalibrasyon ofseti 
float    offset_z = 0.0f;

// TFLite — IMU
uint8_t  imu_arena[IMU_ARENA_KB * 1024];
const tflite::Model*      imu_tfl_model   = nullptr;
tflite::MicroInterpreter* imu_interpreter = nullptr;
TfLiteTensor* imu_input  = nullptr;
TfLiteTensor* imu_output = nullptr;

// TFLite — Kamera
uint8_t* cam_arena      = nullptr;
uint8_t* cam_model_buf  = nullptr;
size_t   cam_model_size = 0;
const tflite::Model*      cam_tfl_model   = nullptr;
tflite::MicroInterpreter* cam_interpreter = nullptr;
TfLiteTensor* cam_input  = nullptr;
TfLiteTensor* cam_output = nullptr;

// Bbox 
BBox              g_bboxes[MAX_BBOX];
int               g_bbox_count = 0;
SemaphoreHandle_t bbox_mutex;

// Snapshot buffer (PSRAM)
uint8_t*          g_snap_buf = nullptr;
size_t            g_snap_len = 0;
SemaphoreHandle_t snap_mutex;

// Sonuçlar
SemaphoreHandle_t result_mutex;
SemaphoreHandle_t sd_mutex;

volatile float    g_imu_score       = 0.0f;
volatile float    g_cam_score       = 0.0f;
volatile float    g_fusion_score    = 0.0f;
volatile bool     g_is_pothole      = false;
volatile bool     g_cam_ready       = false;
volatile uint32_t g_pothole_count   = 0;
volatile uint32_t g_imu_positive_ts = 0;
volatile uint32_t g_cam_positive_ts = 0;


volatile uint32_t g_imu_score_ts   = 0;
volatile uint32_t g_cam_score_ts   = 0;

TaskHandle_t imu_task_handle = NULL;
TaskHandle_t cam_task_handle = NULL;

// Motor state
volatile int g_drive_cmd = 0;
volatile int g_steer_cmd = 0;

//MPU6050
void mpu6050_write(uint8_t reg, uint8_t val) {
    Wire.beginTransmission(MPU6050_ADDR);
    Wire.write(reg); Wire.write(val);
    Wire.endTransmission(true);
}

bool mpu6050_init() {
    Wire.beginTransmission(MPU6050_ADDR);
    if (Wire.endTransmission(true) != 0) {
        Serial.println("MPU6050 I2C hatasi!"); return false;
    }
    mpu6050_write(MPU6050_PWR_MGMT_1, 0x00);   // Uyandır
    delay(100);
    mpu6050_write(MPU6050_ACCEL_CFG, 0x08);    // ±4g (test kodundan)
    mpu6050_write(MPU6050_DLPF_CFG,  0x04);    // 21Hz DLPF
    Serial.println("MPU6050 hazir (±4g).");
    return true;
}

// Ham Z okuması — kalibrasyon için (offset uygulanmaz)
float mpu6050_read_az_raw() {
    Wire.beginTransmission(MPU6050_ADDR);
    Wire.write(MPU6050_ACCEL_OUT);
    Wire.endTransmission(false);
    Wire.requestFrom((uint8_t)MPU6050_ADDR, (uint8_t)6, (uint8_t)true);
    int16_t ax = ((int16_t)Wire.read() << 8) | Wire.read();
    int16_t ay = ((int16_t)Wire.read() << 8) | Wire.read();
    int16_t az = ((int16_t)Wire.read() << 8) | Wire.read();
    (void)ax; (void)ay;
    return az / MPU_LSB_4G;   // ±4g → 8192 LSB
}

// Offset çıkarılmış Z — imu_task'ta kullanılır (durağanda ≈ 0)
float mpu6050_read_az() {
    return mpu6050_read_az_raw() - offset_z;
}

// FÜZYON 
bool check_fusion() {
    uint32_t now = millis();
    bool imu_ok = (g_imu_positive_ts > 0) && (now - g_imu_positive_ts < FUSION_WINDOW_MS);
    bool cam_ok = (g_cam_positive_ts > 0) && (now - g_cam_positive_ts < FUSION_WINDOW_MS);
    return imu_ok && cam_ok;
}

float calc_fusion_score() {
    return constrain(g_imu_score * 0.4f + g_cam_score * 0.6f, 0.0f, 1.0f);
}

//  MOTOR 
void motors_init() {
    bool ok1 = ledcAttach(MOTOR_A_IN1, PWM_FREQ, PWM_RES);
    bool ok2 = ledcAttach(MOTOR_A_IN2, PWM_FREQ, PWM_RES);
    bool ok3 = ledcAttach(MOTOR_B_IN3, PWM_FREQ, PWM_RES);
    bool ok4 = ledcAttach(MOTOR_B_IN4, PWM_FREQ, PWM_RES);
    Serial.printf("[MOTOR] ledcAttach: IN1=%d IN2=%d IN3=%d IN4=%d\n",
        ok1, ok2, ok3, ok4);
    ledcWrite(MOTOR_A_IN1, 0); ledcWrite(MOTOR_A_IN2, 0);
    ledcWrite(MOTOR_B_IN3, 0); ledcWrite(MOTOR_B_IN4, 0);

    Serial.println("[MOTOR] Test: 0.5sn ileri...");
    ledcWrite(MOTOR_A_IN1, MOTOR_SPEED);
    delay(500);
    ledcWrite(MOTOR_A_IN1, 0);
    Serial.println("[MOTOR] Test bitti.");
    Serial.println("[MOTOR] Init tamam.");
}

void motor_apply() {
    if (g_drive_cmd == 1) {
        ledcWrite(MOTOR_A_IN1, MOTOR_SPEED); ledcWrite(MOTOR_A_IN2, 0);
    } else if (g_drive_cmd == 2) {
        ledcWrite(MOTOR_A_IN1, 0); ledcWrite(MOTOR_A_IN2, MOTOR_SPEED);
    } else {
        ledcWrite(MOTOR_A_IN1, 0); ledcWrite(MOTOR_A_IN2, 0);
    }
    if (g_steer_cmd == 3) {
        ledcWrite(MOTOR_B_IN3, 0); ledcWrite(MOTOR_B_IN4, MOTOR_SPEED);
    } else if (g_steer_cmd == 4) {
        ledcWrite(MOTOR_B_IN3, MOTOR_SPEED); ledcWrite(MOTOR_B_IN4, 0);
    } else {
        ledcWrite(MOTOR_B_IN3, 0); ledcWrite(MOTOR_B_IN4, 0);
    }
}

void motor_drive(int cmd) {
    switch (cmd) {
        case 1: g_drive_cmd = 1; break;
        case 2: g_drive_cmd = 2; break;
        case 3: g_steer_cmd = 3; break;
        case 4: g_steer_cmd = 4; break;
        case 5: g_drive_cmd = 0; break;
        case 6: g_steer_cmd = 0; break;
        case 0: default: g_drive_cmd = 0; g_steer_cmd = 0; break;
    }
    motor_apply();
    Serial.printf("[MOTOR] cmd=%d drive=%d steer=%d\n", cmd, g_drive_cmd, g_steer_cmd);
}

// SD 
void sd_init_log() {
    if (!SD.exists(LOG_FILE)) {
        File f = SD.open(LOG_FILE, FILE_WRITE);
        if (f) {
            f.println("no,timestamp_ms,imu_pct,cam_pct,fusion_pct,"
                      "jpg_file,imu_file,"
                      "bbox_cx,bbox_cy,bbox_w,bbox_h,bbox_conf");
            f.close();
        }
    }
}

// BBOX ÇİZİM (RGB565)
void draw_hline(uint16_t* buf, int fw, int fh,
                int x0, int x1, int y, uint16_t color) {
    if (y < 0 || y >= fh) return;
    for (int x = max(0, x0); x <= min(x1, fw - 1); x++)
        buf[y * fw + x] = color;
}

void draw_vline(uint16_t* buf, int fw, int fh,
                int x, int y0, int y1, uint16_t color) {
    if (x < 0 || x >= fw) return;
    for (int y = max(0, y0); y <= min(y1, fh - 1); y++)
        buf[y * fw + x] = color;
}

void draw_bbox_rect(uint16_t* buf, int fw, int fh,
                    int x0, int y0, int x1, int y1, uint16_t color) {
    for (int t = 0; t < BBOX_THICKNESS; t++) {
        draw_hline(buf, fw, fh, x0, x1, y0 + t, color);
        draw_hline(buf, fw, fh, x0, x1, y1 - t, color);
        draw_vline(buf, fw, fh, x0 + t, y0, y1, color);
        draw_vline(buf, fw, fh, x1 - t, y0, y1, color);
    }
}

//  KAMERA DONANIM (RGB565) 
bool camera_init_rgb() {
    camera_config_t cfg;
    cfg.ledc_channel = LEDC_CHANNEL_0; cfg.ledc_timer = LEDC_TIMER_0;
    cfg.pin_d0=Y2_GPIO_NUM; cfg.pin_d1=Y3_GPIO_NUM;
    cfg.pin_d2=Y4_GPIO_NUM; cfg.pin_d3=Y5_GPIO_NUM;
    cfg.pin_d4=Y6_GPIO_NUM; cfg.pin_d5=Y7_GPIO_NUM;
    cfg.pin_d6=Y8_GPIO_NUM; cfg.pin_d7=Y9_GPIO_NUM;
    cfg.pin_xclk=XCLK_GPIO_NUM; cfg.pin_pclk=PCLK_GPIO_NUM;
    cfg.pin_vsync=VSYNC_GPIO_NUM; cfg.pin_href=HREF_GPIO_NUM;
    cfg.pin_sccb_sda=SIOD_GPIO_NUM; cfg.pin_sccb_scl=SIOC_GPIO_NUM;
    cfg.pin_pwdn=PWDN_GPIO_NUM; cfg.pin_reset=RESET_GPIO_NUM;
    cfg.xclk_freq_hz = 20000000;
    cfg.pixel_format = PIXFORMAT_RGB565;
    cfg.frame_size   = FRAMESIZE_QVGA;   // 320x240
    cfg.jpeg_quality = 12;
    cfg.fb_count     = 1;
    cfg.fb_location  = CAMERA_FB_IN_PSRAM;
    cfg.grab_mode    = CAMERA_GRAB_WHEN_EMPTY;
    return esp_camera_init(&cfg) == ESP_OK;
}

//  KAMERA MODELİ SD → PSRAM 
bool load_camera_model() {
    File f = SD.open("/pothole_int8.tflite");
    if (!f) { Serial.println("SD: pothole_int8.tflite bulunamadi!"); return false; }
    cam_model_size = f.size();
    Serial.printf("Kamera modeli: %.1f KB\n", cam_model_size / 1024.0f);
    cam_model_buf = (uint8_t*)heap_caps_aligned_alloc(16, cam_model_size,
                        MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!cam_model_buf) { Serial.println("PSRAM yetersiz!"); f.close(); return false; }
    size_t r = f.read(cam_model_buf, cam_model_size);
    f.close();
    if (r != cam_model_size) { Serial.println("Model okuma hatasi!"); return false; }
    cam_tfl_model = tflite::GetModel(cam_model_buf);
    if (cam_tfl_model->version() != TFLITE_SCHEMA_VERSION) {
        Serial.println("Kamera modeli sema uyumsuz!"); return false;
    }
    Serial.println("Kamera modeli PSRAM'a yuklendi.");
    return true;
}

// KAMERA INTERPRETER 
bool init_camera_interpreter() {
    cam_arena = (uint8_t*)heap_caps_aligned_alloc(16, CAM_ARENA_KB * 1024,
                    MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!cam_arena) { Serial.println("Kamera arena PSRAM hatasi!"); return false; }

    static tflite::MicroMutableOpResolver<16> r;
    r.AddConv2D(); r.AddDepthwiseConv2D(); r.AddReshape(); r.AddSoftmax();
    r.AddMaxPool2D(); r.AddPad(); r.AddAdd(); r.AddMul();
    r.AddQuantize(); r.AddDequantize(); r.AddConcatenation();
    r.AddResizeNearestNeighbor(); r.AddLogistic(); r.AddStridedSlice();
    r.AddTranspose(); r.AddSub();

    static tflite::MicroInterpreter interp(
        cam_tfl_model, r, cam_arena, CAM_ARENA_KB * 1024);
    cam_interpreter = &interp;

    if (cam_interpreter->AllocateTensors() != kTfLiteOk) {
        Serial.println("Kamera tensor tahsis hatasi!"); return false;
    }
    cam_input  = cam_interpreter->input(0);
    cam_output = cam_interpreter->output(0);

    Serial.printf("Kamera interpreter hazir. Input:[%d,%d,%d,%d] dtype=%d\n",
        cam_input->dims->data[0], cam_input->dims->data[1],
        cam_input->dims->data[2], cam_input->dims->data[3],
        cam_input->type);
    Serial.printf("Output shape: [%d,%d,%d]\n",
        cam_output->dims->data[0],
        cam_output->dims->data[1],
        cam_output->dims->data[2]);
    return true;
}

//IMU INTERPRETER 
bool init_imu_interpreter() {
    imu_tfl_model = tflite::GetModel(imu_model_data);
    if (imu_tfl_model->version() != TFLITE_SCHEMA_VERSION) {
        Serial.println("IMU modeli sema uyumsuz!"); return false;
    }

    static tflite::MicroMutableOpResolver<16> r;
    r.AddConv2D(); r.AddDepthwiseConv2D(); r.AddDequantize();
    r.AddFullyConnected(); r.AddMaxPool2D(); r.AddQuantize();
    r.AddReshape(); r.AddSoftmax(); r.AddMul(); r.AddExpandDims();
    r.AddAdd(); r.AddMean(); r.AddPad(); r.AddStridedSlice();
    r.AddConcatenation(); r.AddLogistic();

    static tflite::MicroInterpreter interp(
        imu_tfl_model, r, imu_arena, IMU_ARENA_KB * 1024);
    imu_interpreter = &interp;

    if (imu_interpreter->AllocateTensors() != kTfLiteOk) {
        Serial.println("IMU tensor tahsis hatasi!"); return false;
    }
    imu_input  = imu_interpreter->input(0);
    imu_output = imu_interpreter->output(0);
    Serial.println("IMU interpreter hazir.");
    Serial.printf("IMU input dtype=%d output dtype=%d\n",
        imu_input->type, imu_output->type);
    return true;
}

// IMU INFERENCE 
float run_imu_inference() {

    // ── 1. Lokal normalizasyon (pencere içi mean/std) ─────────
    float local_mean = 0.0f;
    for (int i = 0; i < WINDOW_SIZE; i++) local_mean += imu_window[i];
    local_mean /= WINDOW_SIZE;

    float tmp[WINDOW_SIZE];
    float local_std = 0.0f;
    for (int i = 0; i < WINDOW_SIZE; i++) {
        tmp[i] = imu_window[i] - local_mean;
        local_std += tmp[i] * tmp[i];
    }
    local_std = sqrtf(local_std / WINDOW_SIZE);

    //  Bypass: düz yol / hareketsizlik filtresi
    if (local_std < IMU_STD_BYPASS) {
        Serial.printf("[IMU Bypass] Normal/Düz yol (std=%.4f < %.2f)\n",
            local_std, IMU_STD_BYPASS);
        return 0.0f;
    }

    // Lokal std ile normalize et
    for (int i = 0; i < WINDOW_SIZE; i++) tmp[i] /= local_std;

    // ── 2. Global normalizasyon + quantize ────────────────────
    for (int i = 0; i < WINDOW_SIZE; i++) {
        float normalized = (tmp[i] - MEAN_VAL) / STD_VAL;
        int32_t q = (int32_t)(normalized / INPUT_SCALE) + INPUT_ZERO_POINT;
        q = constrain(q, 0, 255);
        imu_input->data.uint8[i] = (uint8_t)q;
    }

    // Inference 
    unsigned long t0 = millis();
    if (imu_interpreter->Invoke() != kTfLiteOk) {
        Serial.println("[IMU] Invoke hatasi!");
        return 0.0f;
    }
    unsigned long dt = millis() - t0;

    //  Output dequantize 
    uint8_t raw_out = imu_output->data.uint8[0];
    float score = (raw_out - OUTPUT_ZERO_POINT) * OUTPUT_SCALE;
    score = constrain(score, 0.0f, 1.0f);

    Serial.printf("[IMU] %lums | score=%.3f (%s)\n",
        dt, score, score > IMU_THRESHOLD ? "CUKUR!" : "Normal");

    return score;
}

//  IoU HESAPLAMA (NMS için) 
float calc_iou(BBox& a, BBox& b) {
    float x0 = max(a.cx - a.w/2.0f, b.cx - b.w/2.0f);
    float y0 = max(a.cy - a.h/2.0f, b.cy - b.h/2.0f);
    float x1 = min(a.cx + a.w/2.0f, b.cx + b.w/2.0f);
    float y1 = min(a.cy + a.h/2.0f, b.cy + b.h/2.0f);
    float iw = max(0.0f, x1-x0);
    float ih = max(0.0f, y1-y0);
    float inter = iw * ih;
    float uni = a.w*a.h + b.w*b.h - inter;
    return (uni <= 0.0f) ? 0.0f : inter/uni;
}

// KAMERA INFERENCE 
float run_camera_inference() {
    camera_fb_t* fb = esp_camera_fb_get();
    if (!fb) { Serial.println("Frame alinamadi!"); return 0.0f; }

    int expected = fb->width * fb->height * 2;
    if ((int)fb->len != expected) {
        Serial.printf("[CAM] Bozuk frame! beklenen=%d gelen=%d, atlaniyor...\n",
            expected, fb->len);
        esp_camera_fb_return(fb);
        return 0.0f;
    }

    int sw = fb->width, sh = fb->height;
    uint16_t* src = (uint16_t*)fb->buf;

    for (int y = 0; y < CAM_INPUT_H; y++) {
        for (int x = 0; x < CAM_INPUT_W; x++) {
            uint16_t px = src[(y * sh / CAM_INPUT_H) * sw + (x * sw / CAM_INPUT_W)];
            px = (px >> 8) | (px << 8);
            uint8_t r = ((px >> 11) & 0x1F) << 3;
            uint8_t g = ((px >> 5)  & 0x3F) << 2;
            uint8_t b = (px & 0x1F) << 3;
            int idx = (y * CAM_INPUT_W + x) * 3;
            cam_input->data.uint8[idx]   = r;
            cam_input->data.uint8[idx+1] = g;
            cam_input->data.uint8[idx+2] = b;
        }
    }

    Serial.printf("[INPUT DBG] ilk 5: %u %u %u %u %u\n",
        cam_input->data.uint8[0], cam_input->data.uint8[1],
        cam_input->data.uint8[2], cam_input->data.uint8[3],
        cam_input->data.uint8[4]);

    esp_camera_fb_return(fb);

    TfLiteStatus invoke_status = cam_interpreter->Invoke();
    if (invoke_status != kTfLiteOk) {
        Serial.println("[CAM HATA] Invoke basarisiz!");
        return 0.0f;
    }

    int num_det = cam_output->dims->data[2];

    Serial.printf("[CAM DBG] out type=%d scale=%.6f zp=%d bytes=%d\n",
        cam_output->type,
        cam_output->params.scale,
        cam_output->params.zero_point,
        cam_output->bytes);
    Serial.print("[CAM DBG] row4 raw[0..4]: ");
    for (int i = 0; i < min(5, num_det); i++) {
        if (cam_output->type == kTfLiteInt8)
            Serial.printf("%d ", cam_output->data.int8[4 * num_det + i]);
        else if (cam_output->type == kTfLiteUInt8)
            Serial.printf("%u ", cam_output->data.uint8[4 * num_det + i]);
        else
            Serial.printf("%.3f ", cam_output->data.f[4 * num_det + i]);
    }
    Serial.println();

    const float OUT_SCALE = 1.3158f;
    auto get_val = [&](int row, int col) -> float {
        int idx = row * num_det + col;
        return ((float)cam_output->data.uint8[idx]) * OUT_SCALE;
    };

    auto sigmoid = [](float x) -> float {
        return 1.0f / (1.0f + expf(-x));
    };

    float raw_max = get_val(4, 0);
    float raw_min = raw_max;
    for (int i = 1; i < num_det; i++) {
        float v = get_val(4, i);
        if (v > raw_max) raw_max = v;
        if (v < raw_min) raw_min = v;
    }
    Serial.printf("[CAM DBG] dequant row4: min=%.4f max=%.4f → sigmoid_max=%.4f\n",
        raw_min, raw_max, sigmoid(raw_max));

    BBox* tmp        = (BBox*)ps_malloc(CAM_NUM_DET * sizeof(BBox));
    bool* suppressed = (bool*)ps_malloc(CAM_NUM_DET * sizeof(bool));
    if (!tmp || !suppressed) {
        if (tmp) free(tmp);
        if (suppressed) free(suppressed);
        Serial.println("[CAM] NMS bellek hatasi!");
        return 0.0f;
    }
    memset(suppressed, 0, CAM_NUM_DET * sizeof(bool));

    int    tmp_cnt  = 0;
    float  max_conf = 0.0f;

    for (int i = 0; i < num_det; i++) {
        float conf = get_val(4, i);
        if (conf > max_conf) max_conf = conf;
        if (conf > CAM_THRESHOLD && tmp_cnt < CAM_NUM_DET) {
            tmp[tmp_cnt++] = {
                get_val(0, i) / (float)CAM_INPUT_W,
                get_val(1, i) / (float)CAM_INPUT_H,
                get_val(2, i) / (float)CAM_INPUT_W,
                get_val(3, i) / (float)CAM_INPUT_H,
                conf
            };
        }
    }

    for (int i = 0; i < tmp_cnt - 1; i++)
        for (int j = i+1; j < tmp_cnt; j++)
            if (tmp[j].conf > tmp[i].conf) {
                BBox t = tmp[i]; tmp[i] = tmp[j]; tmp[j] = t;
            }

    BBox  nms_bboxes[MAX_BBOX];
    int   nms_cnt = 0;
    for (int i = 0; i < tmp_cnt && nms_cnt < MAX_BBOX; i++) {
        if (suppressed[i]) continue;
        nms_bboxes[nms_cnt++] = tmp[i];
        for (int j = i+1; j < tmp_cnt; j++)
            if (!suppressed[j] && calc_iou(tmp[i], tmp[j]) > 0.45f)
                suppressed[j] = true;
    }

    free(tmp);
    free(suppressed);

    if (xSemaphoreTake(bbox_mutex, pdMS_TO_TICKS(10)) == pdTRUE) {
        memcpy(g_bboxes, nms_bboxes, sizeof(BBox) * nms_cnt);
        g_bbox_count = nms_cnt;
        xSemaphoreGive(bbox_mutex);
    }

    Serial.printf("[CAM] %d bbox (max_conf=%.3f)\n", nms_cnt, max_conf);
    return constrain(max_conf, 0.0f, 1.0f);
}

//  SNAPSHOT: RGB565 → BBOX ÇİZ → JPEG → SD + PSRAM 
void capture_snapshot(uint32_t no, float imu_s, float cam_s, float fuz_s,
                      BBox* bboxes, int bbox_cnt) {
    if (xSemaphoreTake(sd_mutex, pdMS_TO_TICKS(1000)) != pdTRUE) return;

    char jpg_name[32], imu_name[32];
    snprintf(jpg_name, sizeof(jpg_name), "/pothole_%03lu.jpg", no);
    snprintf(imu_name, sizeof(imu_name), "/pothole_%03lu_imu.txt", no);

    camera_fb_t* fb = esp_camera_fb_get();
    if (!fb) {
        Serial.println("[SNAP] Frame alinamadi!");
        xSemaphoreGive(sd_mutex);
        return;
    }

    int fw = fb->width;
    int fh = fb->height;
    uint16_t* pixels = (uint16_t*)fb->buf;

    for (int b = 0; b < bbox_cnt; b++) {
        int x0 = (int)((bboxes[b].cx - bboxes[b].w / 2.0f) * fw);
        int y0 = (int)((bboxes[b].cy - bboxes[b].h / 2.0f) * fh);
        int x1 = (int)((bboxes[b].cx + bboxes[b].w / 2.0f) * fw);
        int y1 = (int)((bboxes[b].cy + bboxes[b].h / 2.0f) * fh);
        x0 = constrain(x0, 0, fw - 1);
        y0 = constrain(y0, 0, fh - 1);
        x1 = constrain(x1, 0, fw - 1);
        y1 = constrain(y1, 0, fh - 1);
        draw_bbox_rect(pixels, fw, fh, x0, y0, x1, y1, BBOX_COLOR);
        Serial.printf("[SNAP] BBox #%d: (%d,%d)-(%d,%d) conf=%.2f\n",
            b, x0, y0, x1, y1, bboxes[b].conf);
    }

    uint8_t* jpg_buf = nullptr;
    size_t   jpg_len = 0;
    bool jpg_ok = frame2jpg(fb, 85, &jpg_buf, &jpg_len);
    esp_camera_fb_return(fb);

    if (!jpg_ok || !jpg_buf) {
        Serial.println("[SNAP] JPEG donusum hatasi!");
        xSemaphoreGive(sd_mutex);
        return;
    }
    Serial.printf("[SNAP] JPEG: %.1f KB\n", jpg_len / 1024.0f);

    File jf = SD.open(jpg_name, FILE_WRITE);
    if (jf) {
        jf.write(jpg_buf, jpg_len);
        jf.close();
        Serial.printf("[SNAP] SD: %s\n", jpg_name);
    }

    if (xSemaphoreTake(snap_mutex, pdMS_TO_TICKS(200)) == pdTRUE) {
        size_t copy_len = min(jpg_len, (size_t)SNAP_BUF_SIZE);
        memcpy(g_snap_buf, jpg_buf, copy_len);
        g_snap_len = copy_len;
        xSemaphoreGive(snap_mutex);
    }

    free(jpg_buf);

    float best_cx = 0, best_cy = 0, best_bw = 0, best_bh = 0, best_conf = 0;
    for (int b = 0; b < bbox_cnt; b++) {
        if (bboxes[b].conf > best_conf) {
            best_cx   = bboxes[b].cx;
            best_cy   = bboxes[b].cy;
            best_bw   = bboxes[b].w;
            best_bh   = bboxes[b].h;
            best_conf = bboxes[b].conf;
        }
    }

    File fc = SD.open(LOG_FILE, FILE_APPEND);
    if (fc) {
        fc.printf("%lu,%lu,%.1f,%.1f,%.1f,%s,%s,%.4f,%.4f,%.4f,%.4f,%.4f\n",
            no, millis(),
            imu_s * 100.0f, cam_s * 100.0f, fuz_s * 100.0f,
            jpg_name, imu_name,
            best_cx, best_cy, best_bw, best_bh, best_conf);
        fc.close();
    }

    File fi = SD.open(imu_name, FILE_WRITE);
    if (fi) {
        fi.printf("# Cukur #%lu | Timestamp: %lu ms\n", no, millis());
        fi.printf("# IMU:%.1f%% CAM:%.1f%% FUZYON:%.1f%%\n",
            imu_s * 100.0f, cam_s * 100.0f, fuz_s * 100.0f);
        fi.printf("# BBox sayisi: %d\n", bbox_cnt);
        for (int b = 0; b < bbox_cnt; b++)
            fi.printf("# bbox%d: cx=%.4f cy=%.4f w=%.4f h=%.4f conf=%.4f\n",
                b, bboxes[b].cx, bboxes[b].cy,
                   bboxes[b].w,  bboxes[b].h, bboxes[b].conf);
        fi.println("# index,az_m_s2");
        for (int i = 0; i < WINDOW_SIZE; i++)
            fi.printf("%d,%.4f\n", i, imu_window_snapshot[i]);
        fi.close();
        Serial.printf("[SNAP] IMU: %s\n", imu_name);
    }

    xSemaphoreGive(sd_mutex);
}

//  FÜZYON SONUÇ İŞLEME 
void process_fusion_result() {
    bool pothole = check_fusion();
    g_fusion_score = calc_fusion_score();

    if (pothole && !g_is_pothole) {
        g_is_pothole = true;
        g_pothole_count++;
        uint32_t no = g_pothole_count;
        float is = g_imu_score, cs = g_cam_score, fs = g_fusion_score;
        memcpy(imu_window_snapshot, imu_window, sizeof(imu_window));

        BBox snap_bboxes[MAX_BBOX];
        int  snap_bbox_cnt = 0;
        if (xSemaphoreTake(bbox_mutex, pdMS_TO_TICKS(10)) == pdTRUE) {
            memcpy(snap_bboxes, g_bboxes, sizeof(BBox) * g_bbox_count);
            snap_bbox_cnt = g_bbox_count;
            xSemaphoreGive(bbox_mutex);
        }

        xSemaphoreGive(result_mutex);

        digitalWrite(LED_PIN, HIGH);
        Serial.printf("CUKUR #%lu | IMU=%.1f%% CAM=%.1f%% FUZ=%.1f%% BBOX=%d\n",
            no, is * 100.0f, cs * 100.0f, fs * 100.0f, snap_bbox_cnt);

        capture_snapshot(no, is, cs, fs, snap_bboxes, snap_bbox_cnt);
        return;
    }

    if (!pothole) {
        g_is_pothole   = false;
        g_fusion_score = calc_fusion_score();
        digitalWrite(LED_PIN, LOW);
    }
    xSemaphoreGive(result_mutex);
}

// IMU TASK (Core 1) 
void imu_task(void* param) {
    Serial.println("IMU Task basladi.");
    while (true) {
        unsigned long t = millis();

        float az = mpu6050_read_az();   // offset_z çıkarılmış Z

        if (imu_buf_idx < 5) {
            Serial.printf("[IMU DBG] az_net=%.4f\n", az);
        }

        imu_window[imu_buf_idx++] = az;

        if (imu_buf_idx >= WINDOW_SIZE) {
            imu_buf_idx  = 0;
            imu_buf_full = true;
        }

        if (imu_buf_full) {
            float imu_s = run_imu_inference();

            xSemaphoreTake(result_mutex, portMAX_DELAY);

            //v4.5: IMU skor LATCH 
            // Bypass filtresi pencereyi hemen 0'a düşürdüğü için
            // anlık skor dashboard polling'inde kaçıyordu.
            // Yüksek skoru FUSION_WINDOW_MS boyunca ekranda tut.
            if (imu_s > IMU_THRESHOLD) {
                g_imu_score       = imu_s;
                g_imu_score_ts    = millis();
                g_imu_positive_ts = millis();
            } else if (millis() - g_imu_score_ts > FUSION_WINDOW_MS) {
                // Hold süresi doldu → skorun düşmesine izin ver
                g_imu_score = imu_s;
            }
            // aksi halde g_imu_score latch'li yüksek kalır

            process_fusion_result();

            memmove(imu_window, imu_window + WINDOW_SIZE / 2,
                    (WINDOW_SIZE / 2) * sizeof(float));
            imu_buf_idx = WINDOW_SIZE / 2;
        }

        unsigned long el = millis() - t;
        if (el < SAMPLE_DELAY_MS) vTaskDelay(pdMS_TO_TICKS(SAMPLE_DELAY_MS - el));
    }
}

// KAMERA TASK (Core 1) 
void cam_task(void* param) {
    Serial.println("Kamera Task basladi.");
    uint32_t last = 0;
    while (true) {
        if (millis() - last >= CAM_INTERVAL_MS) {
            last = millis();
            Serial.println("[CAM] Inference basliyor...");
            float cam_s = run_camera_inference();
            Serial.printf("[CAM] %.1f%% (%lu ms)\n", cam_s * 100.0f, millis() - last);

            xSemaphoreTake(result_mutex, portMAX_DELAY);
            g_cam_ready = true;

            // v4.5: Kamera skor LATCH 
            // Kamera ~5sn'de bir çalışıyor; arada skor 0'a
            // düşüyordu. Yüksek skoru FUSION_WINDOW_MS tut.
            if (cam_s > CAM_THRESHOLD) {
                g_cam_score       = cam_s;
                g_cam_score_ts    = millis();
                g_cam_positive_ts = millis();
            } else if (millis() - g_cam_score_ts > FUSION_WINDOW_MS) {
                // Hold süresi doldu → skorun düşmesine izin ver
                g_cam_score = cam_s;
            }
            // aksi halde g_cam_score latch'li yüksek kalır

            process_fusion_result();
        }
        vTaskDelay(pdMS_TO_TICKS(100));
    }
}

//  HTML DASHBOARD
const char DASHBOARD_HTML[] PROGMEM = R"rawhtml(
<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>Pothole RC Car</title>
<style>
  @import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Exo+2:wght@300;600;800&display=swap');
  :root{--bg:#0a0c10;--surface:#12161e;--border:#1e2530;--accent:#00e5ff;
    --warn:#ff4d4d;--ok:#00e676;--dim:#4a5568;--text:#e2e8f0;
    --mono:'Share Tech Mono',monospace;--sans:'Exo 2',sans-serif}
  *{margin:0;padding:0;box-sizing:border-box}
  body{background:var(--bg);color:var(--text);font-family:var(--sans);
    min-height:100vh;padding:16px;overflow-x:hidden}
  body::before{content:'';position:fixed;inset:0;
    background-image:linear-gradient(rgba(0,229,255,.03) 1px,transparent 1px),
      linear-gradient(90deg,rgba(0,229,255,.03) 1px,transparent 1px);
    background-size:40px 40px;pointer-events:none;z-index:0}
  .wrap{position:relative;z-index:1;max-width:700px;margin:0 auto}
  header{display:flex;align-items:center;gap:12px;margin-bottom:20px;
    padding-bottom:16px;border-bottom:1px solid var(--border)}
  .logo{width:40px;height:40px;background:var(--accent);border-radius:8px;
    display:flex;align-items:center;justify-content:center;font-size:22px}
  header h1{font-size:1.4rem;font-weight:800;letter-spacing:-.5px}
  header h1 span{color:var(--accent)}
  .dot{width:8px;height:8px;border-radius:50%;background:var(--ok);
    margin-left:auto;box-shadow:0 0 8px var(--ok);animation:pulse 2s infinite}
  @keyframes pulse{0%,100%{opacity:1}50%{opacity:.4}}
  #alert{background:rgba(255,77,77,.15);border:1px solid var(--warn);
    border-radius:10px;padding:12px 16px;margin-bottom:16px;
    display:none;align-items:center;gap:10px}
  #alert.show{display:flex;animation:flash .5s ease}
  @keyframes flash{0%,100%{opacity:1}50%{opacity:.2}}
  #alert .icon{font-size:1.5rem}
  #alert .msg{font-weight:600;font-size:1rem;color:var(--warn)}
  .scores{display:grid;grid-template-columns:1fr 1fr 1fr;gap:10px;margin-bottom:16px}
  .card{background:var(--surface);border:1px solid var(--border);border-radius:12px;
    padding:14px 12px;text-align:center;position:relative;overflow:hidden;transition:border-color .3s}
  .card::before{content:'';position:absolute;top:0;left:0;right:0;height:2px;
    background:var(--accent);opacity:.4}
  .card.danger{border-color:var(--warn)}
  .card.danger::before{background:var(--warn);opacity:1}
  .clabel{font-size:.65rem;font-weight:600;letter-spacing:1.5px;text-transform:uppercase;
    color:var(--dim);margin-bottom:8px}
  .cval{font-family:var(--mono);font-size:1.8rem;color:var(--accent);transition:color .3s;line-height:1}
  .card.danger .cval{color:var(--warn)}
  .cbar{height:3px;background:var(--border);border-radius:2px;margin-top:8px;overflow:hidden}
  .cbarf{height:100%;background:var(--accent);border-radius:2px;
    transition:width .4s ease,background .3s;width:0%}
  .card.danger .cbarf{background:var(--warn)}
  .win-box{background:var(--surface);border:1px solid var(--border);border-radius:12px;
    padding:12px 16px;margin-bottom:16px;display:flex;align-items:center;justify-content:space-between}
  .win-item{text-align:center;flex:1}
  .win-label{font-size:.6rem;letter-spacing:1.5px;color:var(--dim);
    text-transform:uppercase;margin-bottom:4px}
  .win-val{font-family:var(--mono);font-size:.95rem;transition:color .3s}
  .win-val.active{color:var(--ok)}
  .win-val.inactive{color:var(--dim)}
  .win-val.counting{color:var(--accent)}
  .win-sep{color:var(--border);padding:0 8px;font-size:1.2rem}
  #sbar{background:var(--surface);border:1px solid var(--border);border-radius:12px;
    padding:14px 16px;margin-bottom:16px;display:flex;align-items:center;
    justify-content:space-between;transition:border-color .3s,background .3s}
  #sbar.danger{border-color:var(--warn);background:rgba(255,77,77,.08)}
  .stlbl{font-size:.65rem;letter-spacing:1.5px;color:var(--dim);text-transform:uppercase}
  .sttxt{font-size:1.1rem;font-weight:600;margin-top:2px}
  #sbar.danger .sttxt{color:var(--warn)}
  .counter{text-align:right}
  .cnum{font-family:var(--mono);font-size:2rem;color:var(--accent);line-height:1}
  .cnlbl{font-size:.65rem;color:var(--dim);letter-spacing:1px;text-transform:uppercase}
  .snap-box{background:var(--surface);border:1px solid var(--border);
    border-radius:12px;padding:14px;margin-bottom:16px}
  .snap-header{display:flex;align-items:center;justify-content:space-between;margin-bottom:10px}
  .sec-title{font-size:.65rem;letter-spacing:2px;color:var(--dim);text-transform:uppercase}
  .snap-badge{font-family:var(--mono);font-size:.7rem;color:var(--accent);
    background:rgba(0,229,255,.1);border:1px solid rgba(0,229,255,.3);
    border-radius:4px;padding:2px 8px}
  .snap-badge.none{color:var(--dim);background:transparent;border-color:var(--border)}
  .snap-wrap{position:relative;width:100%;border-radius:8px;overflow:hidden;
    background:#000;aspect-ratio:4/3;
    display:flex;align-items:center;justify-content:center}
  .snap-wrap img{width:100%;height:100%;object-fit:contain;display:block}
  .snap-wrap.border-danger{outline:2px solid var(--warn);
    box-shadow:0 0 20px rgba(255,77,77,.3)}
  #snap-placeholder{position:absolute;inset:0;display:flex;flex-direction:column;
    align-items:center;justify-content:center;gap:8px;pointer-events:none}
  #snap-placeholder .ph-icon{font-size:2.5rem;opacity:.3}
  #snap-placeholder .ph-txt{font-size:.75rem;color:var(--dim);text-align:center;line-height:1.6}
  #snap-loading{position:absolute;inset:0;background:rgba(10,12,16,.7);
    display:none;align-items:center;justify-content:center;
    font-family:var(--mono);font-size:.8rem;color:var(--accent)}
  #snap-loading.show{display:flex}
  .snap-meta{margin-top:8px;font-family:var(--mono);font-size:.7rem;
    color:var(--dim);display:flex;gap:12px;flex-wrap:wrap}
  .snap-meta span{color:var(--accent)}
  .snap-hint{margin-top:6px;font-size:.65rem;color:var(--dim);font-family:var(--mono)}
  .controls{background:var(--surface);border:1px solid var(--border);
    border-radius:12px;padding:16px;margin-bottom:16px}
  .dpad{display:grid;
    grid-template-areas:". up ." "left stop right" ". down .";
    grid-template-columns:1fr 1fr 1fr;gap:6px;max-width:200px;margin:0 auto}
  .btn{background:#1a2030;border:1px solid var(--border);border-radius:8px;
    color:var(--text);font-family:var(--sans);font-size:1.2rem;padding:14px;
    cursor:pointer;transition:all .1s;user-select:none;-webkit-user-select:none;
    touch-action:manipulation;display:flex;align-items:center;justify-content:center}
  .btn:active{background:var(--accent);color:#000;border-color:var(--accent);transform:scale(.95)}
  .bu{grid-area:up}.bl{grid-area:left}
  .bs{grid-area:stop;background:rgba(255,77,77,.1);border-color:rgba(255,77,77,.3)}
  .bs:active{background:var(--warn)!important;color:#000!important;border-color:var(--warn)!important}
  .br{grid-area:right}.bd{grid-area:down}
  .wasd{text-align:center;font-size:.7rem;color:var(--dim);margin-top:10px;font-family:var(--mono)}
  .log-box{background:var(--surface);border:1px solid var(--border);
    border-radius:12px;padding:14px;margin-bottom:16px}
  #log-list{list-style:none;font-family:var(--mono);font-size:.75rem}
  #log-list li{padding:7px 0;border-bottom:1px solid var(--border);
    display:flex;gap:8px;align-items:center;flex-wrap:wrap;cursor:pointer}
  #log-list li:last-child{border-bottom:none}
  #log-list li:hover{background:rgba(0,229,255,.03);border-radius:4px}
  .lt{color:var(--dim);min-width:55px}
  .ls{color:var(--accent);flex:1}
  .lbadge{background:rgba(255,77,77,.2);color:var(--warn);border:1px solid rgba(255,77,77,.4);
    border-radius:4px;padding:1px 6px;font-size:.65rem;letter-spacing:1px}
  .lbbox{background:rgba(0,229,255,.1);color:var(--accent);border:1px solid rgba(0,229,255,.3);
    border-radius:4px;padding:1px 6px;font-size:.65rem}
  .lfiles{width:100%;font-size:.65rem;color:var(--dim);padding-left:63px;margin-top:2px}
  .lfiles span{color:var(--accent);margin-right:8px}
  footer{text-align:center;font-size:.65rem;color:var(--dim);
    padding-top:10px;border-top:1px solid var(--border);font-family:var(--mono)}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="logo">🕳</div>
    <h1>Pothole <span>RC</span></h1>
    <div class="dot"></div>
  </header>

  <div id="alert">
    <div class="icon">⚠️</div>
    <div class="msg">ÇUKUR TESPİT EDİLDİ! Etiketli görüntü kaydedildi.</div>
  </div>

  <div class="scores">
    <div class="card" id="ci">
      <div class="clabel">IMU</div>
      <div class="cval" id="iv">0%</div>
      <div class="cbar"><div class="cbarf" id="ib"></div></div>
    </div>
    <div class="card" id="cc">
      <div class="clabel">Kamera</div>
      <div class="cval" id="cv">—</div>
      <div class="cbar"><div class="cbarf" id="cb"></div></div>
    </div>
    <div class="card" id="cf">
      <div class="clabel">Füzyon</div>
      <div class="cval" id="fv">0%</div>
      <div class="cbar"><div class="cbarf" id="fb"></div></div>
    </div>
  </div>

  <div class="snap-box">
    <div class="snap-header">
      <div class="sec-title">Son Tespit Görüntüsü</div>
      <div class="snap-badge none" id="snap-badge">Henüz tespit yok</div>
    </div>
    <div class="snap-wrap" id="snap-wrap">
      <img id="snap-img" src="" alt="" style="display:none">
      <div id="snap-placeholder">
        <div class="ph-icon">📷</div>
        <div class="ph-txt">Çukur algılandığında<br>kırmızı bbox'lı görüntü<br>burada görünecek</div>
      </div>
      <div id="snap-loading">Görüntü yükleniyor...</div>
    </div>
    <div class="snap-meta" id="snap-meta" style="display:none">
      Tespit: <span id="snap-no">—</span>
      &nbsp;|&nbsp; BBox: <span id="snap-bbox-cnt">—</span>
      &nbsp;|&nbsp; IMU: <span id="snap-imu">—</span>
      &nbsp;|&nbsp; FÜZ: <span id="snap-fuz">—</span>
    </div>
    <div class="snap-hint">
      🗂 pothole_log.csv'de bbox koordinatları (YOLO/Roboflow formatı) kayıtlı
    </div>
  </div>

  <div class="win-box">
    <div class="win-item">
      <div class="win-label">IMU Flag</div>
      <div class="win-val inactive" id="wif">✗ Yok</div>
    </div>
    <div class="win-sep">|</div>
    <div class="win-item">
      <div class="win-label">Pencere (5sn)</div>
      <div class="win-val inactive" id="wrem">—</div>
    </div>
    <div class="win-sep">|</div>
    <div class="win-item">
      <div class="win-label">Kamera Flag</div>
      <div class="win-val inactive" id="wcf">✗ Yok</div>
    </div>
  </div>

  <div id="sbar">
    <div>
      <div class="stlbl">Durum</div>
      <div class="sttxt" id="stxt">Normal Yol</div>
    </div>
    <div class="counter">
      <div class="cnum" id="cnt">0</div>
      <div class="cnlbl">Tespit</div>
    </div>
  </div>

  <div class="controls">
    <div class="sec-title">RC Kontrol</div>
    <div class="dpad">
      <button class="btn bu"
        ontouchstart="cmd(1)" ontouchend="stopDrive()"
        onmousedown="cmd(1)" onmouseup="stopDrive()">▲</button>
      <button class="btn bl"
        ontouchstart="cmd(3)" ontouchend="stopSteer()"
        onmousedown="cmd(3)" onmouseup="stopSteer()">◀</button>
      <button class="btn bs"
        ontouchstart="cmd(0)" ontouchend="cmd(0)"
        onmousedown="cmd(0)" onmouseup="cmd(0)">■</button>
      <button class="btn br"
        ontouchstart="cmd(4)" ontouchend="stopSteer()"
        onmousedown="cmd(4)" onmouseup="stopSteer()">▶</button>
      <button class="btn bd"
        ontouchstart="cmd(2)" ontouchend="stopDrive()"
        onmousedown="cmd(2)" onmouseup="stopDrive()">▼</button>
    </div>
    <div class="wasd">W A S D · SPACE</div>
  </div>

  <div class="log-box">
    <div class="sec-title">
      Son Tespitler
      <span style="color:var(--dim);font-size:.6rem"> · tıkla → görüntü yükle</span>
    </div>
    <ul id="log-list">
      <li><span class="lt">—</span>
          <span style="color:var(--dim);font-size:.7rem">Henüz tespit yok</span>
      </li>
    </ul>
  </div>

  <footer>XIAO ESP32S3 · TinyML Sensor Fusion · <span id="upt">0s</span></footer>
</div>

<script>
  const W = 5000;
  let logs = [], prevCnt = 0, imuTs = 0, camTs = 0;
  let snapLoading = false;

  function cmd(c){ fetch('/cmd?v='+c).catch(()=>{}); }
  function stopDrive(){ fetch('/cmd?v=5').catch(()=>{}); }
  function stopSteer(){ fetch('/cmd?v=6').catch(()=>{}); }

  function loadSnapshot(no, imu, cam, fuz, bboxCnt) {
    if (snapLoading) return;
    snapLoading = true;
    document.getElementById('snap-loading').classList.add('show');

    const img   = document.getElementById('snap-img');
    const ph    = document.getElementById('snap-placeholder');
    const meta  = document.getElementById('snap-meta');
    const badge = document.getElementById('snap-badge');
    const wrap  = document.getElementById('snap-wrap');
    const ts    = Date.now();

    img.onload = () => {
      ph.style.display   = 'none';
      img.style.display  = 'block';
      meta.style.display = 'flex';
      badge.textContent  = '#' + String(no).padStart(3,'0');
      badge.classList.remove('none');
      document.getElementById('snap-no')      .textContent = '#' + String(no).padStart(3,'0');
      document.getElementById('snap-bbox-cnt').textContent = bboxCnt + ' bbox';
      document.getElementById('snap-imu')     .textContent = imu + '%';
      document.getElementById('snap-fuz')     .textContent = fuz + '%';
      document.getElementById('snap-loading').classList.remove('show');
      snapLoading = false;
    };
    img.onerror = () => {
      if (Date.now() - ts < 6000) {
        setTimeout(() => { img.src = '/snapshot?n=' + no + '&t=' + Date.now(); }, 700);
      } else {
        document.getElementById('snap-loading').classList.remove('show');
        snapLoading = false;
      }
    };
    img.src = '/snapshot?n=' + no + '&t=' + ts;
    wrap.classList.add('border-danger');
    setTimeout(() => wrap.classList.remove('border-danger'), 3000);
  }

  function updateUI(d) {
    const now = Date.now();
    const iP  = Math.round(d.imu    * 100);
    const cP  = Math.round(d.cam    * 100);
    const fP  = Math.round(d.fusion * 100);
    if (d.imu_flag) imuTs = now;
    if (d.cam_flag) camTs = now;

    const upd = (vi, bi, ci, pct, show) => {
      document.getElementById(vi).textContent = show ? pct + '%' : '—';
      document.getElementById(bi).style.width  = show ? pct + '%' : '0%';
      document.getElementById(ci).classList.toggle('danger', show && pct > 50);
    };
    upd('iv','ib','ci', iP, true);
    upd('cv','cb','cc', cP, d.cam_ready);
    upd('fv','fb','cf', fP, true);

    const iA   = imuTs > 0 && (now - imuTs) < W;
    const cA   = camTs > 0 && (now - camTs) < W;
    const wif  = document.getElementById('wif');
    const wcf  = document.getElementById('wcf');
    const wrem = document.getElementById('wrem');
    wif.textContent = iA ? '✓ Aktif' : '✗ Yok';
    wif.className   = 'win-val ' + (iA ? 'active' : 'inactive');
    wcf.textContent = cA ? '✓ Aktif' : '✗ Yok';
    wcf.className   = 'win-val ' + (cA ? 'active' : 'inactive');
    if (iA || cA) {
      const rem = Math.max(0, W - Math.min(iA ? now-imuTs : W, cA ? now-camTs : W));
      wrem.textContent = (rem / 1000).toFixed(1) + 's';
      wrem.className   = 'win-val counting';
    } else {
      wrem.textContent = '—';
      wrem.className   = 'win-val inactive';
    }

    const al = document.getElementById('alert');
    const sb = document.getElementById('sbar');
    const st = document.getElementById('stxt');
    if (d.pothole) {
      al.classList.add('show'); sb.classList.add('danger');
      st.textContent = '⚠ ÇUKUR — Etiketli görüntü kaydediliyor...';
    } else {
      al.classList.remove('show'); sb.classList.remove('danger');
      st.textContent = 'Normal Yol';
    }

    document.getElementById('cnt').textContent = d.count;

    if (d.count > prevCnt) {
      const t   = Math.round(d.uptime / 1000);
      const no  = d.count;
      const nos = String(no).padStart(3, '0');
      const bc  = d.bbox_count;
      logs.unshift({ time: t+'s', i:iP, c:cP, f:fP, no:nos, noInt:no, bbox:bc });
      if (logs.length > 8) logs.pop();

      setTimeout(() => loadSnapshot(no, iP, cP, fP, bc), 800);

      const ul = document.getElementById('log-list');
      ul.innerHTML = logs.map(e =>
        `<li onclick="loadSnapshot(${e.noInt},${e.i},${e.c},${e.f},${e.bbox})">
          <span class="lt">${e.time}</span>
          <span class="ls">IMU:${e.i}% CAM:${e.c}% FÜZ:${e.f}%</span>
          <span class="lbadge">#${e.no}</span>
          <span class="lbbox">${e.bbox} bbox</span>
          <div class="lfiles">
            <span>📷 pothole_${e.no}.jpg</span>
            <span>📊 pothole_${e.no}_imu.txt</span>
          </div>
        </li>`
      ).join('');
    }
    prevCnt = d.count;
    document.getElementById('upt').textContent = Math.round(d.uptime / 1000) + 's';
  }

  // v4.5: poll sağlamlaştırıldı — /status hatası artık
  // sessizce yutulmuyor, durum çubuğunda gösteriliyor.
  function poll() {
    fetch('/status')
      .then(r => { if (!r.ok) throw new Error('HTTP ' + r.status); return r.json(); })
      .then(updateUI)
      .catch(e => {
        document.getElementById('stxt').textContent = 'BAGLANTI HATASI: ' + e.message;
      })
      .finally(() => setTimeout(poll, 500));
  }
  poll();

  const km = {w:1,s:2,a:3,d:4,' ':0,ArrowUp:1,ArrowDown:2,ArrowLeft:3,ArrowRight:4};
  const driveKeys = new Set(['w','s','ArrowUp','ArrowDown']);
  const steerKeys = new Set(['a','d','ArrowLeft','ArrowRight']);
  const pressed   = new Set();

  document.addEventListener('keydown', e => {
    const c = km[e.key];
    if (c !== undefined && !pressed.has(e.key)) { pressed.add(e.key); cmd(c); }
  });
  document.addEventListener('keyup', e => {
    if (pressed.has(e.key)) {
      pressed.delete(e.key);
      if (driveKeys.has(e.key))      stopDrive();
      else if (steerKeys.has(e.key)) stopSteer();
      else                           cmd(0);
    }
  });
</script>
</body>
</html>
)rawhtml";

// HTTP HANDLER'LAR 
void handle_root() {
    server.send_P(200, "text/html", DASHBOARD_HTML);
}

void handle_status() {
    float    is = 0, cs = 0, fs = 0;
    bool     pot = false, cr = false;
    uint32_t cnt = 0, its = 0, cts = 0;

    if (xSemaphoreTake(result_mutex, pdMS_TO_TICKS(50)) == pdTRUE) {
        is  = g_imu_score;
        cs  = g_cam_score;
        fs  = g_fusion_score;
        pot = g_is_pothole;
        cr  = g_cam_ready;
        cnt = g_pothole_count;
        its = g_imu_positive_ts;
        cts = g_cam_positive_ts;
        xSemaphoreGive(result_mutex);
    } else {
        server.send(503, "text/plain", "busy");
        return;
    }

    int bbox_cnt = 0;
    if (xSemaphoreTake(bbox_mutex, pdMS_TO_TICKS(5)) == pdTRUE) {
        bbox_cnt = g_bbox_count;
        xSemaphoreGive(bbox_mutex);
    }

    uint32_t now = millis();
    bool ifl = (its > 0) && (now - its < FUSION_WINDOW_MS);
    bool cfl = (cts > 0) && (now - cts < FUSION_WINDOW_MS);

    char buf[350];
    snprintf(buf, sizeof(buf),
        "{\"imu\":%.3f,\"cam\":%.3f,\"fusion\":%.3f,"
        "\"pothole\":%s,\"cam_ready\":%s,"
        "\"imu_flag\":%s,\"cam_flag\":%s,"
        "\"bbox_count\":%d,"
        "\"count\":%u,\"uptime\":%u}",
        is, cs, fs,
        pot ? "true" : "false",
        cr  ? "true" : "false",
        ifl ? "true" : "false",
        cfl ? "true" : "false",
        bbox_cnt, (unsigned)cnt, (unsigned)now);

    server.send(200, "application/json", buf);
}
void handle_cmd() {
    if (server.hasArg("v")) motor_drive(server.arg("v").toInt());
    server.send(200, "text/plain", "ok");
}

void handle_snapshot() {
    if (xSemaphoreTake(snap_mutex, pdMS_TO_TICKS(500)) != pdTRUE) {
        server.send(503, "text/plain", "busy");
        return;
    }
    if (!g_snap_buf || g_snap_len == 0) {
        xSemaphoreGive(snap_mutex);
        server.send(404, "text/plain", "no snapshot yet");
        return;
    }

    WiFiClient client = server.client();
    client.printf(
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: image/jpeg\r\n"
        "Content-Length: %u\r\n"
        "Cache-Control: no-cache, no-store\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "\r\n",
        (unsigned)g_snap_len);

    const size_t CHUNK = 512;
    size_t sent = 0;
    while (sent < g_snap_len) {
        size_t chunk = min(CHUNK, g_snap_len - sent);
        client.write(g_snap_buf + sent, chunk);
        sent += chunk;
    }

    xSemaphoreGive(snap_mutex);
    Serial.printf("[HTTP] /snapshot served (%u bytes)\n", (unsigned)g_snap_len);
}

//  WiFi TASK (Core 0) 
void wifi_task(void* param) {
    WiFi.softAP(WIFI_SSID, WIFI_PASS);
    Serial.printf("AP: %s | IP: %s\n",
        WIFI_SSID, WiFi.softAPIP().toString().c_str());
    server.on("/",         handle_root);
    server.on("/status",   handle_status);
    server.on("/cmd",      handle_cmd);
    server.on("/snapshot", handle_snapshot);
    server.begin();
    Serial.println("HTTP server → http://192.168.4.1");
    while (true) {
        server.handleClient();
        vTaskDelay(pdMS_TO_TICKS(5));
    }
}

//  SETUP 
void setup() {
    Serial.begin(115200);
    delay(500);
    Serial.println("\n=== POTHOLE RC CAR v4.5 ===");

    pinMode(LED_PIN, OUTPUT);
    digitalWrite(LED_PIN, LOW);

    Wire.begin(5, 6);
    Wire.setClock(400000);

    if (!mpu6050_init()) { while (1) delay(10); }

    // IMU Kalibrasyon 
    Serial.println("IMU kalibrasyonu basliyor — 2 sn duz tut...");
    delay(2000);
    float cal_sum = 0.0f;
    for (int i = 0; i < 100; i++) {
        cal_sum += mpu6050_read_az_raw();
        delay(10);
    }
    offset_z = cal_sum / 100.0f;
    Serial.printf("Kalibrasyon tamam → offset_z=%.4f g\n", offset_z);

    if (!SD.begin()) {
        Serial.println("SD kart baslatılamadı!"); while (1) delay(10);
    }
    Serial.println("SD kart hazır.");
    sd_init_log();

    // Kamera önce init olsun → LEDC_CHANNEL_0'ı o alsın
    if (!camera_init_rgb()) {
        Serial.println("Kamera baslatılamadı!"); while (1) delay(10);
    }
    Serial.println("Kamera hazır.");

    // Kameradan sonra motor init → farklı LEDC kanalları atanır
    motors_init();

    if (!load_camera_model())       { while (1) delay(10); }
    if (!init_imu_interpreter())    { while (1) delay(10); }
    if (!init_camera_interpreter()) { while (1) delay(10); }

    g_snap_buf = (uint8_t*)ps_malloc(SNAP_BUF_SIZE);
    if (!g_snap_buf) {
        Serial.println("Snapshot PSRAM hatasi!"); while (1) delay(10);
    }
    g_snap_len = 0;
    Serial.printf("Snapshot buffer: %d KB PSRAM\n", SNAP_BUF_SIZE / 1024);

    result_mutex = xSemaphoreCreateMutex();
    sd_mutex     = xSemaphoreCreateMutex();
    snap_mutex   = xSemaphoreCreateMutex();
    bbox_mutex   = xSemaphoreCreateMutex();

    xTaskCreatePinnedToCore(wifi_task, "WiFi", 8192, NULL, 1, NULL,             0);
    xTaskCreatePinnedToCore(imu_task,  "IMU",  4096, NULL, 2, &imu_task_handle, 1);
    xTaskCreatePinnedToCore(cam_task,  "CAM",  8192, NULL, 1, &cam_task_handle, 1);

    Serial.println("=== SİSTEM HAZIR ===");
    Serial.printf("WiFi: %s | Sifre: %s\n", WIFI_SSID, WIFI_PASS);
    Serial.println("Dashboard: http://192.168.4.1");
}

void loop() {
    vTaskDelay(pdMS_TO_TICKS(1000));
}
