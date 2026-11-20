// ============================================================================
// CHƯƠNG TRÌNH ESP32-S3 CAMERA TINYML (MỤC TIÊU 20-30 FPS)
// - Model AI: Edge Impulse FOMO Object Detection 128x128 (Screws & Nuts)
// - Camera: OV2640 96x96 RGB565 độ trễ cực thấp trong SRAM nội
// - Upsampler: 96x96 -> 128x128 siêu tốc (<0.1ms trong IRAM)
// - Bất đồng bộ FreeRTOS:
//     + Core 1: Camera Stream (20-30 FPS) + AI Worker song song (không giật khung hình)
//     + Core 0: TCP Streamer nén JPEG gửi lên Server + LCD 1602 I2C
// - Mạng: Hỗ trợ WiFiMulti kết nối tự động Hotspot PC & Router Tang 1
// - Cổng Server: 5001 (TCP Stream), 5002 (UDP Discovery), 5000 (Flask Web)
// ============================================================================

#include <Arduino.h>
#include <esp_camera.h>
#include <Detect_inferencing.h>
#include <WiFi.h>
#include <WiFiMulti.h>
#include <WiFiClient.h>
#include <WiFiUdp.h>
#include <Wire.h>
#include <LiquidCrystal_I2C.h>
#include <esp_heap_caps.h>
#include <esp_wifi.h>
#include <lwip/sockets.h>
#include <lwip/netdb.h>
#include <mbedtls/sha256.h>
#include "fast_to_jpg.h"
#include "wifi_config.h"

// ----- HÀM HỖ TRỢ TRUYỀN DỮ LIỆU VÀ MÃ HÓA SHA-256 -----
static void compute_sha256_hex(const char *input, char *output_hex)
{
    unsigned char hash[32];
    mbedtls_sha256_context ctx;
    mbedtls_sha256_init(&ctx);
    mbedtls_sha256_starts(&ctx, 0); // 0 = SHA-256
    mbedtls_sha256_update(&ctx, (const unsigned char *)input, strlen(input));
    mbedtls_sha256_finish(&ctx, hash);
    mbedtls_sha256_free(&ctx);

    for (int i = 0; i < 32; i++)
    {
        sprintf(output_hex + (i * 2), "%02x", hash[i]);
    }
    output_hex[64] = '\0';
}

static bool send_all(int sock, const void *buf, size_t len)
{
    const uint8_t *p = (const uint8_t *)buf;
    size_t remaining = len;
    while (remaining > 0)
    {
        int sent = send(sock, p, remaining, 0);
        if (sent <= 0)
        {
            return false;
        }
        p += sent;
        remaining -= sent;
    }
    return true;
}

// ----- CẤP PHÁT BỘ NHỚ TENSOR ARENA VÀO 8MB OCTAL PSRAM -----
// Edge Impulse khai báo ei_malloc, ei_calloc, ei_free là weak symbol (C++ linkage).
// Ghi đè trực tiếp để Tensor Arena (640KB) được cấp phát vào PSRAM,
// tránh hoàn toàn lỗi AllocateTensors() failed và không làm cạn kiệt DRAM nội.
void *ei_malloc(size_t size)
{
    void *p = heap_caps_malloc(size, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!p)
    {
        p = malloc(size);
    }
    return p;
}

void *ei_calloc(size_t nitems, size_t size)
{
    void *p = heap_caps_calloc(nitems, size, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!p)
    {
        p = calloc(nitems, size);
    }
    return p;
}

void ei_free(void *ptr)
{
    heap_caps_free(ptr);
}

// ----- CẤU HÌNH ĐỘ PHÂN GIẢI CAMERA & MÔ HÌNH AI -----

// Độ phân giải ngõ vào mô hình Edge Impulse FOMO (128x128)
#define AI_INPUT_W EI_CLASSIFIER_INPUT_WIDTH   // 128
#define AI_INPUT_H EI_CLASSIFIER_INPUT_HEIGHT  // 128
#define AI_INPUT_BUF_SIZE (AI_INPUT_W * AI_INPUT_H * 2) // 32,768 bytes

// Độ phân giải Camera OV2640 (96x96 hình vuông tỉ lệ 1:1)
// Cảm biến chụp 96x96 lưu trong SRAM nội để đạt tốc độ cao và độ trễ thấp
#define CAM_W 96
#define CAM_H 96
#define CAM_RGB565_SIZE (CAM_W * CAM_H * 2) // 18,432 bytes

// Tỉ lệ scale tọa độ từ AI (128x128) sang Camera (96x96)
static const float SCALE_AI_TO_CAM = (float)CAM_W / (float)AI_INPUT_W; // 0.75f

// ----- CẤU HÌNH WiFi & SERVER -----

WiFiMulti wifiMulti;
WiFiUDP udpDiscovery;
IPAddress discovered_server_ip(0, 0, 0, 0);

// Địa chỉ Server mặc định khi kết nối Hotspot PC
const char *server_host = DEFAULT_SERVER_HOST;
const int server_stream_port = SERVER_STREAM_PORT;

// Hàm dò tìm IP Server tự động
IPAddress discoverServerIP(uint32_t timeout_ms = 400)
{
    if (WiFi.status() != WL_CONNECTED)
    {
        return IPAddress(0, 0, 0, 0);
    }

    IPAddress localIP = WiFi.localIP();
    IPAddress gw = WiFi.gatewayIP();
    String ssid = WiFi.SSID();

    // 1. Nếu đang kết nối Hotspot PC trực tiếp (subnet 192.168.137.x):
    // Gateway IP luôn là máy tính chủ quản
    if (ssid == "HASATEE PC" || (localIP[0] == 192 && localIP[1] == 168 && localIP[2] == 137))
    {
        IPAddress target = (gw != IPAddress(0, 0, 0, 0)) ? gw : IPAddress(192, 168, 137, 1);
        Serial.printf("[Dò tìm Server] Mạng Hotspot '%s' -> IP Server: %s\n", ssid.c_str(), target.toString().c_str());
        return target;
    }

    // 2. Với tất cả các mạng router Wi-Fi (bao gồm Tang 1 và các mạng khác):
    // Luôn ưu tiên dùng UDP Broadcast trên cổng 5002 để lấy IP thực tế động của Server
    udpDiscovery.stop();
    if (udpDiscovery.begin(5002))
    {
        // Gửi broadcast subnet
        IPAddress bcast = WiFi.broadcastIP();
        if (bcast == IPAddress(0, 0, 0, 0))
            bcast = IPAddress(255, 255, 255, 255);

        udpDiscovery.beginPacket(bcast, 5002);
        udpDiscovery.write((const uint8_t *)"DISCOVER_ESP32_SERVER", 21);
        udpDiscovery.endPacket();

        uint32_t start = millis();
        char packetBuffer[128];

        while (millis() - start < timeout_ms)
        {
            int packetSize = udpDiscovery.parsePacket();
            if (packetSize > 0)
            {
                int len = udpDiscovery.read(packetBuffer, sizeof(packetBuffer) - 1);
                if (len > 0)
                {
                    packetBuffer[len] = 0;
                    String reply = String(packetBuffer);
                    if (reply.indexOf("ESP32_SERVER_") >= 0)
                    {
                        int p1 = reply.indexOf('|');
                        int p2 = (p1 >= 0) ? reply.indexOf('|', p1 + 1) : -1;
                        int p3 = (p2 >= 0) ? reply.indexOf('|', p2 + 1) : -1;

                        String ipStr = "";
                        String sigStr = "";
                        if (p2 >= 0)
                        {
                            if (p3 >= 0)
                            {
                                ipStr = reply.substring(p2 + 1, p3);
                                sigStr = reply.substring(p3 + 1);
                            }
                            else
                            {
                                ipStr = reply.substring(p2 + 1);
                            }
                        }
                        ipStr.trim();
                        sigStr.trim();

                        IPAddress foundIP;
                        if (foundIP.fromString(ipStr))
                        {
                            // 1. Chống rogue server giả mạo chuyển hướng: Sender IP phải khớp với IP công bố
                            IPAddress senderIP = udpDiscovery.remoteIP();
                            if (senderIP != IPAddress(0, 0, 0, 0) && senderIP != foundIP)
                            {
                                Serial.printf("[UDP Discovery] Cảnh báo: Sender IP (%s) không khớp IP công bố (%s)! Từ chối.\n",
                                              senderIP.toString().c_str(), foundIP.toString().c_str());
                                continue;
                            }

                            // 2. Chống giả mạo server: Bắt buộc xác minh chữ ký SHA-256(server_ip:token)
#ifdef TCP_STREAM_TOKEN
                            if (strlen(TCP_STREAM_TOKEN) > 0)
                            {
                                if (sigStr.length() < 16)
                                {
                                    Serial.println("[UDP Discovery] Từ chối Server: Phản hồi thiếu chữ ký xác thực!");
                                    continue;
                                }

                                char expected_sig[65];
                                char combined[128];
                                snprintf(combined, sizeof(combined), "%s:%s", ipStr.c_str(), TCP_STREAM_TOKEN);
                                compute_sha256_hex(combined, expected_sig);

                                if (strncmp(sigStr.c_str(), expected_sig, 16) != 0)
                                {
                                    Serial.println("[UDP Discovery] Từ chối Server: Chữ ký xác thực UDP không khớp!");
                                    continue;
                                }
                            }
#endif

                            udpDiscovery.stop();
                            Serial.printf("[UDP Discovery] Tìm thấy Server xác thực thành công tại: %s\n", foundIP.toString().c_str());
                            return foundIP;
                        }
                    }
                }
            }
            delay(10);
        }
        udpDiscovery.stop();
    }

    // 3. Fallback khi UDP Discovery không nhận được phản hồi:
    IPAddress fallbackIP;
    if (server_host && server_host[0] != '\0' && fallbackIP.fromString(server_host) && fallbackIP != IPAddress(0, 0, 0, 0))
    {
        Serial.printf("[Dò tìm Server] UDP timeout -> Thử fallback theo DEFAULT_SERVER_HOST: %s\n", fallbackIP.toString().c_str());
        return fallbackIP;
    }

    if (gw != IPAddress(0, 0, 0, 0))
    {
        Serial.printf("[Dò tìm Server] UDP timeout -> Thử Gateway: %s\n", gw.toString().c_str());
        return gw;
    }

    // 4. Fallback cuối
    return IPAddress(192, 168, 137, 1);
}

// ----- CẤU HÌNH LCD 1602 I2C -----

#define I2C_SDA 14
#define I2C_SCL 21

LiquidCrystal_I2C lcd(0x27, 16, 2);
bool lcd_ok = false;

// ----- CẤU HÌNH CHÂN CAMERA ESP32-S3 -----

#define PWDN_GPIO_NUM -1
#define RESET_GPIO_NUM -1
#define XCLK_GPIO_NUM 15
#define SIOD_GPIO_NUM 4
#define SIOC_GPIO_NUM 5
#define Y9_GPIO_NUM 16
#define Y8_GPIO_NUM 17
#define Y7_GPIO_NUM 18
#define Y6_GPIO_NUM 12
#define Y5_GPIO_NUM 10
#define Y4_GPIO_NUM 8
#define Y3_GPIO_NUM 9
#define Y2_GPIO_NUM 11
#define VSYNC_GPIO_NUM 6
#define HREF_GPIO_NUM 7
#define PCLK_GPIO_NUM 13

#define CONFIDENCE_THRESHOLD 0.60f

// ----- BIẾN TOÀN CỤC & BỘ ĐẾM -----

uint32_t total_screw = 0;
uint32_t total_nuts = 0;
int currentScrew = 0;
int currentNuts = 0;

struct TrackedObject
{
    int id;
    float x;
    float y;
    int rx, ry, rw, rh;
    int disappeared;
    bool matched;
};

#define MAX_TRACKED 40
// Bán kính theo dõi đối tượng trong không gian 96x96: 32 pixels
#define DIST_THRESHOLD 32.0f
#define DIST_THRESHOLD_SQ (DIST_THRESHOLD * DIST_THRESHOLD) // 1024.0f
#define MAX_DISAPPEARED 15

TrackedObject tracked_screws[MAX_TRACKED];
int tracked_screws_count = 0;
int screw_id_counter = 0;

TrackedObject tracked_nuts[MAX_TRACKED];
int tracked_nuts_count = 0;
int nuts_id_counter = 0;

// Bộ đệm lưu vết các đối tượng vừa mất dấu (chống đếm trùng khi bị che khuất hoặc dịch chuyển)
struct DormantTrack
{
    int id;
    float x;
    float y;
    uint8_t type; // 1 = screw, 2 = nuts
    uint32_t expire_ms;
};
#define MAX_DORMANT 40
#define DORMANT_LIFETIME_MS 5000 // Giữ vết 5 giây khi vật thể bị che khuất tạm thời
#define DORMANT_DIST_THRESHOLD 38.0f // Bán kính nhận diện lại đối tượng cũ
static DormantTrack dormant_tracks[MAX_DORMANT];
static int dormant_count = 0;

// Giao tiếp liên tác vụ (Core 1 <-> Core 0)
SemaphoreHandle_t xFrameMutex = NULL;
SemaphoreHandle_t xFrameReadySem = NULL;

static uint8_t *shared_rgb_buf = NULL;
static bool shared_has_new_frame = false;
static int shared_cs = 0, shared_cn = 0;
static uint32_t shared_ts = 0, shared_tn = 0;
static int shared_epoch = 0;
static float shared_fps = 0.0f;

int current_epoch = 0;
volatile bool reset_requested = false;

// Đo lường FPS thực tế trên Core 1
static float g_measured_fps = 0.0f;

// ----- CẤU TRÚC GIAO TIẾP ASYNC AI & CAMERA TRÊN CORE 1 -----

struct Detection
{
    float x, y;
    int rx, ry, rw, rh;
    uint8_t type; // 1 = screw, 2 = nuts
};

#define MAX_DETECTIONS 40
static Detection g_latest_detections[MAX_DETECTIONS];
static int g_latest_detections_count = 0;
static volatile bool g_has_new_detections = false;

static SemaphoreHandle_t xAiMutex = NULL;
static SemaphoreHandle_t xAiTriggerSem = NULL;
static volatile bool g_ai_worker_busy = false;

// Buffer trực tiếp cho Edge Impulse FOMO Model (<0.1ms DSP, không qua chuyển đổi float)
extern "C" {
    int8_t *g_fast_int8_input_buf = NULL;
}
static int8_t *rgb565_to_gray_lut = NULL;
static volatile uint16_t g_latest_ai_time_ms = 0;
static uint16_t shared_ai_time = 0;

#define STREAM_MAGIC_V3 0xAA55AA56
#define STREAM_PROTOCOL_VERSION 3

// Cấu trúc gói tin truyền TCP Protocol v3 (28 bytes header + JPEG)
// Sử dụng uint32_t cho ts và tn để tránh tràn bộ đếm khi vượt 65.535
struct __attribute__((packed)) StreamPacketHeader
{
    uint32_t magic;      // 0xAA55AA56 (Giao thức tcp-stream-v3)
    uint16_t epoch;      // Epoch hiện tại
    uint16_t cs;         // Current Screw
    uint16_t cn;         // Current Nuts
    uint16_t fps;        // FPS * 10 (ví dụ 200 = 20.0 fps)
    uint16_t ai_time_ms; // Thời gian xử lý AI (ms)
    uint16_t version;    // Giao thức phiên bản: 3
    uint32_t ts;         // Total Screws (uint32_t: hỗ trợ > 65.535)
    uint32_t tn;         // Total Nuts (uint32_t: hỗ trợ > 65.535)
    uint32_t jpg_len;    // Chiều dài dữ liệu JPEG đi kèm
};

// ----- HÀM UPSAMPLE & CHUYỂN ĐỔI TRỰC TIẾP SANG INT8 GRAYSCALE (<0.1ms trong IRAM) -----

void IRAM_ATTR upsample96to128_GrayI8(const uint16_t *src, int8_t *dst)
{
    // Bảng LUT ánh xạ tọa độ 96x96 -> 128x128: src_idx = (idx * 96) / 128
    static const uint8_t lut[128] = {
        0, 0, 1, 2, 3, 3, 4, 5, 6, 6, 7, 8, 9, 9, 10, 11, 12, 12, 13, 14, 15, 15, 16, 17, 18, 18, 19, 20, 21, 21, 22, 23, 24, 24, 25, 26, 27, 27, 28, 29, 30, 30, 31, 32, 33, 33, 34, 35, 36, 36, 37, 38, 39, 39, 40, 41, 42, 42, 43, 44, 45, 45, 46, 47, 48, 48, 49, 50, 51, 51, 52, 53, 54, 54, 55, 56, 57, 57, 58, 59, 60, 60, 61, 62, 63, 63, 64, 65, 66, 66, 67, 68, 69, 69, 70, 71, 72, 72, 73, 74, 75, 75, 76, 77, 78, 78, 79, 80, 81, 81, 82, 83, 84, 84, 85, 86, 87, 87, 88, 89, 90, 90, 91, 92, 93, 93, 94, 95
    };

    if (rgb565_to_gray_lut)
    {
        for (int y = 0; y < 128; y++)
        {
            const uint16_t *src_row = src + (lut[y] * 96);
            int8_t *dst_row = dst + (y * 128);
            for (int x = 0; x < 128; x++)
            {
                dst_row[x] = rgb565_to_gray_lut[src_row[lut[x]]];
            }
        }
    }
}

// ----- HÀM RESET BỘ ĐẾM -----

void doResetCounters()
{
    total_screw = 0;
    total_nuts = 0;
    currentScrew = 0;
    currentNuts = 0;
    tracked_screws_count = 0;
    tracked_nuts_count = 0;
    screw_id_counter = 0;
    nuts_id_counter = 0;
    dormant_count = 0;

    if (xAiMutex && xSemaphoreTake(xAiMutex, pdMS_TO_TICKS(10)) == pdTRUE)
    {
        g_latest_detections_count = 0;
        g_has_new_detections = false;
        xSemaphoreGive(xAiMutex);
    }

    if (lcd_ok)
    {
        lcd.setCursor(0, 0);
        lcd.print("S:0   Tot:0     ");
        lcd.setCursor(0, 1);
        lcd.print("N:0   Tot:0     ");
    }
}

// ----- KHỞI TẠO & CẬP NHẬT LCD 1602 (CORE 0) -----

void initLCD()
{
    Wire.begin(I2C_SDA, I2C_SCL);
    Wire.setClock(100000); // 100kHz I2C Standard Mode (ổn định cho PCF8574)
    Wire.setTimeOut(5);

    Wire.beginTransmission(0x27);
    if (Wire.endTransmission() == 0)
    {
        lcd = LiquidCrystal_I2C(0x27, 16, 2);
        lcd.init();
        lcd.backlight();
        lcd.clear();
        lcd_ok = true;

        lcd.setCursor(0, 0);
        lcd.print("S:0   Tot:0     ");
        lcd.setCursor(0, 1);
        lcd.print("N:0   Tot:0     ");
    }
    else
    {
        Serial.println("[LCD] Không tìm thấy LCD 1602 tại 0x27!");
        lcd_ok = false;
    }
}

void updateLCDDisplay()
{
    static int last_cs = -1, last_cn = -1, last_ts = -1, last_tn = -1;

    if (currentScrew == last_cs && currentNuts == last_cn &&
        total_screw == last_ts && total_nuts == last_tn)
    {
        return; // Không có thay đổi thì không ghi bus I2C
    }

    last_cs = currentScrew;
    last_cn = currentNuts;
    last_ts = total_screw;
    last_tn = total_nuts;

    char line1[20];
    char line2[20];

    lcd.setCursor(0, 0);
    snprintf(line1, sizeof(line1), "S:%-2d  Tot:%-5u ", currentScrew, (unsigned int)total_screw);
    lcd.print(line1);

    lcd.setCursor(0, 1);
    snprintf(line2, sizeof(line2), "N:%-2d  Tot:%-5u ", currentNuts, (unsigned int)total_nuts);
    lcd.print(line2);
}

void lcd_task(void *pvParameters)
{
    while (1)
    {
        if (lcd_ok)
        {
            updateLCDDisplay();
        }
        vTaskDelay(pdMS_TO_TICKS(150));
    }
}

// ----- VẼ BOUNDING BOX TRÊN KHUNG HÌNH CAMERA (240x240) -----

void IRAM_ATTR drawRectangle(uint8_t *img_data, int img_width, int img_height,
                             int x, int y, int width, int height,
                             uint8_t r, uint8_t g, uint8_t b)
{
    int x1 = max(0, x);
    int y1 = max(0, y);
    int x2 = min(img_width - 1, x + width);
    int y2 = min(img_height - 1, y + height);

    int thickness = 2;
    uint16_t color = ((r >> 3) << 11) | ((g >> 2) << 5) | (b >> 3);
    color = (color >> 8) | (color << 8); // Chuyển đổi Endian khớp camera

    uint16_t *buf16 = (uint16_t *)img_data;

    for (int i = 0; i < thickness; i++)
    {
        int row_top = (y1 + i) * img_width;
        int row_bot = (y2 - i) * img_width;
        bool valid_top = (y1 + i < img_height);
        bool valid_bot = (y2 - i >= 0 && y2 - i < img_height);

        for (int px = x1; px <= x2; px++)
        {
            if (valid_top)
                buf16[row_top + px] = color;
            if (valid_bot)
                buf16[row_bot + px] = color;
        }
        for (int py = y1; py <= y2; py++)
        {
            int row_curr = py * img_width;
            if (x1 + i < img_width)
                buf16[row_curr + (x1 + i)] = color;
            if (x2 - i >= 0 && x2 - i < img_width)
                buf16[row_curr + (x2 - i)] = color;
        }
    }
}

// ----- THEO DÕI ĐỐI TƯỢNG (TRACKING) KHÔNG DÙNG SQRT -----

void processTrackingDetections(const Detection *dets, int det_cnt)
{
    Detection det_screws[MAX_TRACKED];
    int det_screws_cnt = 0;

    Detection det_nuts[MAX_TRACKED];
    int det_nuts_cnt = 0;

    for (int i = 0; i < det_cnt; i++)
    {
        if (dets[i].type == 1 && det_screws_cnt < MAX_TRACKED)
            det_screws[det_screws_cnt++] = dets[i];
        else if (dets[i].type == 2 && det_nuts_cnt < MAX_TRACKED)
            det_nuts[det_nuts_cnt++] = dets[i];
    }

    currentScrew = det_screws_cnt;
    currentNuts = det_nuts_cnt;

    uint32_t now_ms = millis();

    // Dọn dẹp vết lưu tạm quá hạn (>2.5s) trong dormant_tracks
    int active_dormant = 0;
    for (int m = 0; m < dormant_count; m++)
    {
        if (now_ms < dormant_tracks[m].expire_ms)
        {
            dormant_tracks[active_dormant++] = dormant_tracks[m];
        }
    }
    dormant_count = active_dormant;

    // Tracking Screws
    for (int i = 0; i < tracked_screws_count; i++)
        tracked_screws[i].matched = false;

    for (int d = 0; d < det_screws_cnt; d++)
    {
        float min_dist_sq = 999999.0f;
        int best_match = -1;

        for (int t = 0; t < tracked_screws_count; t++)
        {
            if (tracked_screws[t].matched)
                continue;
            float dx = det_screws[d].x - tracked_screws[t].x;
            float dy = det_screws[d].y - tracked_screws[t].y;
            float dist_sq = dx * dx + dy * dy;

            if (dist_sq < DIST_THRESHOLD_SQ && dist_sq < min_dist_sq)
            {
                min_dist_sq = dist_sq;
                best_match = t;
            }
        }

        if (best_match != -1)
        {
            tracked_screws[best_match].x = det_screws[d].x;
            tracked_screws[best_match].y = det_screws[d].y;
            tracked_screws[best_match].rx = det_screws[d].rx;
            tracked_screws[best_match].ry = det_screws[d].ry;
            tracked_screws[best_match].rw = det_screws[d].rw;
            tracked_screws[best_match].rh = det_screws[d].rh;
            tracked_screws[best_match].disappeared = 0;
            tracked_screws[best_match].matched = true;
        }
        else if (tracked_screws_count < MAX_TRACKED)
        {
            // Kiểm tra xem có trùng với vết vừa mất dấu gần đây (do bị che khuất) không
            int matched_dormant = -1;
            float min_dormant_sq = 999999.0f;
            float max_dormant_dist_sq = (DORMANT_DIST_THRESHOLD * DORMANT_DIST_THRESHOLD);

            for (int m = 0; m < dormant_count; m++)
            {
                if (dormant_tracks[m].type == 1 && now_ms < dormant_tracks[m].expire_ms)
                {
                    float dx = det_screws[d].x - dormant_tracks[m].x;
                    float dy = det_screws[d].y - dormant_tracks[m].y;
                    float dsq = dx * dx + dy * dy;
                    if (dsq < max_dormant_dist_sq && dsq < min_dormant_sq)
                    {
                        min_dormant_sq = dsq;
                        matched_dormant = m;
                    }
                }
            }

            if (matched_dormant != -1)
            {
                // Tái kích hoạt track cũ - KHÔNG tăng total_screw (chống đếm trùng sau khi hết che khuất)
                tracked_screws[tracked_screws_count++] = {
                    .id = dormant_tracks[matched_dormant].id,
                    .x = det_screws[d].x,
                    .y = det_screws[d].y,
                    .rx = det_screws[d].rx,
                    .ry = det_screws[d].ry,
                    .rw = det_screws[d].rw,
                    .rh = det_screws[d].rh,
                    .disappeared = 0,
                    .matched = true};
                dormant_tracks[matched_dormant] = dormant_tracks[--dormant_count];
            }
            else
            {
                // Đối tượng mới thực sự xuất hiện lần đầu
                tracked_screws[tracked_screws_count++] = {
                    .id = ++screw_id_counter,
                    .x = det_screws[d].x,
                    .y = det_screws[d].y,
                    .rx = det_screws[d].rx,
                    .ry = det_screws[d].ry,
                    .rw = det_screws[d].rw,
                    .rh = det_screws[d].rh,
                    .disappeared = 0,
                    .matched = true};
                total_screw++;
            }
        }
    }

    int new_screw_count = 0;
    for (int t = 0; t < tracked_screws_count; t++)
    {
        if (!tracked_screws[t].matched)
            tracked_screws[t].disappeared++;
        if (tracked_screws[t].disappeared <= MAX_DISAPPEARED)
        {
            tracked_screws[new_screw_count++] = tracked_screws[t];
        }
        else if (dormant_count < MAX_DORMANT)
        {
            // Lưu vào danh sách vết tạm thời để hồi phục nếu xuất hiện lại
            dormant_tracks[dormant_count++] = {
                .id = tracked_screws[t].id,
                .x = tracked_screws[t].x,
                .y = tracked_screws[t].y,
                .type = 1,
                .expire_ms = now_ms + DORMANT_LIFETIME_MS};
        }
    }
    tracked_screws_count = new_screw_count;

    // Tracking Nuts
    for (int i = 0; i < tracked_nuts_count; i++)
        tracked_nuts[i].matched = false;

    for (int d = 0; d < det_nuts_cnt; d++)
    {
        float min_dist_sq = 999999.0f;
        int best_match = -1;

        for (int t = 0; t < tracked_nuts_count; t++)
        {
            if (tracked_nuts[t].matched)
                continue;
            float dx = det_nuts[d].x - tracked_nuts[t].x;
            float dy = det_nuts[d].y - tracked_nuts[t].y;
            float dist_sq = dx * dx + dy * dy;

            if (dist_sq < DIST_THRESHOLD_SQ && dist_sq < min_dist_sq)
            {
                min_dist_sq = dist_sq;
                best_match = t;
            }
        }

        if (best_match != -1)
        {
            tracked_nuts[best_match].x = det_nuts[d].x;
            tracked_nuts[best_match].y = det_nuts[d].y;
            tracked_nuts[best_match].rx = det_nuts[d].rx;
            tracked_nuts[best_match].ry = det_nuts[d].ry;
            tracked_nuts[best_match].rw = det_nuts[d].rw;
            tracked_nuts[best_match].rh = det_nuts[d].rh;
            tracked_nuts[best_match].disappeared = 0;
            tracked_nuts[best_match].matched = true;
        }
        else if (tracked_nuts_count < MAX_TRACKED)
        {
            // Kiểm tra trùng vết tán (nuts) vừa mất dấu gần đây
            int matched_dormant = -1;
            float min_dormant_sq = 999999.0f;
            float max_dormant_dist_sq = (DORMANT_DIST_THRESHOLD * DORMANT_DIST_THRESHOLD);

            for (int m = 0; m < dormant_count; m++)
            {
                if (dormant_tracks[m].type == 2 && now_ms < dormant_tracks[m].expire_ms)
                {
                    float dx = det_nuts[d].x - dormant_tracks[m].x;
                    float dy = det_nuts[d].y - dormant_tracks[m].y;
                    float dsq = dx * dx + dy * dy;
                    if (dsq < max_dormant_dist_sq && dsq < min_dormant_sq)
                    {
                        min_dormant_sq = dsq;
                        matched_dormant = m;
                    }
                }
            }

            if (matched_dormant != -1)
            {
                // Tái kích hoạt track cũ - KHÔNG tăng total_nuts (chống đếm trùng)
                tracked_nuts[tracked_nuts_count++] = {
                    .id = dormant_tracks[matched_dormant].id,
                    .x = det_nuts[d].x,
                    .y = det_nuts[d].y,
                    .rx = det_nuts[d].rx,
                    .ry = det_nuts[d].ry,
                    .rw = det_nuts[d].rw,
                    .rh = det_nuts[d].rh,
                    .disappeared = 0,
                    .matched = true};
                dormant_tracks[matched_dormant] = dormant_tracks[--dormant_count];
            }
            else
            {
                // Tán mới thực sự xuất hiện lần đầu
                tracked_nuts[tracked_nuts_count++] = {
                    .id = ++nuts_id_counter,
                    .x = det_nuts[d].x,
                    .y = det_nuts[d].y,
                    .rx = det_nuts[d].rx,
                    .ry = det_nuts[d].ry,
                    .rw = det_nuts[d].rw,
                    .rh = det_nuts[d].rh,
                    .disappeared = 0,
                    .matched = true};
                total_nuts++;
            }
        }
    }

    int new_nuts_count = 0;
    for (int t = 0; t < tracked_nuts_count; t++)
    {
        if (!tracked_nuts[t].matched)
            tracked_nuts[t].disappeared++;
        if (tracked_nuts[t].disappeared <= MAX_DISAPPEARED)
        {
            tracked_nuts[new_nuts_count++] = tracked_nuts[t];
        }
        else if (dormant_count < MAX_DORMANT)
        {
            dormant_tracks[dormant_count++] = {
                .id = tracked_nuts[t].id,
                .x = tracked_nuts[t].x,
                .y = tracked_nuts[t].y,
                .type = 2,
                .expire_ms = now_ms + DORMANT_LIFETIME_MS};
        }
    }
    tracked_nuts_count = new_nuts_count;
}

// ----- TRÍCH XUẤT ĐẶC TRƯNG TỪ ai_input_buf (128x128) CHO FOMO -----

static int IRAM_ATTR raw_feature_get_data(size_t offset, size_t length, float *out_ptr)
{
    if (!g_fast_int8_input_buf || !out_ptr)
    {
        return -1;
    }

    for (size_t i = 0; i < length; i++)
    {
        uint8_t val = (uint8_t)(g_fast_int8_input_buf[offset + i] + 128);
        out_ptr[i] = (float)((val << 16) | (val << 8) | val);
    }
    return 0;
}

// ----- TASK AI WORKER BẤT ĐỒNG BỘ (Core 1, Priority 2) -----

void ai_worker_task(void *pvParameters)
{
    signal_t signal;
    signal.total_length = AI_INPUT_W * AI_INPUT_H; // 128 * 128 = 16,384 pixels
    signal.get_data = &raw_feature_get_data;

    while (1)
    {
        if (xSemaphoreTake(xAiTriggerSem, portMAX_DELAY) == pdTRUE)
        {
            uint32_t t_start = millis();
            ei_impulse_result_t result = {0};
            EI_IMPULSE_ERROR res = run_classifier(&signal, &result, false);
            uint32_t t_total = millis() - t_start;
            g_latest_ai_time_ms = (uint16_t)t_total;

            static uint32_t last_ai_log = 0;
            if (millis() - last_ai_log >= 1000)
            {
                last_ai_log = millis();
                Serial.printf("[AI Timing] Tong thoi gian xu ly: %u ms (DSP: %d ms, NN: %d ms) - < 500ms: %s\n",
                              t_total, result.timing.dsp, result.timing.classification,
                              t_total < 500 ? "DAT" : "CHUA DAT");
            }

            if (res == EI_IMPULSE_OK)
            {
                Detection temp_dets[MAX_DETECTIONS];
                int det_cnt = 0;

#if EI_CLASSIFIER_OBJECT_DETECTION == 1
                if (result.bounding_boxes_count > MAX_DETECTIONS)
                {
                    Serial.printf("[AI Tracker] Cảnh báo: Số đối tượng (%d) vượt quá MAX_DETECTIONS (%d)!\n",
                                  (int)result.bounding_boxes_count, MAX_DETECTIONS);
                }
                for (size_t ix = 0; ix < result.bounding_boxes_count && det_cnt < MAX_DETECTIONS; ix++)
                {
                    auto bb = result.bounding_boxes[ix];
                    if (bb.value < CONFIDENCE_THRESHOLD)
                        continue;

                    // Chuyển đổi tọa độ từ không gian AI 128x128 sang không gian Camera 240x240
                    float cx = (bb.x + bb.width / 2.0f) * SCALE_AI_TO_CAM;
                    float cy = (bb.y + bb.height / 2.0f) * SCALE_AI_TO_CAM;

                    uint8_t t = 0;
                    if (strcmp(bb.label, "screw") == 0)
                        t = 1;
                    else if (strcmp(bb.label, "nuts") == 0 || strcmp(bb.label, "nut") == 0)
                        t = 2;

                    if (t != 0)
                    {
                        temp_dets[det_cnt].x = cx;
                        temp_dets[det_cnt].y = cy;
                        temp_dets[det_cnt].rx = (int)(bb.x * SCALE_AI_TO_CAM);
                        temp_dets[det_cnt].ry = (int)(bb.y * SCALE_AI_TO_CAM);
                        temp_dets[det_cnt].rw = (int)(bb.width * SCALE_AI_TO_CAM);
                        temp_dets[det_cnt].rh = (int)(bb.height * SCALE_AI_TO_CAM);
                        temp_dets[det_cnt].type = t;
                        det_cnt++;
                    }
                }
#endif

                if (xSemaphoreTake(xAiMutex, pdMS_TO_TICKS(10)) == pdTRUE)
                {
                    memcpy(g_latest_detections, temp_dets, sizeof(Detection) * det_cnt);
                    g_latest_detections_count = det_cnt;
                    g_has_new_detections = true;
                    xSemaphoreGive(xAiMutex);
                }
            }

            g_ai_worker_busy = false;
        }
    }
}

// ----- TASK CAMERA & STREAM MASTER (Core 1, Priority 3 - ĐẠT >= 30 FPS) -----

void camera_stream_task(void *pvParameters)
{
    uint32_t frame_counter = 0;
    uint32_t last_fps_time = millis();

    while (1)
    {
        if (reset_requested)
        {
            reset_requested = false;
            doResetCounters();
        }

        camera_fb_t *live_fb = esp_camera_fb_get();
        if (!live_fb)
        {
            taskYIELD();
            continue;
        }

        // 1. Nếu AI Worker rảnh, downsample và chuyển đổi trực tiếp sang int8 grayscale siêu tốc (<0.1ms)
        if (!g_ai_worker_busy && g_fast_int8_input_buf)
        {
            upsample96to128_GrayI8((const uint16_t *)live_fb->buf, g_fast_int8_input_buf);
            g_ai_worker_busy = true;
            xSemaphoreGive(xAiTriggerSem);
        }

        // 2. Cập nhật Tracker ngay khi AI có kết quả mới
        if (g_has_new_detections)
        {
            Detection local_dets[MAX_DETECTIONS];
            int local_cnt = -1;

            if (xSemaphoreTake(xAiMutex, 0) == pdTRUE)
            {
                memcpy(local_dets, g_latest_detections, sizeof(Detection) * g_latest_detections_count);
                local_cnt = g_latest_detections_count;
                g_has_new_detections = false;
                xSemaphoreGive(xAiMutex);
            }

            if (local_cnt >= 0)
            {
                processTrackingDetections(local_dets, local_cnt);
            }
        }

        // 3. Vẽ Bounding Box trên khung hình 240x240 mượt mà ở 30 FPS
        for (int i = 0; i < tracked_screws_count; i++)
        {
            if (tracked_screws[i].disappeared <= 2 && tracked_screws[i].rw > 0 && tracked_screws[i].rh > 0)
            {
                drawRectangle((uint8_t *)live_fb->buf, live_fb->width, live_fb->height,
                              tracked_screws[i].rx, tracked_screws[i].ry,
                              tracked_screws[i].rw, tracked_screws[i].rh,
                              255, 0, 0); // Đỏ cho Screws
            }
        }

        for (int i = 0; i < tracked_nuts_count; i++)
        {
            if (tracked_nuts[i].disappeared <= 2 && tracked_nuts[i].rw > 0 && tracked_nuts[i].rh > 0)
            {
                drawRectangle((uint8_t *)live_fb->buf, live_fb->width, live_fb->height,
                              tracked_nuts[i].rx, tracked_nuts[i].ry,
                              tracked_nuts[i].rw, tracked_nuts[i].rh,
                              0, 255, 0); // Xanh lá cho Nuts
            }
        }

        // 4. Đo FPS thực tế tại cảm biến camera
        frame_counter++;
        uint32_t now_ms = millis();
        if (now_ms - last_fps_time >= 1000)
        {
            g_measured_fps = (frame_counter * 1000.0f) / (now_ms - last_fps_time);
            frame_counter = 0;
            last_fps_time = now_ms;
            Serial.printf("[FPS] %.1f | Screws: %d (cur %d) | Nuts: %d (cur %d)\n",
                          g_measured_fps, total_screw, currentScrew, total_nuts, currentNuts);
        }

        // 5. Chuyển giao dữ liệu RGB565 sang Core 0 truyền TCP (chờ tối đa 5ms)
        if (shared_rgb_buf && xSemaphoreTake(xFrameMutex, pdMS_TO_TICKS(5)) == pdTRUE)
        {
            memcpy(shared_rgb_buf, live_fb->buf, CAM_RGB565_SIZE);
            shared_cs = currentScrew;
            shared_cn = currentNuts;
            shared_ts = total_screw;
            shared_tn = total_nuts;
            shared_epoch = current_epoch;
            shared_fps = g_measured_fps;
            shared_ai_time = g_latest_ai_time_ms;
            shared_has_new_frame = true;

            xSemaphoreGive(xFrameMutex);
            xSemaphoreGive(xFrameReadySem);
        }

        esp_camera_fb_return(live_fb);
        // Điều tiết nhịp khung hình ổn định hướng tới mục tiêu 20-30 FPS (Chu kỳ tối thiểu ~33ms)
        static uint32_t last_camera_tick = 0;
        uint32_t now_tick = millis();
        if (last_camera_tick != 0)
        {
            uint32_t elapsed = now_tick - last_camera_tick;
            if (elapsed < 33) // 33ms tương đương 30.3 FPS tối đa
            {
                vTaskDelay(pdMS_TO_TICKS(33 - elapsed));
            }
            else
            {
                taskYIELD();
            }
        }
        last_camera_tick = millis();
    }
}

// ----- TASK STREAMING CAO TỐC QUA TCP (Core 0, Priority 2) -----

#define TCP_TX_BUF_SIZE (sizeof(StreamPacketHeader) + 32768)

static bool send_all(int sock, const uint8_t *data, size_t total_len)
{
    size_t sent = 0;
    int retries = 0;
    while (sent < total_len)
    {
        int ret = send(sock, (const char *)(data + sent), total_len - sent, 0);
        if (ret > 0)
        {
            sent += ret;
            retries = 0;
        }
        else if (ret < 0)
        {
            if ((errno == EAGAIN || errno == EWOULDBLOCK) && ++retries <= 3)
            {
                vTaskDelay(pdMS_TO_TICKS(2));
                continue;
            }
            return false;
        }
        else
        {
            return false;
        }
    }
    return true;
}

void tcp_stream_task(void *pvParameters)
{
    // Cấp phát buffer truyền và buffer ảnh an toàn trong PSRAM/DRAM
    uint8_t *tcp_tx_buf = (uint8_t *)ps_malloc(TCP_TX_BUF_SIZE);
    if (!tcp_tx_buf) tcp_tx_buf = (uint8_t *)malloc(TCP_TX_BUF_SIZE);
    uint8_t *local_rgb_buf = (uint8_t *)ps_malloc(CAM_RGB565_SIZE);
    if (!local_rgb_buf) local_rgb_buf = (uint8_t *)heap_caps_malloc(CAM_RGB565_SIZE, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);

    Serial.printf("[TCP Stream Task] Khởi động trên Core %d | tx_buf: %s | rgb_buf: %s | Free DRAM: %d B\n",
                  xPortGetCoreID(),
                  tcp_tx_buf ? "OK" : "NULL",
                  local_rgb_buf ? "OK" : "NULL",
                  (int)heap_caps_get_free_size(MALLOC_CAP_INTERNAL));

    if (!tcp_tx_buf || !local_rgb_buf)
    {
        Serial.println("[TCP Stream] ERR: Không đủ bộ nhớ cho bộ đệm stream!");
        vTaskDelete(NULL);
        return;
    }

    int stream_sock = -1;
    uint32_t last_reconnect_try = 0;
    uint32_t last_wifi_retry = 0;
    int connect_fail_count = 0;

    static uint32_t tx_frames = 0;
    static uint32_t last_tx_fps_time = millis();

    while (1)
    {
        if (xSemaphoreTake(xFrameReadySem, pdMS_TO_TICKS(50)) == pdTRUE)
        {
            if (WiFi.status() != WL_CONNECTED)
            {
                if (stream_sock >= 0)
                {
                    close(stream_sock);
                    stream_sock = -1;
                }
                uint32_t now = millis();
                if (now - last_wifi_retry >= 3000)
                {
                    last_wifi_retry = now;
                    Serial.println("[WiFi] Đang tự động kết nối lại mạng Wi-Fi...");
                    wifiMulti.run();
                }
                vTaskDelay(pdMS_TO_TICKS(50));
                continue;
            }

            int cs = 0, cn = 0, ep = 0;
            uint32_t ts = 0, tn = 0;
            float fps_val = 0.0f;
            uint16_t ai_time = 0;
            bool got_frame = false;

            if (xSemaphoreTake(xFrameMutex, pdMS_TO_TICKS(10)) == pdTRUE)
            {
                if (shared_has_new_frame && shared_rgb_buf)
                {
                    memcpy(local_rgb_buf, shared_rgb_buf, CAM_RGB565_SIZE);
                    cs = shared_cs;
                    cn = shared_cn;
                    ts = shared_ts;
                    tn = shared_tn;
                    ep = shared_epoch;
                    fps_val = shared_fps;
                    ai_time = shared_ai_time;
                    shared_has_new_frame = false;
                    got_frame = true;
                }
                xSemaphoreGive(xFrameMutex);
            }

            if (!got_frame)
                continue;

            // Kết nối TCP socket thuần POSIX/lwIP tới Server nếu chưa có kết nối sống
            if (stream_sock < 0)
            {
                uint32_t now = millis();
                if (now - last_reconnect_try >= 500)
                {
                    last_reconnect_try = now;

                    IPAddress target_ip = discovered_server_ip;
                    if (target_ip == IPAddress(0, 0, 0, 0) || connect_fail_count >= 2)
                    {
                        target_ip = discoverServerIP(300);
                        if (target_ip != IPAddress(0, 0, 0, 0))
                        {
                            discovered_server_ip = target_ip;
                            connect_fail_count = 0;
                        }
                    }

                    if (target_ip == IPAddress(0, 0, 0, 0))
                    {
                        if (WiFi.gatewayIP() != IPAddress(0, 0, 0, 0))
                            target_ip = WiFi.gatewayIP();
                        else
                            target_ip.fromString(server_host);
                    }

                    Serial.printf("[TCP Stream] Kết nối Server: %s:%d...\n", target_ip.toString().c_str(), server_stream_port);

                    int new_sock = socket(AF_INET, SOCK_STREAM, 0);
                    if (new_sock >= 0)
                    {
                        int flag = 1;
                        setsockopt(new_sock, IPPROTO_TCP, TCP_NODELAY, &flag, sizeof(flag));

                        struct timeval tv;
                        tv.tv_sec = 0;
                        tv.tv_usec = 250000; // 250ms timeout tránh nghẽn luồng
                        setsockopt(new_sock, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
                        setsockopt(new_sock, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

                        int sndbuf = 32768;
                        setsockopt(new_sock, SOL_SOCKET, SO_SNDBUF, &sndbuf, sizeof(sndbuf));

                        struct sockaddr_in serv_addr;
                        memset(&serv_addr, 0, sizeof(serv_addr));
                        serv_addr.sin_family = AF_INET;
                        serv_addr.sin_port = htons(server_stream_port);
                        serv_addr.sin_addr.s_addr = (uint32_t)target_ip;

                        if (connect(new_sock, (struct sockaddr *)&serv_addr, sizeof(serv_addr)) == 0)
                        {
                            stream_sock = new_sock;
                            connect_fail_count = 0;
                            discovered_server_ip = target_ip;
                            Serial.println("[TCP Stream] Kết nối Server THÀNH CÔNG! Bắt đầu truyền hình ảnh cao tốc 20-24 FPS...");

#ifdef TCP_STREAM_TOKEN
                            if (strlen(TCP_STREAM_TOKEN) > 0)
                            {
                                // 1. Nhận chuỗi thử thách CHALLENGE:<nonce>\n từ server (timeout 2000ms)
                                char ch_buf[128];
                                int ch_pos = 0;
                                uint32_t ch_t0 = millis();
                                char nonce[64] = {0};
                                bool got_challenge = false;

                                while (millis() - ch_t0 < 2000)
                                {
                                    char c;
                                    int r = recv(stream_sock, &c, 1, 0);
                                    if (r == 1)
                                    {
                                        if (c == '\n')
                                        {
                                            ch_buf[ch_pos] = '\0';
                                            if (strncmp(ch_buf, "CHALLENGE:", 10) == 0)
                                            {
                                                strncpy(nonce, ch_buf + 10, sizeof(nonce) - 1);
                                                char *p = nonce + strlen(nonce) - 1;
                                                while (p >= nonce && (*p == '\r' || *p == ' ' || *p == '\t'))
                                                    *p-- = '\0';
                                                got_challenge = true;
                                            }
                                            break;
                                        }
                                        else if (ch_pos < (int)sizeof(ch_buf) - 1)
                                        {
                                            ch_buf[ch_pos++] = c;
                                        }
                                    }
                                    else
                                    {
                                        vTaskDelay(pdMS_TO_TICKS(10));
                                    }
                                }

                                if (got_challenge && strlen(nonce) > 0)
                                {
                                    // 2. Challenge-Response: Gửi SHA-256(nonce + ":" + token)
                                    // Tuyệt đối không gửi token nguyên văn (chống nghe lén / giả mạo server trong LAN)
                                    char combined[160];
                                    snprintf(combined, sizeof(combined), "%s:%s", nonce, TCP_STREAM_TOKEN);
                                    char resp_hash[65];
                                    compute_sha256_hex(combined, resp_hash);

                                    char auth_msg[128];
                                    int auth_len = snprintf(auth_msg, sizeof(auth_msg), "AUTH:%s\n", resp_hash);
                                    size_t to_send = (auth_len > 0 && auth_len < (int)sizeof(auth_msg)) ? (size_t)auth_len : sizeof(auth_msg) - 1;
                                    send_all(stream_sock, auth_msg, to_send);
                                }
                                else
                                {
                                    // Máy chủ không gửi CHALLENGE hợp lệ -> TUYỆT ĐỐI KHÔNG gửi token dạng rõ!
                                    // Từ chối kết nối và ngắt socket để chống lộ khóa với máy chủ giả mạo trong LAN.
                                    Serial.println("[TCP Stream] Từ chối Server: Không nhận được CHALLENGE hợp lệ từ máy chủ! Đóng kết nối để bảo vệ khóa bí mật.");
                                    close(stream_sock);
                                    stream_sock = -1;
                                    connect_fail_count++;
                                    continue;
                                }
                            }
#endif
                        }
                        else
                        {
                            close(new_sock);
                            connect_fail_count++;
                            Serial.printf("[TCP Stream] Kết nối thất bại (lần %d). Sẽ tự động thử lại...\n", connect_fail_count);
                        }
                    }
                }
                if (stream_sock < 0)
                {
                    continue;
                }
            }

            // Khóa tắt modem sleep nếu bị driver WiFi tự động kích hoạt lại
            wifi_ps_type_t ps;
            if (esp_wifi_get_ps(&ps) == ESP_OK && ps != WIFI_PS_NONE)
            {
                esp_wifi_set_ps(WIFI_PS_NONE);
            }

            size_t jpg_len = 0;
            uint32_t t_enc_start = millis();

            uint8_t *dest_jpg_ptr = tcp_tx_buf + sizeof(StreamPacketHeader);
            size_t max_jpg_space = TCP_TX_BUF_SIZE - sizeof(StreamPacketHeader);

            // Nén JPEG Màu tự nhiên (RGB565) chất lượng 20
            bool enc_ok = fast_fmt2jpg_into_buffer(local_rgb_buf, CAM_RGB565_SIZE, CAM_W, CAM_H, PIXFORMAT_RGB565, 20, dest_jpg_ptr, max_jpg_space, &jpg_len);
            if (enc_ok && jpg_len > 1400)
            {
                fast_fmt2jpg_into_buffer(local_rgb_buf, CAM_RGB565_SIZE, CAM_W, CAM_H, PIXFORMAT_RGB565, 14, dest_jpg_ptr, max_jpg_space, &jpg_len);
            }

            if (enc_ok && jpg_len > 0)
            {
                uint32_t t_enc = millis() - t_enc_start;

                StreamPacketHeader *pHdr = (StreamPacketHeader *)tcp_tx_buf;
                pHdr->magic = STREAM_MAGIC_V3;
                pHdr->epoch = (uint16_t)ep;
                pHdr->cs = (uint16_t)cs;
                pHdr->cn = (uint16_t)cn;
                pHdr->fps = (uint16_t)(fps_val * 10.0f);
                pHdr->ai_time_ms = ai_time;
                pHdr->version = STREAM_PROTOCOL_VERSION;
                pHdr->ts = (uint32_t)ts;
                pHdr->tn = (uint32_t)tn;
                pHdr->jpg_len = (uint32_t)jpg_len;

                size_t total_tx_len = sizeof(StreamPacketHeader) + jpg_len;

                uint32_t tx_start = millis();
                bool ok = send_all(stream_sock, tcp_tx_buf, total_tx_len);
                if (ok)
                {
                    tx_frames++;
                    uint32_t now = millis();
                    if (now - last_tx_fps_time >= 1000)
                    {
                        float actual_tx_fps = (tx_frames * 1000.0f) / (now - last_tx_fps_time);
                        Serial.printf("[Stream TX] FPS: %.1f | enc: %u ms | size: %u B | send: %u ms\n",
                                      actual_tx_fps, t_enc, jpg_len, now - tx_start);
                        tx_frames = 0;
                        last_tx_fps_time = now;
                    }
                }
                else
                {
                    Serial.printf("[TCP Stream] Gửi thất bại (errno=%d). Đóng socket để kết nối lại...\n", errno);
                    close(stream_sock);
                    stream_sock = -1;
                }
            }

            // Đọc lệnh Reset từ Server phi phong bế với bộ đệm tích lũy đầy đủ 4 bytes
            static uint8_t reset_rx_buf[4];
            static size_t reset_rx_len = 0;

            if (stream_sock < 0)
            {
                reset_rx_len = 0;
            }
            else
            {
                while (stream_sock >= 0 && reset_rx_len < 4)
                {
                    int n = recv(stream_sock, reset_rx_buf + reset_rx_len, 4 - reset_rx_len, MSG_DONTWAIT);
                    if (n > 0)
                    {
                        reset_rx_len += n;
                        if (reset_rx_len == 4)
                        {
                            uint32_t cmd = 0;
                            memcpy(&cmd, reset_rx_buf, 4);
                            reset_rx_len = 0;
                            if ((cmd >> 16) == 0x55AA)
                            {
                                int new_epoch = (int)(cmd & 0xFFFF);
                                if (new_epoch != current_epoch)
                                {
                                    current_epoch = new_epoch;
                                    shared_epoch = current_epoch;
                                    reset_requested = true;
                                    Serial.printf("[TCP Stream] Nhận lệnh Reset từ Server, epoch mới: %d\n", current_epoch);
                                }
                            }
                        }
                    }
                    else if (n == 0)
                    {
                        Serial.println("[TCP Stream] Server đã đóng kết nối (FIN). Tự động kết nối lại...");
                        close(stream_sock);
                        stream_sock = -1;
                        reset_rx_len = 0;
                        break;
                    }
                    else
                    {
                        if (errno != EAGAIN && errno != EWOULDBLOCK)
                        {
                            Serial.printf("[TCP Stream] Lỗi socket recv (errno=%d). Tự động kết nối lại...\n", errno);
                            close(stream_sock);
                            stream_sock = -1;
                            reset_rx_len = 0;
                        }
                        break;
                    }
                }
            }
        }
        else
        {
            taskYIELD();
        }
    }
}

// ----- KHỞI TẠO HỆ THỐNG -----

bool initCamera()
{
    camera_config_t config;
    config.ledc_channel = LEDC_CHANNEL_0;
    config.ledc_timer = LEDC_TIMER_0;
    config.pin_d0 = Y2_GPIO_NUM;
    config.pin_d1 = Y3_GPIO_NUM;
    config.pin_d2 = Y4_GPIO_NUM;
    config.pin_d3 = Y5_GPIO_NUM;
    config.pin_d4 = Y6_GPIO_NUM;
    config.pin_d5 = Y7_GPIO_NUM;
    config.pin_d6 = Y8_GPIO_NUM;
    config.pin_d7 = Y9_GPIO_NUM;
    config.pin_xclk = XCLK_GPIO_NUM;
    config.pin_pclk = PCLK_GPIO_NUM;
    config.pin_vsync = VSYNC_GPIO_NUM;
    config.pin_href = HREF_GPIO_NUM;
    config.pin_sccb_sda = SIOD_GPIO_NUM;
    config.pin_sccb_scl = SIOC_GPIO_NUM;
    config.pin_pwdn = PWDN_GPIO_NUM;
    config.pin_reset = RESET_GPIO_NUM;
    config.xclk_freq_hz = 20000000; // 20 MHz XCLK cho cảm biến OV2640

    config.pixel_format = PIXFORMAT_RGB565;
    config.frame_size = FRAMESIZE_96X96; // 96x96 hình vuông 1:1 siêu tốc (mục tiêu 20-30 FPS)
    config.jpeg_quality = 12;
    config.fb_count = 2; // Double buffering
    config.grab_mode = CAMERA_GRAB_WHEN_EMPTY; // Luôn lấy khung hình mới nhất
    config.fb_location = CAMERA_FB_IN_DRAM; // 18KB lưu trực tiếp trong SRAM nội (0 độ trễ, không xung đột PSRAM)

    esp_err_t err = esp_camera_init(&config);
    if (err != ESP_OK)
    {
        Serial.printf("[Camera] Khởi tạo FRAMESIZE_96X96 thất bại (0x%x), đang giải phóng và thử lại...\n", err);
        esp_camera_deinit();
        delay(200);
        err = esp_camera_init(&config);
        if (err != ESP_OK)
        {
            return false;
        }
    }

    // Tinh chỉnh phần cứng cảm biến OV2640 cho chất lượng hiển thị sắc nét nhất
    sensor_t *s = esp_camera_sensor_get();
    if (s != NULL)
    {
        s->set_brightness(s, 1);    // Tăng sáng (+1)
        s->set_contrast(s, 1);      // Tăng tương phản (+2) tách rõ các rãnh ren ốc
        s->set_saturation(s, 2);    // Tăng độ bão hòa màu sắc tươi sáng (+2)
        s->set_special_effect(s, 0);// 0: Màu tự nhiên (RGB Color), không đen trắng
        s->set_sharpness(s, 2);     // Sắc nét tối đa (+2)
        s->set_denoise(s, 1);       // Bộ lọc khử nhiễu cảm biến
        s->set_whitebal(s, 1);      // Tự động cân bằng trắng
        s->set_awb_gain(s, 1);      // Tự động điều chỉnh Gain AWB
        s->set_wb_mode(s, 0);       // Chế độ AWB tự động
        s->set_gain_ctrl(s, 1);     // Auto Gain Control
        s->set_exposure_ctrl(s, 1); // Auto Exposure Control
    }

    return true;
}

void connectWiFi()
{
    WiFi.persistent(false);
    WiFi.disconnect(true);
    delay(100);

    WiFi.mode(WIFI_STA);
    WiFi.setAutoReconnect(true);
    WiFi.setSleep(false);
    
    // Tắt triệt để chế độ tiết kiệm năng lượng ở tầng phần cứng WiFi MAC
    esp_wifi_set_ps(WIFI_PS_NONE);

    // Đặt công suất phát RF ở 19.5dBm
    WiFi.setTxPower(WIFI_POWER_19_5dBm);

    // Đăng ký bộ lắng nghe sự kiện mạng để chẩn đoán trạng thái
    WiFi.onEvent([](WiFiEvent_t event, WiFiEventInfo_t info) {
        if (event == ARDUINO_EVENT_WIFI_STA_DISCONNECTED)
        {
            Serial.printf("[WiFi] Ngắt kết nối (Mã lỗi: %d)\n", info.wifi_sta_disconnected.reason);
        }
        else if (event == ARDUINO_EVENT_WIFI_STA_GOT_IP)
        {
            Serial.printf("[WiFi] Đã kết nối và nhận IP: %s\n", WiFi.localIP().toString().c_str());
            esp_wifi_set_ps(WIFI_PS_NONE); // Khóa tắt modem sleep ngay khi nhận IP
            WiFi.setTxPower(WIFI_POWER_19_5dBm); // Đẩy công suất phát tối đa
        }
    });

    // Cấu hình danh sách Wi-Fi đa AP qua WiFiMulti
    wifiMulti.addAP(WIFI_SSID1, WIFI_PASS1);
    wifiMulti.addAP(WIFI_SSID2, WIFI_PASS2);

    Serial.printf("\n[WiFi] Đang kết nối tới một trong các mạng Wi-Fi đã cấu hình ('%s', '%s')...\n",
                  WIFI_SSID1, WIFI_SSID2);

    int timeout = 0;
    while (wifiMulti.run() != WL_CONNECTED && timeout < 40)
    {
        delay(250);
        Serial.print(".");
        timeout++;
    }

    // Thử lại lần 2 nếu lần 1 chưa kết nối kịp
    if (WiFi.status() != WL_CONNECTED)
    {
        Serial.println("\n[WiFi] Thử lại lần 2 qua WiFiMulti...");
        WiFi.disconnect();
        delay(100);
        timeout = 0;
        while (wifiMulti.run() != WL_CONNECTED && timeout < 35)
        {
            delay(250);
            Serial.print(".");
            timeout++;
        }
    }

    if (WiFi.status() == WL_CONNECTED)
    {
        esp_wifi_set_ps(WIFI_PS_NONE); // Khóa tắt hoàn toàn modem sleep sau khi liên kết AP
        WiFi.setTxPower(WIFI_POWER_19_5dBm); // Phát công suất cực đại 19.5dBm
        Serial.printf("\n[WiFi] Kết nối THÀNH CÔNG tới mạng '%s'!\n", WiFi.SSID().c_str());
        Serial.printf("[WiFi] IP ESP32: %s\n", WiFi.localIP().toString().c_str());
        Serial.printf("[WiFi] Gateway IP (Server): %s\n", WiFi.gatewayIP().toString().c_str());
        Serial.printf("[WiFi] Cường độ tín hiệu RSSI: %d dBm\n", WiFi.RSSI());

        discovered_server_ip = discoverServerIP(350);
        if (discovered_server_ip == IPAddress(0, 0, 0, 0) && WiFi.gatewayIP() != IPAddress(0, 0, 0, 0))
        {
            discovered_server_ip = WiFi.gatewayIP();
        }
    }
    else
    {
        Serial.println("\n[WiFi] Chưa thể kết nối, sẽ tự động kết nối lại nền...");
    }
}

void setup()
{
    esp_log_level_set("cam_hal", ESP_LOG_NONE);
    esp_log_level_set("camera", ESP_LOG_ERROR);
    Serial.begin(115200);
    delay(500);

    // 1. Kiểm tra phần cứng PSRAM bắt buộc cho Edge Impulse FOMO Model
    if (!psramInit() || !psramFound())
    {
        Serial.println("\n=======================================================");
        Serial.println("[LỖI FATAL] Không tìm thấy PSRAM trên ESP32-S3!");
        Serial.println("[LỖI FATAL] Mô hình AI FOMO yêu cầu Tensor Arena 655.360 bytes (~640KB).");
        Serial.println("[LỖI FATAL] SRAM nội của ESP32-S3 (~320KB) không đủ để chạy mô hình.");
        Serial.println("[LỖI FATAL] Vui lòng sử dụng ESP32-S3 phiên bản có Octal PSRAM (N8R8 / N16R8)!");
        Serial.println("=======================================================\n");
        while (1)
        {
            delay(1000);
        }
    }

    size_t total_psram = ESP.getPsramSize();
    size_t free_psram = ESP.getFreePsram();
    Serial.printf("[Hệ thống] Đã tìm thấy PSRAM: Tổng %u bytes (%.1f MB), Còn trống %u bytes\n",
                  total_psram, total_psram / (1024.0f * 1024.0f), free_psram);

    if (free_psram < EI_CLASSIFIER_TFLITE_LARGEST_ARENA_SIZE)
    {
        Serial.printf("[LỖI FATAL] PSRAM còn trống (%u bytes) nhỏ hơn Tensor Arena (%u bytes)!\n",
                      free_psram, (uint32_t)EI_CLASSIFIER_TFLITE_LARGEST_ARENA_SIZE);
        while (1)
        {
            delay(1000);
        }
    }

    // Cấp phát buffer RGB565 chia sẻ giữa Core 1 và Core 0 (18,432 bytes trong SRAM nội siêu tốc)
    shared_rgb_buf = (uint8_t *)heap_caps_malloc(CAM_RGB565_SIZE, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    if (!shared_rgb_buf) shared_rgb_buf = (uint8_t *)ps_malloc(CAM_RGB565_SIZE);
    if (!shared_rgb_buf)
    {
        Serial.println("[Hệ thống] LỖI FATAL: Không thể cấp phát shared_rgb_buf!");
        while (1) delay(1000);
    }

    // Cấp phát & khởi tạo bảng LUT RGB565 sang int8 grayscale (64KB trong PSRAM, giải phóng 64KB SRAM nội)
    rgb565_to_gray_lut = (int8_t *)ps_malloc(65536);
    if (!rgb565_to_gray_lut) rgb565_to_gray_lut = (int8_t *)heap_caps_malloc(65536, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    if (!rgb565_to_gray_lut)
    {
        Serial.println("[Hệ thống] LỖI FATAL: Không thể cấp phát rgb565_to_gray_lut!");
        while (1) delay(1000);
    }

    for (int i = 0; i < 65536; i++)
    {
        uint8_t b0 = (uint8_t)(i & 0xFF);
        uint8_t b1 = (uint8_t)((i >> 8) & 0xFF);
        uint32_t r = b0 & 0xF8;
        uint32_t g = ((b0 & 0x07) << 5) | ((b1 & 0xE0) >> 3);
        uint32_t b = (b1 & 0x1F) << 3;
        int32_t gray = (19595 * r + 38469 * g + 7471 * b) >> 16;
        int32_t val = gray - 128;
        if (val < -128) val = -128;
        if (val > 127) val = 127;
        rgb565_to_gray_lut[i] = (int8_t)val;
    }
    Serial.println("[Hệ thống] Đã khởi tạo bảng LUT chuyển đổi RGB565->Int8 Grayscale (64KB PSRAM)");

    // Cấp phát buffer int8 cho ngõ vào mô hình FOMO (16KB trong DRAM nội 0-wait-state)
    g_fast_int8_input_buf = (int8_t *)heap_caps_malloc(AI_INPUT_W * AI_INPUT_H, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    if (!g_fast_int8_input_buf)
    {
        g_fast_int8_input_buf = (int8_t *)ps_malloc(AI_INPUT_W * AI_INPUT_H);
    }
    if (!g_fast_int8_input_buf)
    {
        Serial.println("[Hệ thống] LỖI FATAL: Không thể cấp phát g_fast_int8_input_buf!");
        while (1) delay(1000);
    }
    Serial.printf("[Hệ thống] Đã cấp phát buffer ngõ vào FOMO 128x128 (%s)\n",
                  esp_ptr_internal(g_fast_int8_input_buf) ? "Internal SRAM siêu tốc" : "PSRAM");

    initLCD();
    connectWiFi();

    if (!initCamera())
    {
        Serial.println("[Camera] Khởi tạo Camera THẤT BẠI!");
        while (1)
            delay(1000);
    }
    Serial.println("[Camera] Khởi tạo Camera THÀNH CÔNG (96x96 RGB565 trong SRAM, Upsampler 96x96 -> 128x128 cho AI)");

    xFrameMutex = xSemaphoreCreateMutex();
    xFrameReadySem = xSemaphoreCreateBinary();

    xAiMutex = xSemaphoreCreateMutex();
    xAiTriggerSem = xSemaphoreCreateBinary();

    if (!xFrameMutex || !xFrameReadySem || !xAiMutex || !xAiTriggerSem)
    {
        Serial.println("[Hệ thống] LỖI FATAL: Không thể khởi tạo Semaphore / Mutex!");
        while (1) delay(1000);
    }

    // 1. Core 1 - Camera Stream Task: Chạy liên tục ở tốc độ 20-30 FPS (Ưu tiên: 3)
    xTaskCreatePinnedToCore(
        camera_stream_task,
        "Cam_Stream_Task",
        1024 * 8,
        NULL,
        3,
        NULL,
        1);

    // 2. Core 1 - AI Worker Task: Chạy suy luận FOMO 128x128 tăng tốc SIMD bất đồng bộ (Ưu tiên: 2)
    xTaskCreatePinnedToCore(
        ai_worker_task,
        "AI_Worker_Task",
        1024 * 16,
        NULL,
        2,
        NULL,
        1);

    // 3. Core 0 - TCP Stream Task: Nén JPEG và truyền mạng socket TCP (Ưu tiên: 2)
    // Tăng stack lên 20KB để frame2jpg (Huffman + DCT tables) và WiFiClient không bao giờ tràn stack
    xTaskCreatePinnedToCore(
        tcp_stream_task,
        "TCP_Stream_Task",
        1024 * 8,
        NULL,
        2,
        NULL,
        0);

    // 4. Core 0 - LCD Task: Cập nhật màn hình LCD 1602 định kỳ (Ưu tiên thấp: 1)
    xTaskCreatePinnedToCore(
        lcd_task,
        "LCD_Task",
        4096,
        NULL,
        1,
        NULL,
        0);

    delay(200);
}

void loop()
{
    vTaskDelay(pdMS_TO_TICKS(1000));
}
