// ============================================================================
// CHƯƠNG TRÌNH ESP32-S3 CAMERA TINYML (FOMO 128x128 Grayscale -> Lưới 64x64, AI < 0.5s)
// - Model AI: Edge Impulse FOMO MobileNetV2 0.35 INT8 (tự động đọc kích thước & kênh từ SDK)
// - Camera: OV2640 HVGA (480x320 RGB565 trong PSRAM) -> Center-Crop 320x320 sắc nét
// - Tối ưu bộ nhớ & hiệu năng:
//     + Persistent TFLite Micro Interpreter + ESP-NN S3 DRAM Scratchpad (2x32KB + 12KB)
//     + Dual-Core Work-Stealing (Direct Task Notify) + Fused 1x1 Conv2D PIE SIMD ASM
//     + DRAM Dual-Core ADD + 2x Fast ResizeNearestNeighbor + Softmax LUT (< 500ms/lần)
//     + DSP RGB565 -> Int8 RGB/Grayscale trực tiếp qua LUT + Triple-Buffer Zero-Copy TCP Stream
// - Bất đồng bộ FreeRTOS (Tránh starvation Watchdog IDLE0, không ngắt luồng Web):
//     + Core 1: AI Worker FOMO phối hợp AI_Helper_C0 trên Core 0
//     + Core 0: Camera Capture + TCP JPEG Streamer (320x320) + WiFi + LCD 1602 I2C
// - Mạng: Hỗ trợ WiFiMulti tự động kết nối & UDP Auto-Discovery có chữ ký SHA-256
// - Cổng Server: 5001 (TCP Stream), 5002 (UDP Discovery), 5000 (Flask Web)
// ============================================================================

#include <Arduino.h>
#include <esp_camera.h>
#include <do_an_inferencing.h>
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
#include "edge-impulse-sdk/porting/espressif/ESP-NN/include/esp_nn_dualcore.h"

// ----- TĂNG TỐC ESP-NN S3: DRAM SCRATCHPAD + DUAL-CORE WORK-STEALING -----
// Cấp phát 2 vùng đệm DRAM nội 32KB (16-byte aligned) cho Core 0 & Core 1 + vùng tham số 12KB
// giúp loại bỏ hoàn toàn bản sao đệm PSRAM (~5.95MB/frame) và chia tải suy luận an toàn trên cả 2 lõi.
static uint8_t *g_nn_worker_dram_raw[2] = {NULL, NULL};
static uint8_t *g_nn_worker_dram[2] = {NULL, NULL};
static uint8_t *g_nn_shared_filter_raw = NULL;
static int8_t  *g_nn_shared_filter_dram = NULL;
static int32_t *g_nn_shared_bias_dram = NULL;
static int32_t *g_nn_shared_shift_dram = NULL;
static int32_t *g_nn_shared_mult_dram = NULL;
static volatile int g_nn_dram_ready_flag = 0;
static volatile int g_nn_dualcore_ready_flag = 0;

static TaskHandle_t g_nn_helper_task_handle = NULL;
static TaskHandle_t g_nn_caller_task_handle = NULL;

// 0 = IDLE, 1 = PENDING (Core 1 posted), 2 = RUNNING (Core 0 claimed)
static volatile int32_t g_nn_helper_state = 0;
// Cờ báo Core 0 đang nén JPEG -> Core 1 bỏ qua dispatch sang Core 0 ở lớp hiện tại để tránh stall
static volatile bool g_core0_busy_streaming = false;
static volatile bool g_tcp_wants_core0 = false;
static volatile bool g_frame_waiting_for_tx = false;
static volatile bool g_priority_tx_frame = false;

static struct {
    esp_nn_parallel_worker_fn_t fn;
    void *ctx;
    volatile int32_t next_unit;
    int32_t total_units;
    int32_t chunk_size;
} g_nn_job;

static void ai_helper_task(void *pvParameters)
{
    uint32_t last_yield_ms = millis();
    while (1)
    {
        if (ulTaskNotifyTake(pdTRUE, portMAX_DELAY) > 0)
        {
            int32_t expected = 1;
            if (__atomic_compare_exchange_n(&g_nn_helper_state, &expected, 2, false,
                                            __ATOMIC_ACQ_REL, __ATOMIC_RELAXED))
            {
                esp_nn_parallel_worker_fn_t fn = g_nn_job.fn;
                void *ctx = g_nn_job.ctx;
                int32_t total = g_nn_job.total_units;
                int32_t chunk = g_nn_job.chunk_size;
                TaskHandle_t caller = g_nn_caller_task_handle;

                while (1)
                {
                    int32_t start = __atomic_fetch_add(&g_nn_job.next_unit, chunk, __ATOMIC_RELAXED);
                    if (start >= total)
                        break;
                    int32_t end = start + chunk;
                    if (end > total)
                        end = total;
                    fn(0, start, end, ctx);
                }

                __atomic_store_n(&g_nn_helper_state, 0, __ATOMIC_RELEASE);
                if (caller)
                {
                    xTaskNotifyGive(caller);
                }

                // Nhường Core 0 sạch sẽ giữa các lớp nếu TCP Stream cần nén hoặc định kỳ 120ms reset Watchdog IDLE0
                uint32_t now = millis();
                if (g_tcp_wants_core0 || g_core0_busy_streaming || (now - last_yield_ms >= 120))
                {
                    last_yield_ms = now;
                    vTaskDelay(1);
                }
            }
        }
    }
}

extern "C" void esp_nn_dualcore_init(void)
{
    if (g_nn_dram_ready_flag)
        return;

    for (int i = 0; i < 2; i++)
    {
        g_nn_worker_dram_raw[i] = (uint8_t *)heap_caps_malloc(ESP_NN_WORKER_DRAM_SIZE + 16, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
        if (g_nn_worker_dram_raw[i])
        {
            uintptr_t addr = ((uintptr_t)g_nn_worker_dram_raw[i] + 15) & ~(uintptr_t)15;
            g_nn_worker_dram[i] = (uint8_t *)addr;
        }
    }

    g_nn_shared_filter_raw = (uint8_t *)heap_caps_malloc(ESP_NN_SHARED_FILTER_DRAM_SIZE + 16, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    if (g_nn_shared_filter_raw)
    {
        uintptr_t addr = ((uintptr_t)g_nn_shared_filter_raw + 15) & ~(uintptr_t)15;
        g_nn_shared_filter_dram = (int8_t *)addr;
    }

    g_nn_shared_bias_dram  = (int32_t *)heap_caps_malloc(ESP_NN_MAX_CHANNELS_DRAM * sizeof(int32_t), MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    g_nn_shared_shift_dram = (int32_t *)heap_caps_malloc(ESP_NN_MAX_CHANNELS_DRAM * sizeof(int32_t), MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    g_nn_shared_mult_dram  = (int32_t *)heap_caps_malloc(ESP_NN_MAX_CHANNELS_DRAM * sizeof(int32_t), MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);

    if (g_nn_worker_dram[0] && g_nn_worker_dram[1] && g_nn_shared_filter_dram &&
        g_nn_shared_bias_dram && g_nn_shared_shift_dram && g_nn_shared_mult_dram)
    {
        g_nn_dram_ready_flag = 1;
        // Core 0 Priority 3 (ngang Camera, cao hơn TCP Stream Pri 2 -> không bị ngắt giữa chunk gây stall Core 1,
        // dùng Direct Task Notification nhanh hơn ~45% so với binary semaphore)
        if (xTaskCreatePinnedToCore(ai_helper_task, "AI_Helper_C0", 1024 * 6, NULL, 3, &g_nn_helper_task_handle, 0) == pdPASS)
        {
            g_nn_dualcore_ready_flag = 1;
        }
        Serial.printf("[ESP-NN S3] DRAM Scratchpad OK (2x32KB + 12KB) | Dual-Core: %s | Free DRAM: %u KB\n",
                      g_nn_dualcore_ready_flag ? "ON" : "OFF",
                      (unsigned int)(heap_caps_get_free_size(MALLOC_CAP_INTERNAL) / 1024));
    }
    else
    {
        Serial.printf("[ESP-NN S3] CANH BAO: Khong du DRAM noi cho scratchpad! Free DRAM: %u KB\n",
                      (unsigned int)(heap_caps_get_free_size(MALLOC_CAP_INTERNAL) / 1024));
    }
}

extern "C" int esp_nn_dram_ready(void)
{
    return g_nn_dram_ready_flag;
}

extern "C" uint8_t *esp_nn_get_worker_dram(int worker_id)
{
    return g_nn_worker_dram[(worker_id == 0) ? 0 : 1];
}

extern "C" int8_t *esp_nn_get_shared_filter_dram(void)
{
    return g_nn_shared_filter_dram;
}

extern "C" int32_t *esp_nn_get_shared_bias_dram(void)
{
    return g_nn_shared_bias_dram;
}

extern "C" int32_t *esp_nn_get_shared_shift_dram(void)
{
    return g_nn_shared_shift_dram;
}

extern "C" int32_t *esp_nn_get_shared_mult_dram(void)
{
    return g_nn_shared_mult_dram;
}

extern "C" void esp_nn_run_parallel(esp_nn_parallel_worker_fn_t fn, void *ctx, int32_t total_units, int32_t chunk_size)
{
    if (!fn || total_units <= 0)
        return;
    if (chunk_size <= 0)
        chunk_size = 1;

    if (!g_nn_dualcore_ready_flag || !g_nn_helper_task_handle || g_core0_busy_streaming || total_units <= chunk_size)
    {
        fn(1, 0, total_units, ctx);
        return;
    }

    g_nn_caller_task_handle = xTaskGetCurrentTaskHandle();
    g_nn_job.fn = fn;
    g_nn_job.ctx = ctx;
    g_nn_job.next_unit = 0;
    g_nn_job.total_units = total_units;
    g_nn_job.chunk_size = chunk_size;
    __atomic_store_n(&g_nn_helper_state, 1, __ATOMIC_RELEASE);

    xTaskNotifyGive(g_nn_helper_task_handle);

    while (1)
    {
        int32_t start = __atomic_fetch_add(&g_nn_job.next_unit, chunk_size, __ATOMIC_RELAXED);
        if (start >= total_units)
            break;
        int32_t end = start + chunk_size;
        if (end > total_units)
            end = total_units;
        fn(1, start, end, ctx);
    }

    int32_t expected = 1;
    if (!__atomic_compare_exchange_n(&g_nn_helper_state, &expected, 0, false,
                                     __ATOMIC_ACQ_REL, __ATOMIC_RELAXED))
    {
        // Core 0 da nhan job -> cho Core 0 ket thuc chunk hien tai de khong tranh chap arena
        ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
    }
}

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

static bool send_all(int sock, const void *buf, size_t total_len)
{
    const uint8_t *p = (const uint8_t *)buf;
    size_t sent = 0;
    int retries = 0;
    while (sent < total_len)
    {
        int ret = send(sock, (const char *)(p + sent), total_len - sent, 0);
        if (ret > 0)
        {
            sent += (size_t)ret;
            retries = 0;
        }
        else if (ret < 0)
        {
            if ((errno == EAGAIN || errno == EWOULDBLOCK) && ++retries <= 15)
            {
                vTaskDelay(pdMS_TO_TICKS(10));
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

// ----- CẤP PHÁT BỘ NHỚ TENSOR ARENA VÀO 8MB OCTAL PSRAM -----
// Edge Impulse khai báo ei_malloc, ei_calloc, ei_free là weak symbol (C++ linkage).
// Ghi đè trực tiếp để Tensor Arena (~3.1MB với ESP-NN S3) được cấp phát vào 8MB OPI PSRAM,
// tránh hoàn toàn lỗi AllocateTensors() failed và không làm cạn kiệt DRAM nội (~320KB).
void *ei_malloc(size_t size)
{
    void *p = heap_caps_malloc(size, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!p && size <= 32768)
    {
        p = heap_caps_malloc(size, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    }
    return p;
}

void *ei_calloc(size_t nitems, size_t size)
{
    size_t total = nitems * size;
    void *p = heap_caps_calloc(nitems, size, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!p && total <= 32768)
    {
        p = heap_caps_calloc(nitems, size, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    }
    return p;
}

void ei_free(void *ptr)
{
    heap_caps_free(ptr);
}

// ----- CẤU HÌNH ĐỘ PHÂN GIẢI CAMERA & MÔ HÌNH AI -----

// Độ phân giải ngõ vào mô hình Edge Impulse FOMO (đọc động từ model_metadata.h)
#define AI_INPUT_W EI_CLASSIFIER_INPUT_WIDTH
#define AI_INPUT_H EI_CLASSIFIER_INPUT_HEIGHT
#define AI_INPUT_CHANNELS (EI_CLASSIFIER_NN_INPUT_FRAME_SIZE / EI_CLASSIFIER_RAW_SAMPLE_COUNT)
#define AI_COLOR_MODE ((AI_INPUT_CHANNELS == 1) ? "Grayscale" : "RGB")
#define AI_RGB565_SIZE (AI_INPUT_W * AI_INPUT_H * 2)

// Độ phân giải Camera hiển thị trên Web & cấp cho AI (320x320 hình vuông 1:1 sắc nét)
// OV2640 chụp HVGA (480x320 RGB565) rồi cắt giữa (center-crop) ra đúng 320x320 gốc
#define CAM_CAPTURE_W 480
#define CAM_CAPTURE_H 320
#define CAM_W 320
#define CAM_H 320
#define CAM_CROP_X ((CAM_CAPTURE_W - CAM_W) / 2) // 80 px mỗi bên
#define CAM_RGB565_SIZE (CAM_W * CAM_H * 2)      // 204,800 bytes

// Tỉ lệ scale tọa độ từ AI (AI_INPUT_W x AI_INPUT_H) sang Camera hiển thị (320x320)
static const float SCALE_AI_TO_CAM = (float)CAM_W / (float)AI_INPUT_W;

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

    // 1. Nếu đang kết nối Windows Mobile Hotspot trực tiếp (subnet 192.168.137.x):
    // Gateway IP luôn là máy tính chủ quản
    if (localIP[0] == 192 && localIP[1] == 168 && localIP[2] == 137)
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

#define CONFIDENCE_THRESHOLD 0.50f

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
    float fx, fy, fw, fh; // Tọa độ & kích thước khung đã làm mượt (chống rung khi vật đứng yên)
    int rx, ry, rw, rh;
    int disappeared;
    uint8_t seen_frames;  // Số khung liên tiếp nhìn thấy (xác nhận >= 2 khung để chống đếm ảo 1 khung nhiễu)
    bool counted;         // Đã cộng vào tổng bộ đếm hay chưa
    bool matched;
};

#define MAX_TRACKED 40
// Bán kính ghép vết trong không gian 320x320 (tối ưu cho FOMO 256x256 lưới 64x64 khi vít đặt song song liên tiếp)
#define DIST_THRESHOLD 55.0f
#define DIST_THRESHOLD_SQ (DIST_THRESHOLD * DIST_THRESHOLD) // 3025.0f
#define MAX_DISAPPEARED 5
#define MIN_CONFIRM_FRAMES 2

TrackedObject tracked_screws[MAX_TRACKED];
int tracked_screws_count = 0;
int screw_id_counter = 0;

TrackedObject tracked_nuts[MAX_TRACKED];
int tracked_nuts_count = 0;
int nuts_id_counter = 0;

// Bộ đệm lưu vết các đối tượng vừa mất dấu (chống đếm trùng khi bị che khuất tạm thời tại đúng vị trí cũ)
struct DormantTrack
{
    int id;
    float x;
    float y;
    uint8_t type; // 1 = screw, 2 = nuts
    uint32_t expire_ms;
};
#define MAX_DORMANT 40
#define DORMANT_LIFETIME_MS 4000      // Giữ vết 4.0 giây khi vật thể bị che khuất/chói sáng tạm thời
#define DORMANT_DIST_THRESHOLD 22.0f  // Bán kính hẹp 22px/320px để chống đếm trùng mà không nuốt vít đặt sát kế bên
static DormantTrack dormant_tracks[MAX_DORMANT];
static int dormant_count = 0;

// Giao tiếp liên tác vụ Zero-Copy Triple-Buffer (Camera Task <-> TCP Stream Task trên Core 0)
SemaphoreHandle_t xFrameMutex = NULL;
SemaphoreHandle_t xFrameReadySem = NULL;

static uint8_t *g_rgb_write_buf = NULL;  // Bộ đệm đang ghi bởi camera_stream_task (320x320 RGB565)
static uint8_t *g_rgb_ready_buf = NULL;  // Hộp thư chia sẻ dưới xFrameMutex (hoán đổi con trỏ 0-copy)
static uint8_t *g_rgb_encode_buf = NULL; // Bộ đệm đang nén JPEG bởi tcp_stream_task (320x320 RGB565)
static bool shared_has_new_frame = false;
static int shared_cs = 0, shared_cn = 0;
static uint32_t shared_ts = 0, shared_tn = 0;
static int shared_epoch = 0;
static float shared_fps = 0.0f;

int current_epoch = 0;
static volatile int g_pending_reset_epoch = 0;
volatile bool reset_requested = false;
static volatile bool g_lcd_force_refresh = false;

// Đo lường FPS thực tế của luồng Camera 320x320
static float g_measured_fps = 0.0f;

// ----- CẤU TRÚC GIAO TIẾP ASYNC AI (Core 1) & CAMERA (Core 0) -----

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
static TaskHandle_t g_cam_task_handle = NULL;
static volatile bool g_ai_worker_busy = false;

// Buffer 320x320 RGB565 sạch truyền trực tiếp vào Edge Impulse FOMO DSP (~2-3ms, không qua float)
extern "C" {
    uint8_t *g_fast_rgb565_input_buf = NULL;
}
// Bộ đệm phân tích tương phản cục bộ 160x160 trong PSRAM (~226 KB) tinh chỉnh khung ốc vít sau FOMO:
// diệt triệt để tách khung trên 1 vít đơn và tách chính xác cụm 2..10 vít đặt chụm/xòe quạt sát nhau.
#define SEG_W 160
#define SEG_H 160
#define SEG_PIXELS (SEG_W * SEG_H)
#define SEG_INTEG_W (SEG_W + 1)
static uint8_t  *g_ai_gray160  = NULL;
static uint8_t  *g_seg_work1   = NULL;
static uint8_t  *g_seg_diff160 = NULL;
static int32_t  *g_seg_integ   = NULL;
static uint16_t *g_seg_bfs_q   = NULL;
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

// ----- HÀM CẮT GIỮA (CENTER-CROP) HVGA 480x320 -> 320x320 RGB565 NGUYÊN BẢN -----

static void centerCropTo320x320_RGB565(const uint8_t *src, int src_w, int src_h, uint8_t *dst)
{
    if (src_w == CAM_W && src_h == CAM_H)
    {
        memcpy(dst, src, CAM_RGB565_SIZE);
        return;
    }

    if (src_w >= CAM_W && src_h >= CAM_H)
    {
        const int crop_x = (src_w - CAM_W) / 2;
        const int crop_y = (src_h - CAM_H) / 2;
        const size_t src_stride = (size_t)src_w * 2;
        const size_t dst_stride = (size_t)CAM_W * 2;
        const uint8_t *src_row = src + ((size_t)crop_y * src_stride) + ((size_t)crop_x * 2);
        uint8_t *dst_row = dst;

        for (int y = 0; y < CAM_H; y++)
        {
            memcpy(dst_row, src_row, dst_stride);
            src_row += src_stride;
            dst_row += dst_stride;
        }
    }
    else
    {
        // Fallback nếu cảm biến trả kích thước nhỏ hơn 320x320 (tránh đọc vượt bộ đệm)
        const uint16_t *src16 = (const uint16_t *)src;
        uint16_t *dst16 = (uint16_t *)dst;
        for (int y = 0; y < CAM_H; y++)
        {
            int sy = (y * src_h) / CAM_H;
            const uint16_t *srow = src16 + (sy * src_w);
            uint16_t *drow = dst16 + (y * CAM_W);
            for (int x = 0; x < CAM_W; x++)
            {
                drow[x] = srow[(x * src_w) / CAM_W];
            }
        }
    }
}

// ----- HÀM SCALE NHANH 320x320 RGB565 -> AI_INPUT_W x AI_INPUT_H RGB565 (BILINEAR CHỐNG RĂNG CƯA TRONG DRAM, ~3ms) -----

static void IRAM_ATTR resize320ToAI_RGB565(const uint8_t *src, uint8_t *dst)
{
#if (AI_INPUT_W == CAM_W) && (AI_INPUT_H == CAM_H)
    memcpy(dst, src, CAM_RGB565_SIZE);
#elif (CAM_W == AI_INPUT_W * 2) && (CAM_H == AI_INPUT_H * 2)
    // Đường tối ưu 2:1 (320x320 -> 160x160): lọc trung bình 2x2 số nguyên thuần (không nhân, < 2ms trong DRAM)
    uint8_t row0[CAM_W * 2];
    uint8_t row1[CAM_W * 2];
    uint8_t out_row[AI_INPUT_W * 2];

    for (int y = 0; y < AI_INPUT_H; y++)
    {
        const size_t sy = (size_t)(y * 2);
        memcpy(row0, src + sy * CAM_W * 2, CAM_W * 2);
        memcpy(row1, src + (sy + 1) * CAM_W * 2, CAM_W * 2);

        const uint8_t *p0 = row0;
        const uint8_t *p1 = row1;
        uint8_t *op = out_row;

        for (int x = 0; x < AI_INPUT_W; x++)
        {
            uint8_t a0 = p0[0], a1 = p0[1], b0 = p0[2], b1 = p0[3];
            uint8_t c0 = p1[0], c1 = p1[1], d0 = p1[2], d1 = p1[3];
            p0 += 4;
            p1 += 4;

            uint32_t r = ((uint32_t)(a0 >> 3) + (b0 >> 3) + (c0 >> 3) + (d0 >> 3) + 2U) >> 2;
            uint32_t g = (((uint32_t)(a0 & 7) << 3) | (a1 >> 5))
                       + (((uint32_t)(b0 & 7) << 3) | (b1 >> 5))
                       + (((uint32_t)(c0 & 7) << 3) | (c1 >> 5))
                       + (((uint32_t)(d0 & 7) << 3) | (d1 >> 5));
            g = (g + 2U) >> 2;
            uint32_t b = ((uint32_t)(a1 & 31) + (b1 & 31) + (c1 & 31) + (d1 & 31) + 2U) >> 2;

            op[0] = (uint8_t)((r << 3) | (g >> 3));
            op[1] = (uint8_t)(((g & 7) << 5) | b);
            op += 2;
        }
        memcpy(dst + (size_t)y * AI_INPUT_W * 2, out_row, AI_INPUT_W * 2);
    }
#else
    static bool lut_init = false;
    static uint16_t x0_lut[AI_INPUT_W];
    static uint8_t  xf_lut[AI_INPUT_W]; // 0..16 fixed-point weight
    static uint16_t y0_lut[AI_INPUT_H];
    static uint8_t  yf_lut[AI_INPUT_H];
    if (!lut_init)
    {
        for (int x = 0; x < AI_INPUT_W; x++)
        {
            uint32_t fx = ((uint32_t)x * (CAM_W - 1) * 16U) / (AI_INPUT_W - 1);
            x0_lut[x] = (uint16_t)(fx >> 4);
            xf_lut[x] = (uint8_t)(fx & 15U);
            if (x0_lut[x] >= CAM_W - 1) { x0_lut[x] = CAM_W - 2; xf_lut[x] = 16; }
        }
        for (int y = 0; y < AI_INPUT_H; y++)
        {
            uint32_t fy = ((uint32_t)y * (CAM_H - 1) * 16U) / (AI_INPUT_H - 1);
            y0_lut[y] = (uint16_t)(fy >> 4);
            yf_lut[y] = (uint8_t)(fy & 15U);
            if (y0_lut[y] >= CAM_H - 1) { y0_lut[y] = CAM_H - 2; yf_lut[y] = 16; }
        }
        lut_init = true;
    }

    const uint8_t *src8 = src;
    uint8_t *dst8 = dst;
    uint8_t row0[CAM_W * 2];
    uint8_t row1[CAM_W * 2];
    uint8_t out_row[AI_INPUT_W * 2];
    int cached_y0 = -1;

    for (int y = 0; y < AI_INPUT_H; y++)
    {
        int y0 = y0_lut[y];
        uint32_t wy1 = yf_lut[y];
        uint32_t wy0 = 16U - wy1;
        if (y0 != cached_y0)
        {
            memcpy(row0, src8 + (size_t)y0 * CAM_W * 2, CAM_W * 2);
            memcpy(row1, src8 + (size_t)(y0 + 1) * CAM_W * 2, CAM_W * 2);
            cached_y0 = y0;
        }

        uint8_t *op = out_row;
        for (int x = 0; x < AI_INPUT_W; x++)
        {
            int idx = x0_lut[x] * 2;
            uint32_t wx1 = xf_lut[x];
            uint32_t wx0 = 16U - wx1;
            uint32_t w00 = wx0 * wy0, w01 = wx1 * wy0, w10 = wx0 * wy1, w11 = wx1 * wy1;

            uint8_t a0 = row0[idx],     a1 = row0[idx + 1];
            uint8_t b0 = row0[idx + 2], b1 = row0[idx + 3];
            uint8_t c0 = row1[idx],     c1 = row1[idx + 1];
            uint8_t d0 = row1[idx + 2], d1 = row1[idx + 3];

            uint32_t r = ((a0 >> 3) * w00 + (b0 >> 3) * w01 + (c0 >> 3) * w10 + (d0 >> 3) * w11 + 128U) >> 8;
            uint32_t g00 = ((a0 & 7) << 3) | (a1 >> 5);
            uint32_t g01 = ((b0 & 7) << 3) | (b1 >> 5);
            uint32_t g10 = ((c0 & 7) << 3) | (c1 >> 5);
            uint32_t g11 = ((d0 & 7) << 3) | (d1 >> 5);
            uint32_t g = (g00 * w00 + g01 * w01 + g10 * w10 + g11 * w11 + 128U) >> 8;
            uint32_t b = ((a1 & 31) * w00 + (b1 & 31) * w01 + (c1 & 31) * w10 + (d1 & 31) * w11 + 128U) >> 8;

            op[0] = (uint8_t)((r << 3) | (g >> 3));
            op[1] = (uint8_t)(((g & 7) << 5) | b);
            op += 2;
        }
        memcpy(dst8 + (size_t)y * AI_INPUT_W * 2, out_row, AI_INPUT_W * 2);
    }
#endif
}

// ----- HÀM HẠ MẪU NHANH 320x320 RGB565 -> 160x160 GRAYSCALE (ITU-R 601-2 LUT, < 0.8ms) -----

static void IRAM_ATTR downsample320RGB565ToGray160(const uint8_t *src320, uint8_t *dst160)
{
    if (!src320 || !dst160)
        return;

    static bool lut_ready = false;
    static uint16_t r5_lut[32];
    static uint16_t g6_lut[64];
    static uint16_t b5_lut[32];
    if (!lut_ready)
    {
        for (int i = 0; i < 32; i++)
        {
            uint32_t v8 = (uint32_t)((i << 3) | (i >> 2));
            r5_lut[i] = (uint16_t)(77U * v8);
            b5_lut[i] = (uint16_t)(29U * v8);
        }
        for (int i = 0; i < 64; i++)
        {
            uint32_t v8 = (uint32_t)((i << 2) | (i >> 4));
            g6_lut[i] = (uint16_t)(150U * v8);
        }
        lut_ready = true;
    }

    uint8_t row0[CAM_W * 2];
    uint8_t row1[CAM_W * 2];
    uint8_t out_row[SEG_W];

    for (int y = 0; y < SEG_H; y++)
    {
        const size_t sy = (size_t)(y * 2);
        memcpy(row0, src320 + sy * CAM_W * 2, CAM_W * 2);
        memcpy(row1, src320 + (sy + 1) * CAM_W * 2, CAM_W * 2);

        const uint8_t *p0 = row0;
        const uint8_t *p1 = row1;
        for (int x = 0; x < SEG_W; x++)
        {
            uint8_t a0 = p0[0], a1 = p0[1], b0 = p0[2], b1 = p0[3];
            uint8_t c0 = p1[0], c1 = p1[1], d0 = p1[2], d1 = p1[3];
            p0 += 4;
            p1 += 4;

            uint32_t s = (uint32_t)r5_lut[a0 >> 3] + g6_lut[((a0 & 7) << 3) | (a1 >> 5)] + b5_lut[a1 & 31]
                       + (uint32_t)r5_lut[b0 >> 3] + g6_lut[((b0 & 7) << 3) | (b1 >> 5)] + b5_lut[b1 & 31]
                       + (uint32_t)r5_lut[c0 >> 3] + g6_lut[((c0 & 7) << 3) | (c1 >> 5)] + b5_lut[c1 & 31]
                       + (uint32_t)r5_lut[d0 >> 3] + g6_lut[((d0 & 7) << 3) | (d1 >> 5)] + b5_lut[d1 & 31];
            uint32_t g = (s + 512U) >> 10;
            out_row[x] = (g > 255U) ? 255U : (uint8_t)g;
        }
        memcpy(dst160 + (size_t)y * SEG_W, out_row, SEG_W);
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

    // Không ghi trực tiếp bus I2C từ camera_stream_task để tránh xung đột với lcd_task
    g_lcd_force_refresh = true;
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
        lcd.begin(16, 2);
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
    static bool lcd_initialized = false;
    static int last_cs = -1, last_cn = -1;
    static uint32_t last_ts = 0, last_tn = 0;

    int cs_snap = currentScrew;
    int cn_snap = currentNuts;
    uint32_t ts_snap = total_screw;
    uint32_t tn_snap = total_nuts;
    bool force = g_lcd_force_refresh;

    if (lcd_initialized && !force &&
        cs_snap == last_cs && cn_snap == last_cn &&
        ts_snap == last_ts && tn_snap == last_tn)
    {
        return; // Không có thay đổi thì không ghi bus I2C
    }

    g_lcd_force_refresh = false;
    lcd_initialized = true;
    last_cs = cs_snap;
    last_cn = cn_snap;
    last_ts = ts_snap;
    last_tn = tn_snap;

    char line1[20];
    char line2[20];

    lcd.setCursor(0, 0);
    snprintf(line1, sizeof(line1), "S:%-2d  Tot:%-5u ", cs_snap, (unsigned int)ts_snap);
    lcd.print(line1);

    lcd.setCursor(0, 1);
    snprintf(line2, sizeof(line2), "N:%-2d  Tot:%-5u ", cn_snap, (unsigned int)tn_snap);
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

// ----- VẼ BOUNDING BOX TRÊN KHUNG HÌNH CAMERA (320x320) -----

void IRAM_ATTR drawRectangle(uint8_t *img_data, int img_width, int img_height,
                             int x, int y, int width, int height,
                             uint8_t r, uint8_t g, uint8_t b)
{
    // Đảm bảo khung hiển thị tối thiểu 12x12 px (viền 2px) để tách rõ cả các con vít đặt chụm sát nhau trên 320x320
    const int min_box = 12;
    if (width < min_box)
    {
        x -= (min_box - width) / 2;
        width = min_box;
    }
    if (height < min_box)
    {
        y -= (min_box - height) / 2;
        height = min_box;
    }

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

// ----- THEO DÕI ĐỐI TƯỢNG (GLOBAL MIN-DISTANCE ASSIGNMENT CHO VÍT SONG SONG LIÊN TIẾP) -----

static void updateClassTracks(const Detection *dets, int det_cnt, uint8_t obj_type,
                              TrackedObject *tracks, int &tracks_count,
                              int &id_counter, uint32_t &total_counter,
                              uint32_t now_ms)
{
    bool det_matched[MAX_TRACKED] = {false};
    for (int t = 0; t < tracks_count; t++)
    {
        tracks[t].matched = false;
    }

    // 1. Ghép cặp theo khoảng cách nhỏ nhất toàn cục (Global Min-Distance) để không đảo ID khi vít đặt song song sát nhau
    while (true)
    {
        float best_dist_sq = DIST_THRESHOLD_SQ;
        int best_d = -1;
        int best_t = -1;

        for (int d = 0; d < det_cnt; d++)
        {
            if (det_matched[d])
                continue;
            for (int t = 0; t < tracks_count; t++)
            {
                if (tracks[t].matched)
                    continue;
                float dx = dets[d].x - tracks[t].x;
                float dy = dets[d].y - tracks[t].y;
                float dist_sq = dx * dx + dy * dy;
                if (dist_sq < best_dist_sq)
                {
                    best_dist_sq = dist_sq;
                    best_d = d;
                    best_t = t;
                }
            }
        }

        if (best_d == -1)
            break;

        det_matched[best_d] = true;
        TrackedObject &tr = tracks[best_t];
        const Detection &dt = dets[best_d];

        // Làm mượt khung thích nghi (Deadband + EMA): giữ khung đứng im khi vít đứng yên, bám nhanh khi vít di chuyển
        float dx = dt.x - tr.x;
        float dy = dt.y - tr.y;
        float move_sq = dx * dx + dy * dy;
        float drx = fabsf((float)dt.rx - tr.fx);
        float dry = fabsf((float)dt.ry - tr.fy);
        float drw = fabsf((float)dt.rw - tr.fw);
        float drh = fabsf((float)dt.rh - tr.fh);

        if (move_sq <= 36.0f && drx <= 8.0f && dry <= 8.0f && drw <= 10.0f && drh <= 10.0f)
        {
            // Trong vùng chết rung ±1..1.5 ô lưới (6px): giữ yên khung hiển thị, chỉ trôi siêu nhẹ tâm nội bộ
            const float a_idle = 0.12f;
            tr.x += a_idle * dx;
            tr.y += a_idle * dy;
            tr.fx += a_idle * ((float)dt.rx - tr.fx);
            tr.fy += a_idle * ((float)dt.ry - tr.fy);
            tr.fw += a_idle * ((float)dt.rw - tr.fw);
            tr.fh += a_idle * ((float)dt.rh - tr.fh);
            if (fabsf(tr.fx - (float)tr.rx) >= 4.0f || fabsf(tr.fy - (float)tr.ry) >= 4.0f ||
                fabsf(tr.fw - (float)tr.rw) >= 5.0f || fabsf(tr.fh - (float)tr.rh) >= 5.0f)
            {
                tr.rx = (int)(tr.fx + 0.5f);
                tr.ry = (int)(tr.fy + 0.5f);
                tr.rw = (int)(tr.fw + 0.5f);
                tr.rh = (int)(tr.fh + 0.5f);
            }
        }
        else
        {
            // Dịch chuyển nhỏ (6..12px) làm mượt vừa; dịch chuyển thật (>12px) bám nhanh tức thì
            float alpha = (move_sq > 144.0f) ? 0.85f : 0.35f;
            tr.x += alpha * dx;
            tr.y += alpha * dy;
            tr.fx += alpha * ((float)dt.rx - tr.fx);
            tr.fy += alpha * ((float)dt.ry - tr.fy);
            tr.fw += alpha * ((float)dt.rw - tr.fw);
            tr.fh += alpha * ((float)dt.rh - tr.fh);
            tr.rx = (int)(tr.fx + 0.5f);
            tr.ry = (int)(tr.fy + 0.5f);
            tr.rw = (int)(tr.fw + 0.5f);
            tr.rh = (int)(tr.fh + 0.5f);
        }

        tr.disappeared = 0;
        tr.matched = true;
        if (tr.seen_frames < 255)
            tr.seen_frames++;
        if (!tr.counted && tr.seen_frames >= MIN_CONFIRM_FRAMES)
        {
            tr.counted = true;
            tr.id = ++id_counter;
            total_counter++;
        }
    }

    // 2. Ghép các phát hiện chưa khớp vào vết ngủ đông gần nhất trong bán kính hẹp (DORMANT_DIST_THRESHOLD)
    const float max_dormant_dist_sq = DORMANT_DIST_THRESHOLD * DORMANT_DIST_THRESHOLD;
    while (true)
    {
        float best_dormant_sq = max_dormant_dist_sq;
        int best_d = -1;
        int best_m = -1;

        for (int d = 0; d < det_cnt; d++)
        {
            if (det_matched[d])
                continue;
            for (int m = 0; m < dormant_count; m++)
            {
                if (dormant_tracks[m].type != obj_type)
                    continue;
                if ((int32_t)(dormant_tracks[m].expire_ms - now_ms) <= 0)
                    continue;
                float dx = dets[d].x - dormant_tracks[m].x;
                float dy = dets[d].y - dormant_tracks[m].y;
                float dsq = dx * dx + dy * dy;
                if (dsq < best_dormant_sq)
                {
                    best_dormant_sq = dsq;
                    best_d = d;
                    best_m = m;
                }
            }
        }

        if (best_d == -1)
            break;

        det_matched[best_d] = true;
        if (tracks_count < MAX_TRACKED)
        {
            tracks[tracks_count++] = {
                .id = dormant_tracks[best_m].id,
                .x = dets[best_d].x,
                .y = dets[best_d].y,
                .fx = (float)dets[best_d].rx,
                .fy = (float)dets[best_d].ry,
                .fw = (float)dets[best_d].rw,
                .fh = (float)dets[best_d].rh,
                .rx = dets[best_d].rx,
                .ry = dets[best_d].ry,
                .rw = dets[best_d].rw,
                .rh = dets[best_d].rh,
                .disappeared = 0,
                .seen_frames = MIN_CONFIRM_FRAMES,
                .counted = true,
                .matched = true};
        }
        dormant_tracks[best_m] = dormant_tracks[--dormant_count];
    }

    // 3. Các phát hiện mới -> tạo track chờ xác nhận (cộng bộ đếm khi xuất hiện ổn định >= MIN_CONFIRM_FRAMES)
    for (int d = 0; d < det_cnt; d++)
    {
        if (det_matched[d])
            continue;
        if (tracks_count < MAX_TRACKED)
        {
            tracks[tracks_count++] = {
                .id = 0,
                .x = dets[d].x,
                .y = dets[d].y,
                .fx = (float)dets[d].rx,
                .fy = (float)dets[d].ry,
                .fw = (float)dets[d].rw,
                .fh = (float)dets[d].rh,
                .rx = dets[d].rx,
                .ry = dets[d].ry,
                .rw = dets[d].rw,
                .rh = dets[d].rh,
                .disappeared = 0,
                .seen_frames = 1,
                .counted = false,
                .matched = true};
        }
    }

    // 4. Loại bỏ nhiễu 1 khung chưa xác nhận; đưa các track đã xác nhận mất dấu quá MAX_DISAPPEARED vào dormant_tracks
    int new_count = 0;
    for (int t = 0; t < tracks_count; t++)
    {
        if (!tracks[t].matched)
            tracks[t].disappeared++;
        if (!tracks[t].counted)
        {
            // Track chưa xác nhận nếu biến mất ngay ở khung sau thì bỏ luôn (nhiễu 1 khung)
            if (tracks[t].disappeared == 0)
            {
                tracks[new_count++] = tracks[t];
            }
            continue;
        }
        if (tracks[t].disappeared <= MAX_DISAPPEARED)
        {
            tracks[new_count++] = tracks[t];
        }
        else if (dormant_count < MAX_DORMANT)
        {
            dormant_tracks[dormant_count++] = {
                .id = tracks[t].id,
                .x = tracks[t].x,
                .y = tracks[t].y,
                .type = obj_type,
                .expire_ms = now_ms + DORMANT_LIFETIME_MS};
        }
    }
    tracks_count = new_count;
}

static bool hasUnconfirmedTracks()
{
    for (int i = 0; i < tracked_screws_count; i++)
    {
        if (!tracked_screws[i].counted)
            return true;
    }
    for (int i = 0; i < tracked_nuts_count; i++)
    {
        if (!tracked_nuts[i].counted)
            return true;
    }
    return false;
}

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

    uint32_t now_ms = millis();

    // Dọn dẹp vết lưu tạm quá hạn (an toàn tràn số 32-bit millis())
    int active_dormant = 0;
    for (int m = 0; m < dormant_count; m++)
    {
        if ((int32_t)(dormant_tracks[m].expire_ms - now_ms) > 0)
        {
            dormant_tracks[active_dormant++] = dormant_tracks[m];
        }
    }
    dormant_count = active_dormant;

    updateClassTracks(det_screws, det_screws_cnt, 1, tracked_screws, tracked_screws_count, screw_id_counter, total_screw, now_ms);
    updateClassTracks(det_nuts, det_nuts_cnt, 2, tracked_nuts, tracked_nuts_count, nuts_id_counter, total_nuts, now_ms);

    // Đếm số vật đang hiển thị đã xác nhận (đồng bộ tuyệt đối với khung vẽ và tổng bộ đếm, chống nháy nhiễu 1 khung)
    int cur_s = 0;
    for (int i = 0; i < tracked_screws_count; i++)
    {
        if (tracked_screws[i].counted && tracked_screws[i].disappeared == 0)
            cur_s++;
    }
    int cur_n = 0;
    for (int i = 0; i < tracked_nuts_count; i++)
    {
        if (tracked_nuts[i].counted && tracked_nuts[i].disappeared == 0)
            cur_n++;
    }
    currentScrew = cur_s;
    currentNuts = cur_n;
}

// ----- TRÍCH XUẤT ĐẶC TRƯNG FALLBACK TỪ g_fast_rgb565_input_buf (320x320 RGB) CHO FOMO -----
// Lưu ý: Bình thường extract_image_features_quantized() đọc trực tiếp g_fast_rgb565_input_buf (~2-3ms)
// mà không cần gọi callback float này. Hàm này giữ làm đường dự phòng chuẩn xác RGB888.

static int IRAM_ATTR raw_feature_get_data(size_t offset, size_t length, float *out_ptr)
{
    if (!g_fast_rgb565_input_buf || !out_ptr)
    {
        return -1;
    }

    const uint8_t *src = g_fast_rgb565_input_buf + (offset * 2);
    for (size_t i = 0; i < length; i++)
    {
        uint8_t b0 = src[0];
        uint8_t b1 = src[1];
        src += 2;
        uint32_t r = (b0 & 0xF8) | (b0 >> 5);
        uint32_t g6 = ((b0 & 0x07) << 3) | (b1 >> 5);
        uint32_t g = (g6 << 2) | (g6 >> 4);
        uint32_t b5 = b1 & 0x1F;
        uint32_t b = (b5 << 3) | (b5 >> 2);
        out_ptr[i] = (float)((r << 16) | (g << 8) | b);
    }
    return 0;
}

// ----- GỘP CỤM BỊ TÁCH DỌC THÂN 1 VÍT (INTRA-FRAME MERGE, KHÔNG GỘP NHẦM VÍT CHỤM SÁT) -----
// Chỉ gộp 2 cụm cùng lớp khi chúng là mảnh nối tiếp dọc trục thân 1 chiếc vít bị ngắt bởi chói đèn
// (cùng hàng/cột với độ dày sau gộp <= 16px) hoặc trùng tâm hoàn toàn (<= 9px).
// Tuyệt đối KHÔNG gộp 2 cụm nằm song song kề nhau (để tách chính xác cả các vít đặt chụm sát ~12-15px).
static bool shouldMergeSameClass(const Detection &a, const Detection &b)
{
    if (a.type != b.type)
        return false;

    const int ax1 = a.rx, ay1 = a.ry, ax2 = a.rx + a.rw, ay2 = a.ry + a.rh;
    const int bx1 = b.rx, by1 = b.ry, bx2 = b.rx + b.rw, by2 = b.ry + b.rh;

    const int gap_x = max(ax1, bx1) - min(ax2, bx2);
    const int gap_y = max(ay1, by1) - min(ay2, by2);

    const float dx = a.x - b.x;
    const float dy = a.y - b.y;
    const float dist_sq = dx * dx + dy * dy;

    // 1. Trùng khít tại đúng cùng 1 vị trí (< 9px = < 1.8 ô lưới FOMO)
    if (dist_sq <= (9.0f * 9.0f))
        return true;

    // 1b. Một khung nằm lọt hoặc chồng >= 50% diện tích vào khung kia (không thể là 2 vật thể tách biệt)
    if (gap_x < 0 && gap_y < 0)
    {
        const int inter_area = (-gap_x) * (-gap_y);
        const int min_area = min(a.rw * a.rh, b.rw * b.rh);
        if (min_area > 0 && inter_area * 2 >= min_area)
            return true;
    }

    // 2. Với ốc vít (thân dài): chỉ gộp mảnh đứt khúc nối tiếp dọc trục thân vít, giữ bề dày phương vuông góc <= 16px
    if (a.type == 1)
    {
        const int merged_w = max(ax2, bx2) - min(ax1, bx1);
        const int merged_h = max(ay2, by2) - min(ay1, by1);
        const Detection &big = (a.rw * a.rh >= b.rw * b.rh) ? a : b;

        if (big.rw > big.rh)
        {
            // Thân vít nằm ngang: hai mảnh phải cùng đường ngang (Y chồng nhau) và cách nhau <= 2 ô theo X
            if (gap_y < 0 && gap_x <= 11 && merged_h <= 16)
                return true;
        }
        else if (big.rh > big.rw)
        {
            // Thân vít nằm dọc: hai mảnh phải cùng đường dọc (X chồng nhau) và cách nhau <= 2 ô theo Y
            if (gap_x < 0 && gap_y <= 11 && merged_w <= 16)
                return true;
        }
        else
        {
            // Mảnh vuông nhỏ nằm nối tiếp trên cùng 1 hàng hoặc 1 cột (không chồng song song)
            if ((gap_y < 0 && gap_x <= 6 && merged_h <= 15) ||
                (gap_x < 0 && gap_y <= 6 && merged_w <= 15))
                return true;
        }
    }
    else
    {
        // Đai ốc / tán (đường kính ~38-46px trên 320x320):
        // Hai mảnh sinh ra từ cùng 1 đai ốc (lỗ tâm + vành dưới bị chia bởi đốm đèn chói) cách nhau <= 26px
        // hoặc nằm sát trong kích thước 1 đai ốc (<= 46x46px) -> gộp lại thành 1.
        // Hai đai ốc thật đặt chạm cạnh nhau có tâm cách nhau ~38-44px và tổng rộng >= 75px -> không bao giờ gộp nhầm.
        const int merged_w = max(ax2, bx2) - min(ax1, bx1);
        const int merged_h = max(ay2, by2) - min(ay1, by1);
        if (dist_sq <= (26.0f * 26.0f))
            return true;
        if (gap_x <= 8 && gap_y <= 8 && merged_w <= 46 && merged_h <= 46)
            return true;
    }

    return false;
}

static void mergeSplitDetections(Detection *dets, int &det_cnt, uint8_t filter_type = 0)
{
    bool merged_any = true;
    while (merged_any && det_cnt > 1)
    {
        merged_any = false;
        for (int i = 0; i < det_cnt; i++)
        {
            if (filter_type != 0 && dets[i].type != filter_type)
                continue;
            for (int j = i + 1; j < det_cnt; )
            {
                if (shouldMergeSameClass(dets[i], dets[j]))
                {
                    int nx1 = min(dets[i].rx, dets[j].rx);
                    int ny1 = min(dets[i].ry, dets[j].ry);
                    int nx2 = max(dets[i].rx + dets[i].rw, dets[j].rx + dets[j].rw);
                    int ny2 = max(dets[i].ry + dets[i].rh, dets[j].ry + dets[j].rh);

                    dets[i].rx = nx1;
                    dets[i].ry = ny1;
                    dets[i].rw = nx2 - nx1;
                    dets[i].rh = ny2 - ny1;
                    dets[i].x = nx1 + dets[i].rw * 0.5f;
                    dets[i].y = ny1 + dets[i].rh * 0.5f;

                    dets[j] = dets[--det_cnt];
                    merged_any = true;
                }
                else
                {
                    j++;
                }
            }
        }
    }
}

// ----- TINH CHỈNH KHUNG ỐC VÍT LAI (HYBRID FOMO + TƯƠNG PHẢN CỤC BỘ 160x160) -----
// Kết hợp cổng ngữ nghĩa FOMO AI (chống nhiễu nền/tay/đai ốc) với phân tích ảnh xám 160x160 (~4-5ms):
// 1. Cụm vít đơn (area < 300 hoặc bề dày chuẩn hóa minor_std < 3.3): gộp tuyệt đối thành ĐÚNG 1 khung chuẩn tâm.
// 2. Cụm nhiều vít đặt chụm/xòe quạt (area >= 300 && minor_std >= 3.3): quét 12 góc trục thân (0..165°),
//    lập 3 lát cắt vuông góc thân vít, xác nhận chéo đa lát cắt & loại đỉnh giả, xuất đúng từng khung cho từng vít.
// 3. Cụm có lẫn đai ốc (nuts) hoặc hình dạng bất quy tắc (vít xếp chữ X/nối đuôi): tự động giữ nguyên kết quả FOMO.

static void boxFilter160(const uint8_t *src, uint8_t *dst, int32_t *integ, int r)
{
    memset(integ, 0, (size_t)SEG_INTEG_W * sizeof(int32_t));
    for (int y = 0; y < SEG_H; y++)
    {
        const uint8_t *srow = src + y * SEG_W;
        const int32_t *prev = integ + y * SEG_INTEG_W;
        int32_t *curr = integ + (y + 1) * SEG_INTEG_W;
        curr[0] = 0;
        int32_t row_sum = 0;
        for (int x = 0; x < SEG_W; x++)
        {
            row_sum += (int32_t)srow[x];
            curr[x + 1] = prev[x + 1] + row_sum;
        }
    }

    for (int y = 0; y < SEG_H; y++)
    {
        const int y0 = (y - r > 0) ? (y - r) : 0;
        const int y1 = (y + r + 1 < SEG_H) ? (y + r + 1) : SEG_H;
        const int32_t *r0 = integ + y0 * SEG_INTEG_W;
        const int32_t *r1 = integ + y1 * SEG_INTEG_W;
        const int dy = y1 - y0;
        uint8_t *drow = dst + y * SEG_W;
        for (int x = 0; x < SEG_W; x++)
        {
            const int x0 = (x - r > 0) ? (x - r) : 0;
            const int x1 = (x + r + 1 < SEG_W) ? (x + r + 1) : SEG_W;
            const int32_t sum = r1[x1] - r0[x1] - r1[x0] + r0[x0];
            const int32_t cnt = dy * (x1 - x0);
            drow[x] = (uint8_t)((sum + (cnt >> 1)) / cnt);
        }
    }
}

static int find1DPeaks(const float *prof, int n, int *out_idx, int max_peaks,
                       float min_val, float min_dist, float min_prom)
{
    int cand_idx[32];
    float cand_val[32];
    int cand_cnt = 0;

    for (int i = 0; i < n; i++)
    {
        const float v = prof[i];
        const float left = (i > 0) ? prof[i - 1] : 0.0f;
        const float right = (i + 1 < n) ? prof[i + 1] : 0.0f;
        if (v >= min_val && v >= left && v > right)
        {
            float lmin = v;
            bool rose_l = false;
            for (int j = i - 1; j >= 0; j--)
            {
                if (prof[j] < lmin) lmin = prof[j];
                if (prof[j] > v) { rose_l = true; break; }
            }
            if (!rose_l) lmin = 0.0f;

            float rmin = v;
            bool rose_r = false;
            for (int j = i + 1; j < n; j++)
            {
                if (prof[j] < rmin) rmin = prof[j];
                if (prof[j] > v) { rose_r = true; break; }
            }
            if (!rose_r) rmin = 0.0f;

            const float prom = v - ((lmin > rmin) ? lmin : rmin);
            if (prom >= min_prom && cand_cnt < 32)
            {
                cand_idx[cand_cnt] = i;
                cand_val[cand_cnt] = v;
                cand_cnt++;
            }
        }
    }

    // Sắp xếp ứng viên theo cường độ giảm dần rồi lọc khoảng cách tối thiểu min_dist
    for (int i = 0; i < cand_cnt - 1; i++)
    {
        for (int j = i + 1; j < cand_cnt; j++)
        {
            if (cand_val[j] > cand_val[i])
            {
                float tv = cand_val[i]; cand_val[i] = cand_val[j]; cand_val[j] = tv;
                int ti = cand_idx[i]; cand_idx[i] = cand_idx[j]; cand_idx[j] = ti;
            }
        }
    }

    int kept_cnt = 0;
    for (int i = 0; i < cand_cnt && kept_cnt < max_peaks; i++)
    {
        bool far_enough = true;
        for (int k = 0; k < kept_cnt; k++)
        {
            if (fabsf((float)(cand_idx[i] - out_idx[k])) < min_dist)
            {
                far_enough = false;
                break;
            }
        }
        if (far_enough)
        {
            out_idx[kept_cnt++] = cand_idx[i];
        }
    }

    // Sắp xếp tăng dần theo vị trí trục u
    for (int i = 0; i < kept_cnt - 1; i++)
    {
        for (int j = i + 1; j < kept_cnt; j++)
        {
            if (out_idx[j] < out_idx[i])
            {
                int ti = out_idx[i]; out_idx[i] = out_idx[j]; out_idx[j] = ti;
            }
        }
    }
    return kept_cnt;
}

static float cosineCorr1D(const float *a, const float *b, int n)
{
    float dot = 0.0f, na = 0.0f, nb = 0.0f;
    for (int i = 0; i < n; i++)
    {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    const float denom = sqrtf(na * nb);
    return (denom > 1e-3f) ? (dot / denom) : 0.0f;
}

static inline int fastDiv160(int idx)
{
    // Chính xác tuyệt đối cho mọi idx trong [0 .. 25599] (160x160), nhanh gấp ~8 lần phép chia nguyên
    return (int)(((uint32_t)idx * 104858U) >> 24);
}

// Bóc tách từng thân vít cho cụm chạm nhau KHÔNG song song (hình sao/nan quạt rộng, chữ X, V, T, L, cụm lai).
// Tái sử dụng trực tiếp g_seg_work1 (đánh dấu 1 -> 2 khi pixel đã được gán cho 1 thân vít) và 3 buffer s_profs -> 0 byte RAM thêm!
static int peelNonParallelScrews(const uint16_t *pts, int area, float mx, float my,
                                 const uint8_t *diff160, uint8_t *work1_flags,
                                 float *buf_bin, float *buf_win, float *buf_rem_w,
                                 Detection *out_peeled, int max_out,
                                 float min_score = 2800.0f, int min_rem_px = 58)
{
    static const float COS_18[18] = {
        1.000000f,  0.984808f,  0.939693f,  0.866025f,  0.766044f,  0.642788f,
        0.500000f,  0.342020f,  0.173648f,  0.000000f, -0.173648f, -0.342020f,
       -0.500000f, -0.642788f, -0.766044f, -0.866025f, -0.939693f, -0.984808f
    };
    static const float SIN_18[18] = {
        0.000000f,  0.173648f,  0.342020f,  0.500000f,  0.642788f,  0.766044f,
        0.866025f,  0.939693f,  0.984808f,  1.000000f,  0.984808f,  0.939693f,
        0.866025f,  0.766044f,  0.642788f,  0.500000f,  0.342020f,  0.173648f
    };

    struct PeeledGeom
    {
        float ax, ay, px, py;
        float cx160, cy160;
        int deg_idx;
        int cpx;
        int rlen;
        bool alive;
    };

    uint8_t occ_any[SEG_W];
    uint16_t occ_rem_cnt[SEG_W];
    PeeledGeom raw_peeled[12];
    int raw_peel_cnt = 0;

    for (int iter = 0; iter < 12 && raw_peel_cnt < 12; iter++)
    {
        int total_rem = 0;
        for (int k = 0; k < area; k++)
        {
            if (work1_flags[pts[k]] == 1)
                total_rem++;
        }
        if (total_rem < min_rem_px)
            break;

        float best_score = 0.0f;
        int best_ang = -1;
        float best_u0 = 0.0f;
        float best_vs = 0.0f;
        float best_ve = 0.0f;
        int best_rlen = 0;

        for (int ang = 0; ang < 18; ang++)
        {
            const float ax = COS_18[ang];
            const float ay = SIN_18[ang];
            const float px = -ay;
            const float py = ax;

            float u_min = 1e9f, u_max = -1e9f;
            for (int k = 0; k < area; k++)
            {
                const int idx = (int)pts[k];
                if (work1_flags[idx] != 1)
                    continue;
                const int py_i = fastDiv160(idx);
                const int px_i = idx - py_i * SEG_W;
                const float u = ((float)px_i - mx) * px + ((float)py_i - my) * py;
                if (u < u_min) u_min = u;
                if (u > u_max) u_max = u;
            }

            const int nbins = (int)floorf(u_max - u_min) + 1;
            if (nbins < 1 || nbins > SEG_W)
                continue;

            memset(buf_bin, 0, (size_t)nbins * sizeof(float));
            for (int k = 0; k < area; k++)
            {
                const int idx = (int)pts[k];
                if (work1_flags[idx] != 1)
                    continue;
                const int py_i = fastDiv160(idx);
                const int px_i = idx - py_i * SEG_W;
                const float u = ((float)px_i - mx) * px + ((float)py_i - my) * py;
                int bi = (int)floorf(u - u_min + 0.5f);
                if (bi < 0) bi = 0;
                else if (bi >= nbins) bi = nbins - 1;
                buf_bin[bi] += (float)diff160[idx];
            }

            // Cửa sổ trọng số 3 ô [0.5, 1.0, 0.5] giúp giữ tách biệt 2 thân vít ngược chiều đặt áp sát nhau (~4-4.5 ô)
            for (int bi = 0; bi < nbins; bi++)
            {
                float sw = buf_bin[bi];
                if (bi > 0) sw += 0.5f * buf_bin[bi - 1];
                if (bi + 1 < nbins) sw += 0.5f * buf_bin[bi + 1];
                buf_win[bi] = sw;
            }

            int top_bi[3] = {-1, -1, -1};
            float top_w[3] = {0.0f, 0.0f, 0.0f};
            for (int bi = 0; bi < nbins; bi++)
            {
                const float w = buf_win[bi];
                if (w <= 0.0f)
                    continue;
                if ((bi > 0 && w < buf_win[bi - 1]) || (bi + 1 < nbins && w < buf_win[bi + 1]))
                    continue;
                for (int t = 0; t < 3; t++)
                {
                    if (w > top_w[t])
                    {
                        for (int s = 2; s > t; s--)
                        {
                            top_w[s] = top_w[s - 1];
                            top_bi[s] = top_bi[s - 1];
                        }
                        top_w[t] = w;
                        top_bi[t] = bi;
                        break;
                    }
                }
            }

            for (int t = 0; t < 3; t++)
            {
                if (top_bi[t] < 0)
                    break;
                const float u0 = u_min + (float)top_bi[t];

                float v_min_s = 1e9f, v_max_s = -1e9f;
                int strip_rem = 0;
                for (int k = 0; k < area; k++)
                {
                    const int idx = (int)pts[k];
                    const int py_i = fastDiv160(idx);
                    const int px_i = idx - py_i * SEG_W;
                    const float dx = (float)px_i - mx;
                    const float dy = (float)py_i - my;
                    const float u = dx * px + dy * py;
                    if (fabsf(u - u0) > 2.3f)
                        continue;
                    const float v = dx * ax + dy * ay;
                    if (v < v_min_s) v_min_s = v;
                    if (v > v_max_s) v_max_s = v;
                    if (work1_flags[idx] == 1)
                        strip_rem++;
                }
                if (strip_rem < min_rem_px)
                    continue;

                const int nv = (int)floorf(v_max_s - v_min_s) + 1;
                if (nv < 18 || nv > SEG_W)
                    continue;

                memset(occ_any, 0, (size_t)nv);
                memset(occ_rem_cnt, 0, (size_t)nv * sizeof(uint16_t));
                memset(buf_rem_w, 0, (size_t)nv * sizeof(float));

                for (int k = 0; k < area; k++)
                {
                    const int idx = (int)pts[k];
                    const int py_i = fastDiv160(idx);
                    const int px_i = idx - py_i * SEG_W;
                    const float dx = (float)px_i - mx;
                    const float dy = (float)py_i - my;
                    const float u = dx * px + dy * py;
                    if (fabsf(u - u0) > 2.3f)
                        continue;
                    const float v = dx * ax + dy * ay;
                    int vbi = (int)floorf(v - v_min_s + 0.5f);
                    if (vbi < 0) vbi = 0;
                    else if (vbi >= nv) vbi = nv - 1;
                    occ_any[vbi] = 1;
                    if (work1_flags[idx] == 1)
                    {
                        buf_rem_w[vbi] += (float)diff160[idx];
                        occ_rem_cnt[vbi]++;
                    }
                }

                // Tìm đoạn liên tục dọc trục thân vít (cho phép cầu nối <= 3 ô qua giao điểm vít chéo chữ X)
                int i = 0;
                while (i < nv)
                {
                    if (occ_any[i] == 0)
                    {
                        i++;
                        continue;
                    }
                    int rs = i, re = i, gap = 0, j = i + 1;
                    while (j < nv)
                    {
                        if (occ_any[j])
                        {
                            re = j;
                            gap = 0;
                        }
                        else
                        {
                            gap++;
                            if (gap > 3)
                                break;
                        }
                        j++;
                    }
                    i = j;

                    int rlen = re - rs + 1;
                    if (rlen < 18)
                        continue;

                    // Nếu đoạn dài > 52 ô (2 vít nối đầu đuôi) -> trượt cửa sổ 42 ô chọn đúng 1 thân vít
                    if (rlen > 52)
                    {
                        float best_sub_sc = -1.0f;
                        int best_s0 = rs;
                        for (int s0 = rs; s0 <= re - 41; s0++)
                        {
                            int rb = 0, rp = 0;
                            float rw = 0.0f;
                            for (int b = s0; b <= s0 + 41; b++)
                            {
                                if (occ_rem_cnt[b] > 0)
                                {
                                    rb++;
                                    rp += (int)occ_rem_cnt[b];
                                    rw += buf_rem_w[b];
                                }
                            }
                            if (rb < 14 || rp < min_rem_px)
                                continue;
                            const float sub_sc = rw * ((float)rb / 42.0f);
                            if (sub_sc > best_sub_sc)
                            {
                                best_sub_sc = sub_sc;
                                best_s0 = s0;
                            }
                        }
                        rs = best_s0;
                        re = best_s0 + 41;
                        rlen = 42;
                    }

                    // Khóa hình học: bỏ qua mảnh rìa song song nằm chồng sát (< 3.5 ô theo u VÀ < 22 ô theo v) với thân vít đã bóc
                    const float v_mid_cand = v_min_s + 0.5f * (float)(rs + re);
                    bool too_close = false;
                    for (int p = 0; p < raw_peel_cnt; p++)
                    {
                        int d_idx = abs(ang - raw_peeled[p].deg_idx);
                        if (d_idx > 9) d_idx = 18 - d_idx;
                        if (d_idx <= 1)
                        {
                            const float pdx = raw_peeled[p].cx160 - mx;
                            const float pdy = raw_peeled[p].cy160 - my;
                            const float u_prev = pdx * px + pdy * py;
                            const float v_prev = pdx * ax + pdy * ay;
                            if (fabsf(u0 - u_prev) < 3.5f && fabsf(v_mid_cand - v_prev) < 22.0f)
                            {
                                too_close = true;
                                break;
                            }
                        }
                    }
                    if (too_close)
                        continue;

                    int rem_bins = 0, rem_px = 0;
                    float rem_w = 0.0f;
                    for (int b = rs; b <= re; b++)
                    {
                        if (occ_rem_cnt[b] > 0)
                        {
                            rem_bins++;
                            rem_px += (int)occ_rem_cnt[b];
                            rem_w += buf_rem_w[b];
                        }
                    }
                    if (rem_bins < 13 || rem_px < min_rem_px)
                        continue;

                    float len_fac = (float)rlen / 28.0f;
                    if (len_fac > 1.3f) len_fac = 1.3f;
                    const float sc = rem_w * ((float)rem_bins / (float)rlen) * len_fac;
                    if (sc > best_score)
                    {
                        best_score = sc;
                        best_ang = ang;
                        best_u0 = u0;
                        best_vs = v_min_s + (float)rs;
                        best_ve = v_min_s + (float)re;
                        best_rlen = rlen;
                    }
                }
            }
        }

        if (best_ang < 0 || best_score < min_score)
            break;

        const float ax = COS_18[best_ang];
        const float ay = SIN_18[best_ang];
        const float px = -ay;
        const float py = ax;

        float u_sum = 0.0f, v_sum = 0.0f;
        int mine_cnt = 0;
        for (int k = 0; k < area; k++)
        {
            const int idx = (int)pts[k];
            const int py_i = fastDiv160(idx);
            const int px_i = idx - py_i * SEG_W;
            const float dx = (float)px_i - mx;
            const float dy = (float)py_i - my;
            const float u = dx * px + dy * py;
            const float du = fabsf(u - best_u0);
            if (du > 3.0f)
                continue;
            const float v = dx * ax + dy * ay;
            if (v < best_vs - 2.0f || v > best_ve + 2.0f)
                continue;
            if (work1_flags[idx] == 1)
            {
                if (du <= 2.5f)
                {
                    u_sum += u;
                    v_sum += v;
                    mine_cnt++;
                }
                work1_flags[idx] = 2;
            }
        }
        if (mine_cnt < 42)
            break;

        const float u_c = u_sum / (float)mine_cnt;
        const float v_c = v_sum / (float)mine_cnt;
        raw_peeled[raw_peel_cnt++] = {
            ax, ay, px, py,
            mx + u_c * px + v_c * ax,
            my + u_c * py + v_c * ay,
            best_ang, mine_cnt, best_rlen, true
        };
    }

    // Hiệu chỉnh hiệu ứng khe bóng tối (crevice-sandwich) giữa 2 vít kim loại đặt áp sát song song:
    // Nếu vòng bóc đầu ăn trúng khe tối ở giữa 2 thân vít (P, cpx >= 140), để lại 2 dải rìa mỏng đối xứng L & R
    // (cùng góc <= 15°, mỗi dải cpx < 120 & bề rộng < 2.85 ô, cách P trong [3.2..5.5] ô, tổng khoảng cách <= 10.2 ô),
    // gom (L, P, R) thành ĐÚNG 2 khung nằm chính giữa tâm 2 thân vít thật tại trung điểm (L, P) và (R, P)!
    for (int i = 0; i < raw_peel_cnt; i++)
    {
        if (!raw_peeled[i].alive || raw_peeled[i].cpx < 140)
            continue;
        const PeeledGeom &P = raw_peeled[i];
        int left_idx = -1, right_idx = -1;
        float left_abs = 99.0f, right_abs = 99.0f;

        for (int j = i + 1; j < raw_peel_cnt; j++)
        {
            if (!raw_peeled[j].alive)
                continue;
            const PeeledGeom &Q = raw_peeled[j];
            if (Q.cpx >= 120 || (float)Q.cpx >= 2.85f * (float)Q.rlen)
                continue;
            int d_idx = abs(Q.deg_idx - P.deg_idx);
            if (d_idx > 9) d_idx = 18 - d_idx;
            if (d_idx > 1)
                continue;
            const float ddx = Q.cx160 - P.cx160;
            const float ddy = Q.cy160 - P.cy160;
            const float du = ddx * P.px + ddy * P.py;
            const float dv = ddx * P.ax + ddy * P.ay;
            if (fabsf(dv) > 10.0f)
                continue;
            if (du >= -5.5f && du <= -3.2f && fabsf(du) < left_abs)
            {
                left_abs = fabsf(du);
                left_idx = j;
            }
            else if (du >= 3.2f && du <= 5.5f && du < right_abs)
            {
                right_abs = du;
                right_idx = j;
            }
        }

        if (left_idx >= 0 && right_idx >= 0 && (left_abs + right_abs) <= 10.2f)
        {
            PeeledGeom &L = raw_peeled[left_idx];
            PeeledGeom &R = raw_peeled[right_idx];
            L.cx160 = 0.5f * (L.cx160 + P.cx160);
            L.cy160 = 0.5f * (L.cy160 + P.cy160);
            L.ax = P.ax; L.ay = P.ay; L.px = P.px; L.py = P.py; L.deg_idx = P.deg_idx;
            R.cx160 = 0.5f * (R.cx160 + P.cx160);
            R.cy160 = 0.5f * (R.cy160 + P.cy160);
            R.ax = P.ax; R.ay = P.ay; R.px = P.px; R.py = P.py; R.deg_idx = P.deg_idx;
            raw_peeled[i].alive = false;
        }
    }

    int peeled_cnt = 0;
    for (int i = 0; i < raw_peel_cnt && peeled_cnt < max_out; i++)
    {
        if (!raw_peeled[i].alive)
            continue;
        const PeeledGeom &p = raw_peeled[i];
        const float c320_x = p.cx160 * 2.0f + 0.5f;
        const float c320_y = p.cy160 * 2.0f + 0.5f;
        const float hw320 = fmaxf(6.0f, fabsf(p.ax) * 18.0f + fabsf(p.px) * 5.0f);
        const float hh320 = fmaxf(6.0f, fabsf(p.ay) * 18.0f + fabsf(p.py) * 5.0f);
        const int bw = (int)(hw320 * 2.0f + 0.5f);
        const int bh = (int)(hh320 * 2.0f + 0.5f);

        int rx = (int)(c320_x - bw * 0.5f + 0.5f);
        int ry = (int)(c320_y - bh * 0.5f + 0.5f);
        if (rx < 0) rx = 0;
        if (ry < 0) ry = 0;
        if (rx + bw > CAM_W) rx = CAM_W - bw;
        if (ry + bh > CAM_H) ry = CAM_H - bh;

        out_peeled[peeled_cnt++] = {c320_x, c320_y, rx, ry, bw, bh, 1};
    }

    return peeled_cnt;
}

static void refineScrewDetectionsWithVision(const uint8_t *gray160, Detection *dets, int &det_cnt)
{
    if (!gray160 || !g_seg_work1 || !g_seg_diff160 || !g_seg_integ || !g_seg_bfs_q || det_cnt <= 0)
        return;

    bool any_target = false;
    for (int i = 0; i < det_cnt; i++)
    {
        if (dets[i].type == 1 || dets[i].type == 2)
        {
            any_target = true;
            break;
        }
    }
    if (!any_target)
        return;

    // 1. Trừ nền cục bộ 2 lượt (r = 18 trong 160x160 = 36px trong 320x320) -> bất biến với đốm đèn chói & độ sáng bàn
    boxFilter160(gray160, g_seg_work1, g_seg_integ, 18);
    for (int i = 0; i < SEG_PIXELS; i++)
    {
        const int d = (int)g_seg_work1[i] - (int)gray160[i];
        g_seg_diff160[i] = (d > 14) ? g_seg_work1[i] : gray160[i];
    }
    boxFilter160(g_seg_diff160, g_seg_work1, g_seg_integ, 18);
    for (int i = 0; i < SEG_PIXELS; i++)
    {
        const int d = (int)g_seg_work1[i] - (int)gray160[i];
        g_seg_diff160[i] = (d > 0) ? (uint8_t)d : 0U;
    }

    // Tái sử dụng g_seg_work1 làm mảng đánh dấu visited cho BFS (tiết kiệm 25KB PSRAM)
    memset(g_seg_work1, 0, SEG_PIXELS);

    // Bảng sin/cos 12 góc quét (0..165° bước 15°) và bộ đệm lát cắt tĩnh trên Core 1 (không tốn stack)
    static const float COS_TAB[12] = {
        1.000000f,  0.965926f,  0.866025f,  0.707107f,  0.500000f,  0.258819f,
        0.000000f, -0.258819f, -0.500000f, -0.707107f, -0.866025f, -0.965926f
    };
    static const float SIN_TAB[12] = {
        0.000000f,  0.258819f,  0.500000f,  0.707107f,  0.866025f,  0.965926f,
        1.000000f,  0.965926f,  0.866025f,  0.707107f,  0.500000f,  0.258819f
    };
    static float s_profs[3][SEG_W];
    static float s_tmp_prof[SEG_W];

    bool det_consumed[MAX_DETECTIONS] = {false};
    Detection out_dets[MAX_DETECTIONS];
    int out_cnt = 0;

    // 2. Duyệt từng thành phần liên thông 4 hướng có tương phản cục bộ diff >= 22
    for (int sy = 0; sy < SEG_H; sy++)
    {
        const int row_off = sy * SEG_W;
        for (int sx = 0; sx < SEG_W; sx++)
        {
            const int start_idx = row_off + sx;
            if (g_seg_diff160[start_idx] < 22 || g_seg_work1[start_idx] != 0)
                continue;

            int head = 0, tail = 0;
            g_seg_bfs_q[tail++] = (uint16_t)start_idx;
            g_seg_work1[start_idx] = 1;

            int bx0 = sx, bx1 = sx, by0 = sy, by1 = sy;
            int32_t sum_x = 0, sum_y = 0;

            while (head < tail)
            {
                const int idx = (int)g_seg_bfs_q[head++];
                const int cy = idx / SEG_W;
                const int cx = idx - cy * SEG_W;

                sum_x += cx;
                sum_y += cy;
                if (cx < bx0) bx0 = cx;
                if (cx > bx1) bx1 = cx;
                if (cy < by0) by0 = cy;
                if (cy > by1) by1 = cy;

                if (cx > 0)
                {
                    const int n = idx - 1;
                    if (g_seg_diff160[n] >= 22 && g_seg_work1[n] == 0)
                    {
                        g_seg_work1[n] = 1;
                        g_seg_bfs_q[tail++] = (uint16_t)n;
                    }
                }
                if (cx + 1 < SEG_W)
                {
                    const int n = idx + 1;
                    if (g_seg_diff160[n] >= 22 && g_seg_work1[n] == 0)
                    {
                        g_seg_work1[n] = 1;
                        g_seg_bfs_q[tail++] = (uint16_t)n;
                    }
                }
                if (cy > 0)
                {
                    const int n = idx - SEG_W;
                    if (g_seg_diff160[n] >= 22 && g_seg_work1[n] == 0)
                    {
                        g_seg_work1[n] = 1;
                        g_seg_bfs_q[tail++] = (uint16_t)n;
                    }
                }
                if (cy + 1 < SEG_H)
                {
                    const int n = idx + SEG_W;
                    if (g_seg_diff160[n] >= 22 && g_seg_work1[n] == 0)
                    {
                        g_seg_work1[n] = 1;
                        g_seg_bfs_q[tail++] = (uint16_t)n;
                    }
                }
            }

            const int area = tail;
            if (area < 45)
                continue;

            // 3. Cổng ngữ nghĩa FOMO: tinh chỉnh riêng cụm thuần ốc vít (screw) và cụm thuần đai ốc đơn (nuts)
            const int cx0 = bx0 * 2 - 10;
            const int cy0 = by0 * 2 - 10;
            const int cx1 = (bx1 + 1) * 2 + 10;
            const int cy1 = (by1 + 1) * 2 + 10;

            bool has_screw = false;
            bool has_nut = false;
            for (int d = 0; d < det_cnt; d++)
            {
                if (dets[d].rx <= cx1 && (dets[d].rx + dets[d].rw) >= cx0 &&
                    dets[d].ry <= cy1 && (dets[d].ry + dets[d].rh) >= cy0)
                {
                    if (dets[d].type == 1)
                        has_screw = true;
                    else if (dets[d].type == 2)
                        has_nut = true;
                }
            }
            if ((!has_screw && !has_nut) || (has_screw && has_nut))
                continue;

            // Trường hợp Đai ốc / tán đơn lẻ (has_nut && !has_screw):
            // 1 con đai ốc hình lục giác có kích thước <= 26x26 trong 160x160 (<= 52x52px trên 320x320) và diện tích < 450.
            // Gom tuyệt đối mọi khung FOMO bị tách trên lỗ tâm/vành lục giác thành ĐÚNG 1 khung xanh căn giữa.
            // Nếu 2+ đai ốc đặt chạm sát nhau (> 26px hoặc area >= 450) -> giữ nguyên kết quả FOMO đã lọc.
            if (has_nut && !has_screw)
            {
                const int comp_w160 = bx1 - bx0 + 1;
                const int comp_h160 = by1 - by0 + 1;
                if (comp_w160 <= 26 && comp_h160 <= 26 && area < 450)
                {
                    for (int d = 0; d < det_cnt; d++)
                    {
                        if (dets[d].type == 2 &&
                            dets[d].rx <= cx1 && (dets[d].rx + dets[d].rw) >= cx0 &&
                            dets[d].ry <= cy1 && (dets[d].ry + dets[d].rh) >= cy0)
                        {
                            det_consumed[d] = true;
                        }
                    }

                    if (out_cnt < MAX_DETECTIONS)
                    {
                        const float inv_a = 1.0f / (float)area;
                        const float c320_x = ((float)sum_x * inv_a) * 2.0f + 0.5f;
                        const float c320_y = ((float)sum_y * inv_a) * 2.0f + 0.5f;
                        int bw = (int)((float)comp_w160 * 1.6f + 0.5f);
                        int bh = (int)((float)comp_h160 * 1.6f + 0.5f);
                        if (bw < 18) bw = 18;
                        if (bw > 34) bw = 34;
                        if (bh < 18) bh = 18;
                        if (bh > 34) bh = 34;

                        int rx = (int)(c320_x - bw * 0.5f + 0.5f);
                        int ry = (int)(c320_y - bh * 0.5f + 0.5f);
                        if (rx < 0) rx = 0;
                        if (ry < 0) ry = 0;
                        if (rx + bw > CAM_W) rx = CAM_W - bw;
                        if (ry + bh > CAM_H) ry = CAM_H - bh;

                        out_dets[out_cnt++] = {c320_x, c320_y, rx, ry, bw, bh, 2};
                    }
                }
                continue;
            }

            // 4. Tính PCA 2D cho cụm để phân biệt vít đơn vs cụm nhiều vít chụm nhau
            const float inv_area = 1.0f / (float)area;
            const float mx = (float)sum_x * inv_area;
            const float my = (float)sum_y * inv_area;

            float sxx = 0.0f, syy = 0.0f, sxy = 0.0f;
            for (int k = 0; k < area; k++)
            {
                const int idx = (int)g_seg_bfs_q[k];
                const int py_i = fastDiv160(idx);
                const int px_i = idx - py_i * SEG_W;
                const float dx = (float)px_i - mx;
                const float dy = (float)py_i - my;
                sxx += dx * dx;
                syy += dy * dy;
                sxy += dx * dy;
            }
            sxx *= inv_area;
            syy *= inv_area;
            sxy *= inv_area;

            const float tr = sxx + syy;
            const float diff_xy = sxx - syy;
            const float disc = sqrtf(fmaxf(0.0f, diff_xy * diff_xy + 4.0f * sxy * sxy));
            const float major_std = sqrtf(fmaxf(0.0f, 0.5f * (tr + disc)));
            const float minor_std = sqrtf(fmaxf(0.0f, 0.5f * (tr - disc)));

            // Trường hợp A: Vít đơn lẻ rõ ràng (mỏng < 2.30 ô hoặc diện tích < 210, không thể chứa 2 vít áp sát)
            if (area < 210 || (minor_std < 2.30f && major_std < 18.0f))
            {
                for (int d = 0; d < det_cnt; d++)
                {
                    if (dets[d].type == 1 &&
                        dets[d].rx <= cx1 && (dets[d].rx + dets[d].rw) >= cx0 &&
                        dets[d].ry <= cy1 && (dets[d].ry + dets[d].rh) >= cy0)
                    {
                        det_consumed[d] = true;
                    }
                }

                if (out_cnt < MAX_DETECTIONS)
                {
                    int bw = (int)(sqrtf(sxx) * 4.4f + 0.5f);
                    int bh = (int)(sqrtf(syy) * 4.4f + 0.5f);
                    if (bw < 14) bw = 14;
                    if (bw > 38) bw = 38;
                    if (bh < 14) bh = 14;
                    if (bh > 38) bh = 38;

                    const float c320_x = mx * 2.0f + 0.5f;
                    const float c320_y = my * 2.0f + 0.5f;
                    int rx = (int)(c320_x - bw * 0.5f + 0.5f);
                    int ry = (int)(c320_y - bh * 0.5f + 0.5f);
                    if (rx < 0) rx = 0;
                    if (ry < 0) ry = 0;
                    if (rx + bw > CAM_W) rx = CAM_W - bw;
                    if (ry + bh > CAM_H) ry = CAM_H - bh;

                    out_dets[out_cnt++] = {c320_x, c320_y, rx, ry, bw, bh, 1};
                }
                continue;
            }

            // Trường hợp B: Hai vít nối đuôi thẳng hàng (mỏng nhưng rất dài) -> giữ nguyên kết quả FOMO tách 2 đầu
            if (minor_std < 2.30f)
                continue;

            // Trường hợp C: Cụm nhiều vít đặt chụm/xòe quạt -> quét 12 góc tìm trục thân vít & tách từng vít
            float best_score = -1.0f;
            float best_cov = 0.0f;
            int best_ang = -1;
            float best_u_min = 0.0f;
            float best_v_std = 0.0f;
            int best_chosen_s = -1;
            int best_conf_cnt = 0;
            int best_conf_p[24];
            int best_raw_p[3][24];
            int best_raw_cnt[3] = {0, 0, 0};

            for (int ang = 0; ang < 12; ang++)
            {
                const float ax = COS_TAB[ang];
                const float ay = SIN_TAB[ang];
                const float px = -ay;
                const float py = ax;

                float u_min = 1e9f, u_max = -1e9f;
                float v_min = 1e9f, v_max = -1e9f;
                float v_sq_sum = 0.0f;

                for (int k = 0; k < area; k++)
                {
                    const int idx = (int)g_seg_bfs_q[k];
                    const int py_i = fastDiv160(idx);
                    const int px_i = idx - py_i * SEG_W;
                    const float dx = (float)px_i - mx;
                    const float dy = (float)py_i - my;
                    const float u = dx * px + dy * py;
                    const float v = dx * ax + dy * ay;
                    if (u < u_min) u_min = u;
                    if (u > u_max) u_max = u;
                    if (v < v_min) v_min = v;
                    if (v > v_max) v_max = v;
                    v_sq_sum += v * v;
                }

                const float v_std = sqrtf(v_sq_sum * inv_area);
                if (v_max - v_min < 22.0f || v_std < 5.0f)
                    continue;

                const int nbins = (int)floorf(u_max - u_min) + 1;
                if (nbins < 8 || nbins > SEG_W)
                    continue;

                const float b_lo[3] = {-0.95f * v_std, -0.30f * v_std,  0.35f * v_std};
                const float b_hi[3] = {-0.30f * v_std,  0.35f * v_std,  1.00f * v_std};

                for (int s = 0; s < 3; s++)
                {
                    memset(s_profs[s], 0, (size_t)nbins * sizeof(float));
                }

                for (int k = 0; k < area; k++)
                {
                    const int idx = (int)g_seg_bfs_q[k];
                    const int py_i = fastDiv160(idx);
                    const int px_i = idx - py_i * SEG_W;
                    const float dx = (float)px_i - mx;
                    const float dy = (float)py_i - my;
                    const float v = dx * ax + dy * ay;

                    int s = -1;
                    if (v >= b_lo[0] && v <= b_hi[0]) s = 0;
                    else if (v > b_lo[1] && v <= b_hi[1]) s = 1;
                    else if (v > b_lo[2] && v <= b_hi[2]) s = 2;
                    if (s < 0)
                        continue;

                    const float u = dx * px + dy * py;
                    int bi = (int)floorf(u - u_min + 0.5f);
                    if (bi < 0) bi = 0;
                    else if (bi >= nbins) bi = nbins - 1;
                    s_profs[s][bi] += (float)g_seg_diff160[idx];
                }

                int raw_p[3][24];
                int raw_cnt[3];
                for (int s = 0; s < 3; s++)
                {
                    const float inv_len = 1.0f / fmaxf(1.0f, b_hi[s] - b_lo[s]);
                    for (int bi = 0; bi < nbins; bi++)
                    {
                        s_tmp_prof[bi] = s_profs[s][bi] * inv_len;
                    }
                    if (nbins >= 3)
                    {
                        // Làm mượt nhẹ [0.15, 0.70, 0.15] giữ nguyên rãnh hẹp giữa 2 thân vít đặt áp sát ngược chiều (~4-5 ô)
                        s_profs[s][0] = 0.85f * s_tmp_prof[0] + 0.15f * s_tmp_prof[1];
                        for (int bi = 1; bi < nbins - 1; bi++)
                        {
                            s_profs[s][bi] = 0.15f * s_tmp_prof[bi - 1] + 0.70f * s_tmp_prof[bi] + 0.15f * s_tmp_prof[bi + 1];
                        }
                        s_profs[s][nbins - 1] = 0.15f * s_tmp_prof[nbins - 2] + 0.85f * s_tmp_prof[nbins - 1];
                    }
                    else
                    {
                        memcpy(s_profs[s], s_tmp_prof, (size_t)nbins * sizeof(float));
                    }
                    raw_cnt[s] = find1DPeaks(s_profs[s], nbins, raw_p[s], 24, 24.0f, 3.8f, 5.0f);
                }

                const float c01 = cosineCorr1D(s_profs[0], s_profs[1], nbins);
                const float c12 = cosineCorr1D(s_profs[1], s_profs[2], nbins);
                const float align_bonus = fmaxf(0.0f, 0.5f * (c01 + c12));

                float slice_qual[3] = {0.0f, 0.0f, 0.0f};
                int conf_p[3][24];
                int conf_cnt[3] = {0, 0, 0};

                for (int s = 0; s < 3; s++)
                {
                    for (int i = 0; i < raw_cnt[s]; i++)
                    {
                        const int pk = raw_p[s][i];
                        int matches = 1;
                        for (int s2 = 0; s2 < 3; s2++)
                        {
                            if (s2 == s) continue;
                            for (int j = 0; j < raw_cnt[s2]; j++)
                            {
                                if (abs(raw_p[s2][j] - pk) <= 6)
                                {
                                    matches++;
                                    break;
                                }
                            }
                        }
                        if (matches >= 2)
                        {
                            conf_p[s][conf_cnt[s]++] = pk;
                        }
                    }

                    if (conf_cnt[s] >= 2)
                    {
                        int max_gap = 0;
                        for (int k = 0; k < conf_cnt[s] - 1; k++)
                        {
                            const int g = conf_p[s][k + 1] - conf_p[s][k];
                            if (g > max_gap) max_gap = g;
                        }
                        if (max_gap <= 16)
                        {
                            float sum_drop = 0.0f;
                            float min_drop = 1e9f;
                            const int n_valleys = conf_cnt[s] - 1;
                            for (int k = 0; k < n_valleys; k++)
                            {
                                const int p1 = conf_p[s][k];
                                const int p2 = conf_p[s][k + 1];
                                float vmin_v = s_profs[s][p1];
                                for (int bi = p1 + 1; bi <= p2; bi++)
                                {
                                    if (s_profs[s][bi] < vmin_v) vmin_v = s_profs[s][bi];
                                }
                                const float pmin = fminf(s_profs[s][p1], s_profs[s][p2]);
                                const float drop = pmin - vmin_v;
                                sum_drop += drop;
                                if (drop < min_drop) min_drop = drop;
                            }
                            const float mean_drop = sum_drop / (float)n_valleys;
                            slice_qual[s] = (mean_drop + 0.6f * min_drop) * (align_bonus * align_bonus) * (1.0f + 0.12f * (float)n_valleys);
                        }
                    }
                }

                const float ang_score = (slice_qual[0] + slice_qual[1] + slice_qual[2]) / 3.0f;
                const float max_q = fmaxf(slice_qual[0], fmaxf(slice_qual[1], slice_qual[2]));

                int chosen_s = -1;
                for (int s = 0; s < 3; s++)
                {
                    if (conf_cnt[s] >= 2 && max_q > 0.0f && slice_qual[s] >= 0.72f * max_q)
                    {
                        if (chosen_s < 0 ||
                            conf_cnt[s] > conf_cnt[chosen_s] ||
                            (conf_cnt[s] == conf_cnt[chosen_s] && slice_qual[s] > slice_qual[chosen_s]))
                        {
                            chosen_s = s;
                        }
                    }
                }

                // Kiểm tra điểm tối thiểu (n >= 3 đòi hỏi >= 38 để loại góc cắt vuông góc nhiễu, n == 2 giữ >= 20 cho 2 vít áp sát),
                // mật độ vật lý (>= 120 px/vít), độ phủ >= 82% VÀ tính liên tục thân vít dọc trục v trên từng đỉnh
                const float min_ang_score = (chosen_s >= 0 && conf_cnt[chosen_s] >= 3) ? 38.0f : 20.0f;
                if (chosen_s >= 0 && ang_score >= min_ang_score && area >= 120 * conf_cnt[chosen_s] && ang_score > best_score)
                {
                    const float v_lim = 2.2f * v_std;
                    int hit_cnt = 0;
                    for (int k = 0; k < area; k++)
                    {
                        const int idx = (int)g_seg_bfs_q[k];
                        const int py_i = fastDiv160(idx);
                        const int px_i = idx - py_i * SEG_W;
                        const float dx = (float)px_i - mx;
                        const float dy = (float)py_i - my;
                        const float v = dx * ax + dy * ay;
                        if (fabsf(v) > v_lim)
                            continue;
                        const float u = dx * px + dy * py;
                        for (int ci = 0; ci < conf_cnt[chosen_s]; ci++)
                        {
                            if (fabsf(u - (u_min + (float)conf_p[chosen_s][ci])) <= 4.5f)
                            {
                                hit_cnt++;
                                break;
                            }
                        }
                    }

                    const float cov = (float)hit_cnt * inv_area;
                    if (cov >= 0.82f)
                    {
                        // Xác minh mỗi đỉnh song song thực sự là 1 thân vít liên tục dọc trục v (không phải lát cắt ngang qua các vít chéo)
                        bool all_shafts_ok = true;
                        int sum_runs = 0;
                        uint8_t occ_v[SEG_W];
                        for (int ci = 0; ci < conf_cnt[chosen_s]; ci++)
                        {
                            const float u_val = u_min + (float)conf_p[chosen_s][ci];
                            float vmin_s = 1e9f, vmax_s = -1e9f;
                            int st_px = 0;
                            for (int k = 0; k < area; k++)
                            {
                                const int idx = (int)g_seg_bfs_q[k];
                                const int py_i = fastDiv160(idx);
                                const int px_i = idx - py_i * SEG_W;
                                const float dx = (float)px_i - mx;
                                const float dy = (float)py_i - my;
                                const float u = dx * px + dy * py;
                                if (fabsf(u - u_val) > 2.3f)
                                    continue;
                                const float v = dx * ax + dy * ay;
                                if (v < vmin_s) vmin_s = v;
                                if (v > vmax_s) vmax_s = v;
                                st_px++;
                            }
                            if (st_px < 40)
                            {
                                all_shafts_ok = false;
                                break;
                            }
                            const int nv = (int)floorf(vmax_s - vmin_s) + 1;
                            if (nv < 18 || nv > SEG_W)
                            {
                                all_shafts_ok = false;
                                break;
                            }
                            memset(occ_v, 0, (size_t)nv);
                            for (int k = 0; k < area; k++)
                            {
                                const int idx = (int)g_seg_bfs_q[k];
                                const int py_i = fastDiv160(idx);
                                const int px_i = idx - py_i * SEG_W;
                                const float dx = (float)px_i - mx;
                                const float dy = (float)py_i - my;
                                const float u = dx * px + dy * py;
                                if (fabsf(u - u_val) > 2.3f)
                                    continue;
                                const float v = dx * ax + dy * ay;
                                int vbi = (int)floorf(v - vmin_s + 0.5f);
                                if (vbi < 0) vbi = 0;
                                else if (vbi >= nv) vbi = nv - 1;
                                occ_v[vbi] = 1;
                            }
                            int occ_cnt = 0;
                            int best_r = 0;
                            int bi = 0;
                            while (bi < nv)
                            {
                                if (occ_v[bi] == 0)
                                {
                                    bi++;
                                    continue;
                                }
                                int rs = bi, re = bi, gap = 0, bj = bi + 1;
                                occ_cnt++;
                                while (bj < nv)
                                {
                                    if (occ_v[bj])
                                    {
                                        occ_cnt++;
                                        re = bj;
                                        gap = 0;
                                    }
                                    else
                                    {
                                        gap++;
                                        if (gap > 2)
                                            break;
                                    }
                                    bj++;
                                }
                                const int rlen = re - rs + 1;
                                if (rlen > best_r) best_r = rlen;
                                bi = bj;
                            }
                            if (best_r < 18 || best_r * 4 < occ_cnt * 3)
                            {
                                all_shafts_ok = false;
                                break;
                            }
                            sum_runs += best_r;
                        }

                        if (all_shafts_ok && sum_runs >= 24 * conf_cnt[chosen_s])
                        {
                            best_score = ang_score;
                            best_cov = cov;
                            best_ang = ang;
                            best_u_min = u_min;
                            best_v_std = v_std;
                            best_chosen_s = chosen_s;
                            best_conf_cnt = conf_cnt[chosen_s];
                            memcpy(best_conf_p, conf_p[chosen_s], (size_t)best_conf_cnt * sizeof(int));
                            for (int s = 0; s < 3; s++)
                            {
                                best_raw_cnt[s] = raw_cnt[s];
                                memcpy(best_raw_p[s], raw_p[s], (size_t)raw_cnt[s] * sizeof(int));
                            }
                        }
                    }
                }
            }

            if (best_ang >= 0 && best_conf_cnt >= 2)
            {
                for (int d = 0; d < det_cnt; d++)
                {
                    if (dets[d].type == 1 &&
                        dets[d].rx <= cx1 && (dets[d].rx + dets[d].rw) >= cx0 &&
                        dets[d].ry <= cy1 && (dets[d].ry + dets[d].rh) >= cy0)
                    {
                        det_consumed[d] = true;
                    }
                }

                const float ax = COS_TAB[best_ang];
                const float ay = SIN_TAB[best_ang];
                const float px = -ay;
                const float py = ax;
                const float v_mids[3] = {-0.625f * best_v_std, 0.025f * best_v_std, 0.675f * best_v_std};

                const float hw320 = fmaxf(6.0f, fabsf(ax) * 20.0f + fabsf(px) * 5.0f);
                const float hh320 = fmaxf(6.0f, fabsf(ay) * 20.0f + fabsf(py) * 5.0f);
                const int bw = (int)(hw320 * 2.0f + 0.5f);
                const int bh = (int)(hh320 * 2.0f + 0.5f);

                float par_u[24], par_v[24];
                int par_cnt = 0;

                for (int k = 0; k < best_conf_cnt && out_cnt < MAX_DETECTIONS; k++)
                {
                    const int pk = best_conf_p[k];
                    float u_sum = (float)pk;
                    float v_sum = v_mids[best_chosen_s];
                    int m_cnt = 1;

                    for (int s2 = 0; s2 < 3; s2++)
                    {
                        if (s2 == best_chosen_s) continue;
                        int best_m = -1;
                        int best_d = 7;
                        for (int j = 0; j < best_raw_cnt[s2]; j++)
                        {
                            const int dist = abs(best_raw_p[s2][j] - pk);
                            if (dist < best_d)
                            {
                                best_d = dist;
                                best_m = best_raw_p[s2][j];
                            }
                        }
                        if (best_m >= 0)
                        {
                            u_sum += (float)best_m;
                            v_sum += v_mids[s2];
                            m_cnt++;
                        }
                    }

                    const float u_val = best_u_min + (u_sum / (float)m_cnt);
                    const float v_val = v_sum / (float)m_cnt;
                    if (par_cnt < 24)
                    {
                        par_u[par_cnt] = u_val;
                        par_v[par_cnt] = v_val;
                        par_cnt++;
                    }
                    const float cx160 = mx + u_val * px + v_val * ax;
                    const float cy160 = my + u_val * py + v_val * ay;
                    const float c320_x = cx160 * 2.0f + 0.5f;
                    const float c320_y = cy160 * 2.0f + 0.5f;

                    int rx = (int)(c320_x - bw * 0.5f + 0.5f);
                    int ry = (int)(c320_y - bh * 0.5f + 0.5f);
                    if (rx < 0) rx = 0;
                    if (ry < 0) ry = 0;
                    if (rx + bw > CAM_W) rx = CAM_W - bw;
                    if (ry + bh > CAM_H) ry = CAM_H - bh;

                    out_dets[out_cnt++] = {c320_x, c320_y, rx, ry, bw, bh, 1};
                }

                // Bóc phần dư (residual peel) cho cụm lai (ví dụ 3 vít song song + 1 vít đứng vuông góc chạm rìa):
                // Chỉ kích hoạt khi độ phủ song song < 92% và còn >= 80 pixel chưa được phủ bởi nhóm song song.
                if (best_cov < 0.92f && par_cnt > 0 && out_cnt < MAX_DETECTIONS)
                {
                    int rem_after = 0;
                    for (int k = 0; k < area; k++)
                    {
                        const int idx = (int)g_seg_bfs_q[k];
                        const int py_i = fastDiv160(idx);
                        const int px_i = idx - py_i * SEG_W;
                        const float dx = (float)px_i - mx;
                        const float dy = (float)py_i - my;
                        const float u = dx * px + dy * py;
                        const float v = dx * ax + dy * ay;
                        bool covered_par = false;
                        for (int p = 0; p < par_cnt; p++)
                        {
                            if (fabsf(u - par_u[p]) <= 3.8f && fabsf(v - par_v[p]) <= 20.5f)
                            {
                                covered_par = true;
                                break;
                            }
                        }
                        if (covered_par)
                            g_seg_work1[idx] = 2;
                        else
                            rem_after++;
                    }

                    if (rem_after >= 80)
                    {
                        Detection res_peeled[6];
                        const int max_res = (MAX_DETECTIONS - out_cnt < 6) ? (MAX_DETECTIONS - out_cnt) : 6;
                        const int res_cnt = peelNonParallelScrews(g_seg_bfs_q, area, mx, my,
                                                                  g_seg_diff160, g_seg_work1,
                                                                  s_profs[0], s_profs[1], s_profs[2],
                                                                  res_peeled, max_res, 3200.0f, 62);
                        for (int k = 0; k < res_cnt && out_cnt < MAX_DETECTIONS; k++)
                        {
                            out_dets[out_cnt++] = res_peeled[k];
                        }
                    }
                }
            }
            else
            {
                // Cụm nhiều vít không song song / cụm lai (hình sao/nan quạt/chữ X, V, T, L/3 chéo + 1 đứng) -> bóc tách 18 góc
                Detection peeled[12];
                const int max_peel = (MAX_DETECTIONS - out_cnt < 12) ? (MAX_DETECTIONS - out_cnt) : 12;
                const int peeled_cnt = (area >= 320 && minor_std >= 2.50f && max_peel >= 2)
                    ? peelNonParallelScrews(g_seg_bfs_q, area, mx, my, g_seg_diff160, g_seg_work1,
                                            s_profs[0], s_profs[1], s_profs[2], peeled, max_peel, 2800.0f, 58)
                    : 0;
                if (peeled_cnt >= 2)
                {
                    for (int d = 0; d < det_cnt; d++)
                    {
                        if (dets[d].type == 1 &&
                            dets[d].rx <= cx1 && (dets[d].rx + dets[d].rw) >= cx0 &&
                            dets[d].ry <= cy1 && (dets[d].ry + dets[d].rh) >= cy0)
                        {
                            det_consumed[d] = true;
                        }
                    }
                    for (int k = 0; k < peeled_cnt && out_cnt < MAX_DETECTIONS; k++)
                    {
                        out_dets[out_cnt++] = peeled[k];
                    }
                }
                else if (area < 340 && minor_std < 3.3f && major_std < 18.0f)
                {
                    // Xác nhận lại là 1 vít đơn hơi dày bóng đổ (không tách được thành 2) -> gom sạch thành đúng 1 khung
                    for (int d = 0; d < det_cnt; d++)
                    {
                        if (dets[d].type == 1 &&
                            dets[d].rx <= cx1 && (dets[d].rx + dets[d].rw) >= cx0 &&
                            dets[d].ry <= cy1 && (dets[d].ry + dets[d].rh) >= cy0)
                        {
                            det_consumed[d] = true;
                        }
                    }
                    if (out_cnt < MAX_DETECTIONS)
                    {
                        int bw = (int)(sqrtf(sxx) * 4.4f + 0.5f);
                        int bh = (int)(sqrtf(syy) * 4.4f + 0.5f);
                        if (bw < 14) bw = 14;
                        if (bw > 38) bw = 38;
                        if (bh < 14) bh = 14;
                        if (bh > 38) bh = 38;
                        const float c320_x = mx * 2.0f + 0.5f;
                        const float c320_y = my * 2.0f + 0.5f;
                        int rx = (int)(c320_x - bw * 0.5f + 0.5f);
                        int ry = (int)(c320_y - bh * 0.5f + 0.5f);
                        if (rx < 0) rx = 0;
                        if (ry < 0) ry = 0;
                        if (rx + bw > CAM_W) rx = CAM_W - bw;
                        if (ry + bh > CAM_H) ry = CAM_H - bh;
                        out_dets[out_cnt++] = {c320_x, c320_y, rx, ry, bw, bh, 1};
                    }
                }
            }
        }
    }

    // 5. Giữ nguyên tất cả các phát hiện FOMO không bị thay thế (đai ốc & fallback vít khó)
    for (int d = 0; d < det_cnt && out_cnt < MAX_DETECTIONS; d++)
    {
        if (!det_consumed[d])
        {
            out_dets[out_cnt++] = dets[d];
        }
    }

    memcpy(dets, out_dets, (size_t)out_cnt * sizeof(Detection));
    det_cnt = out_cnt;
}

// ----- TASK AI WORKER BẤT ĐỒNG BỘ (ĐỘC QUYỀN 100% CORE 1, Priority 2) -----

void ai_worker_task(void *pvParameters)
{
    signal_t signal;
    signal.total_length = AI_INPUT_W * AI_INPUT_H; // Ví dụ 256 * 256 = 65,536 pixels
    signal.get_data = &raw_feature_get_data;
    bool first_inference = true;

    while (1)
    {
        if (xSemaphoreTake(xAiTriggerSem, portMAX_DELAY) == pdTRUE)
        {
            uint32_t t_start = millis();
            ei_impulse_result_t result = {0};
            EI_IMPULSE_ERROR res = run_classifier(&signal, &result, false);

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

                    // Quy đổi tọa độ từ không gian AI (AI_INPUT_W x AI_INPUT_H) sang khung hình hiển thị 320x320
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
                        temp_dets[det_cnt].rx = (int)(bb.x * SCALE_AI_TO_CAM + 0.5f);
                        temp_dets[det_cnt].ry = (int)(bb.y * SCALE_AI_TO_CAM + 0.5f);
                        temp_dets[det_cnt].rw = (int)(bb.width * SCALE_AI_TO_CAM + 0.5f);
                        temp_dets[det_cnt].rh = (int)(bb.height * SCALE_AI_TO_CAM + 0.5f);
                        temp_dets[det_cnt].type = t;
                        det_cnt++;
                    }
                }
                mergeSplitDetections(temp_dets, det_cnt);
                refineScrewDetectionsWithVision(g_ai_gray160, temp_dets, det_cnt);
                // Hậu gộp riêng cho đai ốc (type == 2) nếu đốm đèn chói cắt 1 đai ốc thành 2 cung trên/dưới,
                // tuyệt đối không gộp lại các vít đặt chụm sát vừa được tách chính xác ở bước thị giác.
                mergeSplitDetections(temp_dets, det_cnt, 2);
#endif

                if (xSemaphoreTake(xAiMutex, pdMS_TO_TICKS(10)) == pdTRUE)
                {
                    memcpy(g_latest_detections, temp_dets, sizeof(Detection) * det_cnt);
                    g_latest_detections_count = det_cnt;
                    g_has_new_detections = true;
                    xSemaphoreGive(xAiMutex);
                }
            }
            else
            {
                Serial.printf("[AI Worker] Lỗi suy luận run_classifier: %d | Free PSRAM: %u B\n",
                              (int)res, (unsigned int)ESP.getFreePsram());
            }

            uint32_t t_total = millis() - t_start;
            // Lần chạy đầu tiên bao gồm cấp phát Persistent Arena + AllocateTensors (~80ms)
            if (first_inference)
            {
                first_inference = false;
                uint32_t steady_est = (uint32_t)(result.timing.dsp + result.timing.classification + result.timing.postprocessing);
                g_latest_ai_time_ms = (uint16_t)steady_est;
                Serial.printf("[AI Init] Lan dau: %u ms (DSP: %d ms, NN: %d ms, Post: %d ms) | res=%d | Free PSRAM: %u KB | Free DRAM: %u KB\n",
                              t_total, result.timing.dsp, result.timing.classification, result.timing.postprocessing,
                              (int)res,
                              (unsigned int)(ESP.getFreePsram() / 1024),
                              (unsigned int)(heap_caps_get_free_size(MALLOC_CAP_INTERNAL) / 1024));
            }
            else
            {
                g_latest_ai_time_ms = (uint16_t)t_total;
                static uint32_t last_ai_log = 0;
                if (millis() - last_ai_log >= 2000)
                {
                    last_ai_log = millis();
                    Serial.printf("[AI Timing] Tong: %u ms (DSP: %d ms, NN: %d ms, Post: %d ms) - < 500ms: %s | Free PSRAM: %u KB | Free DRAM: %u KB\n",
                                  t_total, result.timing.dsp, result.timing.classification, result.timing.postprocessing,
                                  t_total < 500 ? "DAT" : "CHUA DAT",
                                  (unsigned int)(ESP.getFreePsram() / 1024),
                                  (unsigned int)(heap_caps_get_free_size(MALLOC_CAP_INTERNAL) / 1024));
                }
            }

            // Nhường 1 tick cho IDLE1 reset Task Watchdog rồi mở cờ và đánh thức Camera Task ngay lập tức (< 1ms)
            vTaskDelay(1);
            __sync_synchronize();
            g_ai_worker_busy = false;
            if (g_cam_task_handle)
            {
                xTaskNotifyGive(g_cam_task_handle);
            }
        }
    }
}

// ----- PHÁT HIỆN THAY ĐỔI KHUNG HÌNH SIÊU NHẸ (32x32 LƯỚI, < 0.3ms) -----
// Khi khung cảnh đứng yên, AI ở trạng thái sẵn sàng (idle) để ngay giây phút vật thể mới xuất hiện
// sẽ suy luận TỨC THỜI (0ms chờ vòng AI cũ) -> giảm độ trễ phản hồi thực tế từ ~0.9s xuống ~0.45s!
static uint8_t g_motion_ref[32 * 32];
static uint8_t g_motion_cur[32 * 32];
static bool g_motion_ref_valid = false;

static int IRAM_ATTR computeSceneChangeScore(const uint8_t *rgb565_320)
{
    int changed = 0;
    int idx = 0;
    for (int gy = 0; gy < 32; gy++)
    {
        const uint8_t *row = rgb565_320 + (size_t)(gy * 10 + 4) * CAM_W * 2;
        for (int gx = 0; gx < 32; gx++)
        {
            const uint8_t *p = row + (size_t)(gx * 10 + 4) * 2;
            uint8_t b0 = p[0], b1 = p[1];
            // Tổng kênh R(5) + G(5) + B(5) trong miền [0..93]
            uint8_t lum = (uint8_t)((b0 >> 3) + (((b0 & 7) << 2) | (b1 >> 6)) + (b1 & 31));
            g_motion_cur[idx] = lum;
            if (g_motion_ref_valid)
            {
                int diff = (int)lum - (int)g_motion_ref[idx];
                if (diff < 0) diff = -diff;
                if (diff >= 6) changed++;
            }
            idx++;
        }
    }
    return g_motion_ref_valid ? changed : 999;
}

// ----- TASK CAMERA & STREAM MASTER (Core 0, Priority 3 - 320x320 RGB565 MƯỢT MÀ) -----

void camera_stream_task(void *pvParameters)
{
    uint32_t frame_counter = 0;
    uint32_t last_fps_time = millis();
    uint32_t last_ai_trigger_ms = 0;
    int settle_ai_runs = 2; // Chạy ít nhất 2 lượt sau khởi động hoặc sau chuyển động để chốt vật thể

    while (1)
    {
        if (reset_requested)
        {
            if (xSemaphoreTake(xFrameMutex, pdMS_TO_TICKS(10)) == pdTRUE)
            {
                reset_requested = false;
                doResetCounters();
                current_epoch = g_pending_reset_epoch;
                shared_epoch = current_epoch;
                shared_cs = 0;
                shared_cn = 0;
                shared_ts = 0;
                shared_tn = 0;
                g_priority_tx_frame = true;
                xSemaphoreGive(xFrameMutex);
            }
            else
            {
                reset_requested = false;
                doResetCounters();
                current_epoch = g_pending_reset_epoch;
            }
            g_motion_ref_valid = false;
            settle_ai_runs = 2;
        }

        camera_fb_t *live_fb = esp_camera_fb_get();
        if (!live_fb)
        {
            vTaskDelay(pdMS_TO_TICKS(5));
            continue;
        }

        // 1. Cắt giữa HVGA (480x320) -> đúng 320x320 RGB565 nguyên bản vào g_rgb_write_buf
        if (g_rgb_write_buf && live_fb->len >= (size_t)(live_fb->width * live_fb->height * 2))
        {
            centerCropTo320x320_RGB565(live_fb->buf, live_fb->width, live_fb->height, g_rgb_write_buf);
        }

        // Trả buffer phần cứng camera ngay lập tức để tránh đầy hàng đợi DMA
        esp_camera_fb_return(live_fb);

        // 2. Kích hoạt AI thông minh: phản hồi TỨC THỜI khi có vật thể vào/ra hoặc chờ xác nhận khung 2,
        //    giãn chu kỳ kiểm tra tĩnh lên 2000ms khi cảnh đứng yên để khung đứng im & giảm rung do đèn 50Hz.
        if (!g_ai_worker_busy && g_fast_rgb565_input_buf && g_rgb_write_buf)
        {
            uint32_t now_t = millis();
            int diff_pts = computeSceneChangeScore(g_rgb_write_buf);
            bool motion_detected = (diff_pts >= 5);
            bool need_confirm = hasUnconfirmedTracks();
            bool heartbeat_due = (last_ai_trigger_ms == 0) || (now_t - last_ai_trigger_ms >= 2000);

            if (motion_detected)
            {
                settle_ai_runs = 2;
            }

            if (motion_detected || need_confirm || settle_ai_runs > 0 || heartbeat_due)
            {
                if (!motion_detected && settle_ai_runs > 0)
                {
                    settle_ai_runs--;
                }
                memcpy(g_motion_ref, g_motion_cur, sizeof(g_motion_ref));
                g_motion_ref_valid = true;
                resize320ToAI_RGB565(g_rgb_write_buf, g_fast_rgb565_input_buf);
                if (g_ai_gray160)
                {
                    downsample320RGB565ToGray160(g_rgb_write_buf, g_ai_gray160);
                }
                __sync_synchronize();
                g_ai_worker_busy = true;
                last_ai_trigger_ms = now_t;
                xSemaphoreGive(xAiTriggerSem);
            }
        }

        // 3. Cập nhật Tracker ngay khi AI có kết quả mới
        bool ai_just_updated = false;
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
                ai_just_updated = true;
            }
        }

        // 4. Vẽ Bounding Box sắc nét trên khung hình 320x320 RGB565 (chỉ vẽ vật thể đã xác nhận -> không nháy nhiễu 1 khung)
        if (g_rgb_write_buf)
        {
            for (int i = 0; i < tracked_screws_count; i++)
            {
                if (tracked_screws[i].counted && tracked_screws[i].disappeared == 0 && tracked_screws[i].rw > 0 && tracked_screws[i].rh > 0)
                {
                    drawRectangle(g_rgb_write_buf, CAM_W, CAM_H,
                                  tracked_screws[i].rx, tracked_screws[i].ry,
                                  tracked_screws[i].rw, tracked_screws[i].rh,
                                  255, 0, 0); // Đỏ cho Screws
                }
            }

            for (int i = 0; i < tracked_nuts_count; i++)
            {
                if (tracked_nuts[i].counted && tracked_nuts[i].disappeared == 0 && tracked_nuts[i].rw > 0 && tracked_nuts[i].rh > 0)
                {
                    drawRectangle(g_rgb_write_buf, CAM_W, CAM_H,
                                  tracked_nuts[i].rx, tracked_nuts[i].ry,
                                  tracked_nuts[i].rw, tracked_nuts[i].rh,
                                  0, 255, 0); // Xanh lá cho Nuts
                }
            }
        }

        // 5. Đo FPS thực tế của khung hình 320x320
        frame_counter++;
        uint32_t now_ms = millis();
        if (now_ms - last_fps_time >= 1000)
        {
            g_measured_fps = (frame_counter * 1000.0f) / (now_ms - last_fps_time);
            frame_counter = 0;
            last_fps_time = now_ms;
            Serial.printf("[FPS] %.1f (320x320) | AI: %u ms | Screws: %u (cur %d) | Nuts: %u (cur %d)\n",
                          g_measured_fps, (unsigned int)g_latest_ai_time_ms,
                          (unsigned int)total_screw, currentScrew, (unsigned int)total_nuts, currentNuts);
        }

        // 6. Hoán đổi con trỏ Zero-Copy sang TCP Stream Task (không memcpy 204KB dưới mutex!)
        if (g_rgb_write_buf && xSemaphoreTake(xFrameMutex, pdMS_TO_TICKS(5)) == pdTRUE)
        {
            uint8_t *tmp = g_rgb_ready_buf;
            g_rgb_ready_buf = g_rgb_write_buf;
            g_rgb_write_buf = tmp;

            shared_cs = currentScrew;
            shared_cn = currentNuts;
            shared_ts = total_screw;
            shared_tn = total_nuts;
            shared_epoch = current_epoch;
            shared_fps = g_measured_fps;
            shared_ai_time = g_latest_ai_time_ms;
            shared_has_new_frame = true;
            g_frame_waiting_for_tx = true;
            if (ai_just_updated)
            {
                g_priority_tx_frame = true;
            }

            xSemaphoreGive(xFrameMutex);
            xSemaphoreGive(xFrameReadySem);
        }

        // Khi AI đang chạy -> giãn nhịp camera 110ms nhường tối đa Core 0 & PSRAM cho Dual-Core AI;
        // khi AI đang rảnh -> bắt khung nhanh 45ms (~20 FPS) để phát hiện chuyển động vật thể chỉ sau ~22ms!
        static uint32_t last_camera_tick = 0;
        uint32_t now_tick = millis();
        uint32_t target_period = g_ai_worker_busy ? 110U : 45U;
        uint32_t wait_ms = 5;
        if (last_camera_tick != 0)
        {
            uint32_t elapsed = now_tick - last_camera_tick;
            if (elapsed < target_period)
            {
                wait_ms = target_period - elapsed;
            }
        }
        ulTaskNotifyTake(pdTRUE, pdMS_TO_TICKS(wait_ms));
        last_camera_tick = millis();
    }
}

// ----- TASK STREAMING CAO TỐC QUA TCP (Core 0, Priority 2) -----

#define TCP_TX_BUF_SIZE (sizeof(StreamPacketHeader) + 65536)

void tcp_stream_task(void *pvParameters)
{
    // Cấp phát buffer truyền JPEG 64KB trong PSRAM (g_rgb_encode_buf đã cấp phát tĩnh ở setup())
    uint8_t *tcp_tx_buf = (uint8_t *)ps_malloc(TCP_TX_BUF_SIZE);

    Serial.printf("[TCP Stream Task] Khởi động trên Core %d | tx_buf: %s | encode_buf: %s | Free DRAM: %d B | Free PSRAM: %d KB\n",
                  xPortGetCoreID(),
                  tcp_tx_buf ? "OK" : "NULL",
                  g_rgb_encode_buf ? "OK" : "NULL",
                  (int)heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
                  (int)(ESP.getFreePsram() / 1024));

    if (!tcp_tx_buf || !g_rgb_encode_buf)
    {
        Serial.println("[TCP Stream] ERR: Không đủ bộ nhớ PSRAM cho bộ đệm stream 320x320!");
        vTaskDelete(NULL);
        return;
    }

    int stream_sock = -1;
    uint32_t last_reconnect_try = 0;
    uint32_t last_wifi_retry = 0;
    int connect_fail_count = 0;

    static uint32_t tx_frames = 0;
    static uint32_t last_tx_fps_time = millis();
    static uint32_t last_tx_done_ms = 0;

    while (1)
    {
        uint32_t min_tx_interval = g_ai_worker_busy ? 220U : 150U;
        bool need_tx_now = g_priority_tx_frame || (millis() - last_tx_done_ms >= min_tx_interval);
        if (g_frame_waiting_for_tx && need_tx_now)
            g_tcp_wants_core0 = true;
        if (xSemaphoreTake(xFrameReadySem, pdMS_TO_TICKS(40)) == pdTRUE)
        {
            g_tcp_wants_core0 = false;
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

            // Hoán đổi con trỏ Zero-Copy (0 byte memcpy!) và đọc/xóa cờ ưu tiên nguyên tử dưới xFrameMutex
            if (xSemaphoreTake(xFrameMutex, pdMS_TO_TICKS(10)) == pdTRUE)
            {
                bool is_priority = g_priority_tx_frame;
                uint32_t tx_interval = g_ai_worker_busy ? 220U : 150U;
                if (!is_priority && (millis() - last_tx_done_ms < tx_interval))
                {
                    // Bỏ qua khung trung gian chưa có kết quả AI mới -> nhường 100% Core 0 cho AI_Helper_C0 dual-core!
                    g_frame_waiting_for_tx = false;
                }
                else if (shared_has_new_frame && g_rgb_ready_buf)
                {
                    uint8_t *tmp = g_rgb_encode_buf;
                    g_rgb_encode_buf = g_rgb_ready_buf;
                    g_rgb_ready_buf = tmp;

                    cs = shared_cs;
                    cn = shared_cn;
                    ts = shared_ts;
                    tn = shared_tn;
                    ep = shared_epoch;
                    fps_val = shared_fps;
                    ai_time = shared_ai_time;
                    shared_has_new_frame = false;
                    g_frame_waiting_for_tx = false;
                    g_priority_tx_frame = false;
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
                        tv.tv_sec = 2;
                        tv.tv_usec = 0; // 2s timeout chịu được jitter WiFi mà không rớt socket TCP
                        setsockopt(new_sock, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
                        setsockopt(new_sock, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

                        int keepalive = 1;
                        setsockopt(new_sock, SOL_SOCKET, SO_KEEPALIVE, &keepalive, sizeof(keepalive));

                        int sndbuf = 65536;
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
                            Serial.println("[TCP Stream] Kết nối Server THÀNH CÔNG! Bắt đầu truyền luồng 320x320 sắc nét...");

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
                                    else if (r == 0)
                                    {
                                        // Peer đóng kết nối ngay lập tức
                                        break;
                                    }
                                    else
                                    {
                                        if (errno != EAGAIN && errno != EWOULDBLOCK)
                                        {
                                            break;
                                        }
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
                                    if (!send_all(stream_sock, auth_msg, to_send))
                                    {
                                        Serial.println("[TCP Stream] Lỗi gửi phản hồi AUTH tới máy chủ! Đóng kết nối để thử lại...");
                                        close(stream_sock);
                                        stream_sock = -1;
                                        connect_fail_count++;
                                        continue;
                                    }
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

            // Báo Core 1 biết Core 0 đang nén/gửi JPEG để không dispatch sang Core 0 gây stall chờ semaphore
            g_core0_busy_streaming = true;
            __sync_synchronize();

            // Nén JPEG Màu tự nhiên 320x320 (RGB565) chất lượng 30 (sắc nét ~3.5-8KB, nhanh hơn ~15%)
            bool enc_ok = fast_fmt2jpg_into_buffer(g_rgb_encode_buf, CAM_RGB565_SIZE, CAM_W, CAM_H, PIXFORMAT_RGB565, 30, dest_jpg_ptr, max_jpg_space, &jpg_len);
            if (!enc_ok || jpg_len > 32000)
            {
                enc_ok = fast_fmt2jpg_into_buffer(g_rgb_encode_buf, CAM_RGB565_SIZE, CAM_W, CAM_H, PIXFORMAT_RGB565, 20, dest_jpg_ptr, max_jpg_space, &jpg_len);
            }

            // Giải phóng cờ bận Core 0 NGAY sau khi nén JPEG xong để AI_Helper_C0 tận dụng Core 0 trong lúc gửi TCP
            g_core0_busy_streaming = false;
            __sync_synchronize();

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

            last_tx_done_ms = millis();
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
                                if (xSemaphoreTake(xFrameMutex, pdMS_TO_TICKS(10)) == pdTRUE)
                                {
                                    if (new_epoch != current_epoch && new_epoch != g_pending_reset_epoch)
                                    {
                                        g_pending_reset_epoch = new_epoch;
                                        reset_requested = true;
                                        Serial.printf("[TCP Stream] Nhận lệnh Reset từ Server, epoch mới: %d\n", new_epoch);
                                    }
                                    xSemaphoreGive(xFrameMutex);
                                }
                                else if (new_epoch != current_epoch && new_epoch != g_pending_reset_epoch)
                                {
                                    g_pending_reset_epoch = new_epoch;
                                    reset_requested = true;
                                    Serial.printf("[TCP Stream] Nhận lệnh Reset từ Server, epoch mới: %d\n", new_epoch);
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
            // Nhường 5ms để IDLE0 reset Watchdog; chu kỳ nén tiếp theo được kiểm soát bằng last_tx_done_ms & g_priority_tx_frame
            vTaskDelay(pdMS_TO_TICKS(5));
        }
        else
        {
            vTaskDelay(pdMS_TO_TICKS(5));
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
    config.frame_size = FRAMESIZE_HVGA;        // 480x320 gốc -> Center-Crop đúng 320x320 sắc nét 1:1
    config.jpeg_quality = 12;
    config.fb_count = 2;                       // Double buffering trong 8MB OPI PSRAM (~600KB)
    config.grab_mode = CAMERA_GRAB_LATEST;     // Luôn lấy khung hình mới nhất, không tồn đọng độ trễ
    config.fb_location = CAMERA_FB_IN_PSRAM;   // Lưu framebuffer trong PSRAM, dành trọn SRAM nội cho DMA & WiFi

    esp_err_t err = esp_camera_init(&config);
    if (err != ESP_OK)
    {
        Serial.printf("[Camera] Khởi tạo FRAMESIZE_HVGA (480x320) thất bại (0x%x), đang giải phóng và thử lại...\n", err);
        esp_camera_deinit();
        delay(200);
        err = esp_camera_init(&config);
        if (err != ESP_OK)
        {
            return false;
        }
    }

    // Tinh chỉnh phần cứng cảm biến OV2640 cho hình ảnh 320x320 sắc nét & tốc độ ~10 FPS ổn định
    sensor_t *s = esp_camera_sensor_get();
    if (s != NULL)
    {
        // Tinh chỉnh CLKRC (Bank 1, reg 0x11) clk_div=3 giúp OV2640 HVGA đạt ~14 FPS mượt mà mà ít chiếm băng thông PSRAM
        s->set_reg(s, 0x111, 0x3F, 3);
        s->set_brightness(s, 0);    // Giảm về 0 tránh cháy trắng/lóa sáng nền & ren vít
        s->set_contrast(s, 1);      // Tăng tương phản (+1) tách rõ các rãnh ren ốc
        s->set_saturation(s, 1);    // Độ bão hòa vừa (+1) hạn chế nhiễu màu AWB
        s->set_special_effect(s, 0);// 0: Màu tự nhiên (RGB Color), không đen trắng
        s->set_whitebal(s, 1);      // Tự động cân bằng trắng
        s->set_awb_gain(s, 1);      // Tự động điều chỉnh Gain AWB
        s->set_wb_mode(s, 0);       // Chế độ AWB tự động
        s->set_gain_ctrl(s, 1);     // Auto Gain Control
        s->set_exposure_ctrl(s, 1); // Auto Exposure Control
        s->set_aec2(s, 1);          // Bật DSP AEC2 giúp phơi sáng ổn định hơn dưới đèn trong nhà
        s->set_ae_level(s, -1);     // Hạ nhẹ phơi sáng (-1) chống cháy trắng đốm lóa giữa bàn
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

    // 1. Kiểm tra phần cứng PSRAM bắt buộc cho Edge Impulse FOMO + ESP-NN S3
    if (!psramInit() || !psramFound())
    {
        Serial.println("\n=======================================================");
        Serial.println("[LỖI FATAL] Không tìm thấy PSRAM trên ESP32-S3!");
        Serial.printf("[LỖI FATAL] Mô hình FOMO %dx%d %s + ESP-NN S3 yêu cầu Tensor Arena + bộ đệm camera trong PSRAM.\n",
                      AI_INPUT_W, AI_INPUT_H, AI_COLOR_MODE);
        Serial.println("[LỖI FATAL] Vui lòng sử dụng ESP32-S3 phiên bản có 8MB Octal PSRAM (N8R8 / N16R8)!");
        Serial.println("=======================================================\n");
        while (1)
        {
            delay(1000);
        }
    }

    size_t total_psram = ESP.getPsramSize();
    size_t free_psram = ESP.getFreePsram();
    const size_t expected_arena = (size_t)EI_CLASSIFIER_TFLITE_LARGEST_ARENA_SIZE + (size_t)EI_TFLITE_ESP_NN_ARENA_EXTRA;
    const size_t min_required_psram = expected_arena + (CAM_CAPTURE_W * CAM_CAPTURE_H * 2 * 2) + (CAM_RGB565_SIZE * 3) + AI_RGB565_SIZE + 65536;
    Serial.printf("[Hệ thống] Đã tìm thấy PSRAM: Tổng %u bytes (%.1f MB), Còn trống %u bytes (%.2f MB)\n",
                  (unsigned int)total_psram, total_psram / (1024.0f * 1024.0f),
                  (unsigned int)free_psram, free_psram / (1024.0f * 1024.0f));

    if (free_psram < min_required_psram)
    {
        Serial.printf("[LỖI FATAL] PSRAM còn trống (%u bytes) nhỏ hơn mức yêu cầu tối thiểu (%u bytes) cho FOMO %dx%d!\n",
                      (unsigned int)free_psram, (unsigned int)min_required_psram, AI_INPUT_W, AI_INPUT_H);
        while (1)
        {
            delay(1000);
        }
    }

    // 2. Cấp phát tĩnh Triple-Buffer 320x320 RGB565 (3 x 204,800 B) + AI Input Buffer (256x256 = 131,072 B) trong PSRAM
    // Toàn bộ bộ đệm lớn được cấp phát 1 lần duy nhất lúc khởi động -> không bao giờ phân mảnh/tràn RAM
    g_rgb_write_buf = (uint8_t *)ps_malloc(CAM_RGB565_SIZE);
    g_rgb_ready_buf = (uint8_t *)ps_malloc(CAM_RGB565_SIZE);
    g_rgb_encode_buf = (uint8_t *)ps_malloc(CAM_RGB565_SIZE);
    g_fast_rgb565_input_buf = (uint8_t *)ps_malloc(AI_RGB565_SIZE);

    if (!g_rgb_write_buf || !g_rgb_ready_buf || !g_rgb_encode_buf || !g_fast_rgb565_input_buf)
    {
        Serial.println("[Hệ thống] LỖI FATAL: Không thể cấp phát bộ đệm RGB565 trong PSRAM!");
        while (1) delay(1000);
    }

    g_ai_gray160  = (uint8_t *)ps_malloc(SEG_PIXELS);
    g_seg_work1   = (uint8_t *)ps_malloc(SEG_PIXELS);
    g_seg_diff160 = (uint8_t *)ps_malloc(SEG_PIXELS);
    g_seg_integ   = (int32_t *)ps_malloc((size_t)SEG_INTEG_W * (size_t)SEG_INTEG_W * sizeof(int32_t));
    g_seg_bfs_q   = (uint16_t *)ps_malloc((size_t)SEG_PIXELS * sizeof(uint16_t));
    Serial.printf("[Hệ thống] Bộ đệm Hybrid Vision 160x160 PSRAM: %s (~226 KB)\n",
                  (g_ai_gray160 && g_seg_work1 && g_seg_diff160 && g_seg_integ && g_seg_bfs_q) ? "OK" : "FALLBACK FOMO");
    Serial.printf("[Hệ thống] Đã cấp phát 3 bộ đệm %dx%d + 1 bộ đệm AI %dx%d trong PSRAM (%.0f KB) | Còn trống PSRAM: %.2f MB\n",
                  CAM_W, CAM_H, AI_INPUT_W, AI_INPUT_H,
                  (3.0f * CAM_RGB565_SIZE + AI_RGB565_SIZE) / 1024.0f,
                  ESP.getFreePsram() / (1024.0f * 1024.0f));

    initLCD();
    connectWiFi();

    if (!initCamera())
    {
        Serial.println("[Camera] Khởi tạo Camera THẤT BẠI!");
        while (1)
            delay(1000);
    }
    Serial.printf("[Camera] Khởi tạo Camera THÀNH CÔNG (OV2640 HVGA 480x320 -> Center-Crop %dx%d RGB565 cho Web & AI %dx%d %s)\n",
                  CAM_W, CAM_H, AI_INPUT_W, AI_INPUT_H, AI_COLOR_MODE);
    Serial.printf("[Bộ nhớ] Sau khởi tạo Camera: Free PSRAM = %u KB | Free DRAM nội = %u KB\n",
                  (unsigned int)(ESP.getFreePsram() / 1024),
                  (unsigned int)(heap_caps_get_free_size(MALLOC_CAP_INTERNAL) / 1024));

    xFrameMutex = xSemaphoreCreateMutex();
    xFrameReadySem = xSemaphoreCreateBinary();

    xAiMutex = xSemaphoreCreateMutex();
    xAiTriggerSem = xSemaphoreCreateBinary();

    if (!xFrameMutex || !xFrameReadySem || !xAiMutex || !xAiTriggerSem)
    {
        Serial.println("[Hệ thống] LỖI FATAL: Không thể khởi tạo Semaphore / Mutex!");
        while (1) delay(1000);
    }

    // Khởi tạo DRAM Scratchpad & Dual-Core Work-Stealing TRƯỚC khi tạo AI Worker Task
    esp_nn_dualcore_init();

    // 1. Core 1 (ĐỘC QUYỀN 100%) - AI Worker Task: Suy luận FOMO với ESP-NN S3 SIMD + Dual-Core (< 500ms)
    // Cô lập hoàn toàn khỏi Camera/WiFi trên Core 0 giúp tránh xóa Cache L1 32KB và tối đa tốc độ suy luận
    xTaskCreatePinnedToCore(
        ai_worker_task,
        "AI_Worker_Task",
        1024 * 16,
        NULL,
        2,
        NULL,
        1);

    // 2. Core 0 - Camera Stream Task: Thu khung hình 480x320, cắt 320x320, vẽ khung & hoán đổi 0-copy (Ưu tiên: 3)
    xTaskCreatePinnedToCore(
        camera_stream_task,
        "Cam_Stream_Task",
        1024 * 8,
        NULL,
        3,
        &g_cam_task_handle,
        0);

    // 3. Core 0 - TCP Stream Task: Nén JPEG 320x320 và truyền mạng socket TCP (Ưu tiên: 2, Stack 12KB an toàn)
    xTaskCreatePinnedToCore(
        tcp_stream_task,
        "TCP_Stream_Task",
        1024 * 12,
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
