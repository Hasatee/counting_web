#pragma once

// ==============================================================================
// CẤU HÌNH THÔNG TIN MẠNG WI-FI VÀ MÁY CHỦ CHO ESP32-S3
// ==============================================================================

// Tự động nạp thông tin đăng nhập từ wifi_credentials.h cục bộ (được gitignore)
#if __has_include("wifi_credentials.h")
#include "wifi_credentials.h"
#endif

// Giá trị placeholder an toàn (không chứa thông tin đăng nhập nhạy cảm thật)
#ifndef WIFI_SSID1
#define WIFI_SSID1 "YOUR_PRIMARY_WIFI"
#endif

#ifndef WIFI_PASS1
#define WIFI_PASS1 "YOUR_WIFI_PASSWORD"
#endif

#ifndef WIFI_SSID2
#define WIFI_SSID2 "YOUR_SECONDARY_WIFI"
#endif

#ifndef WIFI_PASS2
#define WIFI_PASS2 "YOUR_BACKUP_PASSWORD"
#endif

// Địa chỉ IP Server fallback khi không tìm thấy qua DHCP Gateway hoặc UDP Discovery
#ifndef DEFAULT_SERVER_HOST
#define DEFAULT_SERVER_HOST "192.168.137.1"
#endif

#ifndef SERVER_STREAM_PORT
#define SERVER_STREAM_PORT 5001
#endif

// Token xác thực kết nối TCP Stream (chống thiết bị lạ giả mạo stream trong LAN)
// Khóa Pre-Shared Key (PSK) mặc định đảm bảo hệ thống hoạt động ngay trong mạng thử nghiệm (zero-config).
// Trong môi trường LAN dùng chung hoặc triển khai thực tế, hãy định nghĩa khóa riêng trong src/wifi_credentials.h:
//   #define TCP_STREAM_TOKEN "khoa_bi_mat_cua_ban"
// và cấu hình cùng chuỗi đó cho biến môi trường TCP_STREAM_TOKEN trên server.
#ifndef TCP_STREAM_TOKEN
#define TCP_STREAM_TOKEN "ESP32_AI_STREAM_PSK_DEFAULT_2026"
#endif
