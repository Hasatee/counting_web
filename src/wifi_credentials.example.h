#pragma once
// ==============================================================================
// TEMPLATE MẪU CẤU HÌNH WI-FI
// Hãy sao chép tệp này thành wifi_credentials.h và điền thông tin mạng thực tế.
// ==============================================================================

#define WIFI_SSID1 "YOUR_PRIMARY_WIFI_SSID"
#define WIFI_PASS1 "YOUR_PRIMARY_WIFI_PASSWORD"

#define WIFI_SSID2 "YOUR_SECONDARY_WIFI_SSID"
#define WIFI_PASS2 "YOUR_SECONDARY_WIFI_PASSWORD"

// (Tùy chọn) Địa chỉ IP cố định của Server fallback khi router bật AP Isolation chặn UDP Broadcast
// #define DEFAULT_SERVER_HOST "192.168.1.100"

// (Tùy chọn) Khóa bí mật Pre-Shared Key (PSK) xác thực luồng TCP Stream với Máy chủ
// Khớp với biến môi trường TCP_STREAM_TOKEN trên máy chủ (độc lập hoàn toàn với token Web SERVER_AUTH_TOKEN)
// #define TCP_STREAM_TOKEN "YOUR_TCP_SECRET_TOKEN"
