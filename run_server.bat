@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ========================================================
echo  KHOI DONG SERVER AI SCREW & NUT COUNTER
echo  Web Dashboard: http://127.0.0.1:5000/
echo  TCP Stream Port: 5001 | UDP Auto-Discovery: 5002
echo ========================================================

:: Mở cổng TCP 5001 trên mạng LAN/Hotspot cho ESP32-S3 (dùng khóa mặc định trong mạng thử nghiệm).
:: Web Dashboard vẫn giữ cục bộ tại http://127.0.0.1:5000/ (không yêu cầu đăng nhập token).
set TCP_BIND_HOST=0.0.0.0
set ALLOW_INSECURE_DEFAULT_PSK=1

:: Để tăng bảo mật khi dùng trên mạng LAN chung (Cách 2):
::   Đổi ALLOW_INSECURE_DEFAULT_PSK=0 và đặt cùng TCP_STREAM_TOKEN với src/wifi_credentials.h
:: set ALLOW_INSECURE_DEFAULT_PSK=0
:: set TCP_STREAM_TOKEN=KhoaThietBiBiMat_456
:: set SERVER_BIND_HOST=0.0.0.0
:: set SERVER_AUTH_TOKEN=MatKhauWebCuaBan_123

start "" http://127.0.0.1:5000/
if exist "D:\python\python.exe" (
    "D:\python\python.exe" server.py
) else (
    python server.py
)
pause
