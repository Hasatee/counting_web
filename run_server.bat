@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ========================================================
echo  KHOI DONG SERVER AI SCREW & NUT COUNTER
echo  Web Dashboard: http://127.0.0.1:5000/
echo  TCP Stream Port: 5001 | UDP Auto-Discovery: 5002
echo ========================================================

:: Mặc định máy chủ khởi chạy an toàn trên localhost 127.0.0.1 (ALLOW_INSECURE_DEFAULT_PSK=0).
:: Để mở kết nối cho thiết bị phần cứng ESP32 qua mạng LAN:
::   Thiết lập biến môi trường trước khi chạy hoặc bỏ ghi chú (xóa dấu '::') ở các dòng dưới:
:: set TCP_BIND_HOST=0.0.0.0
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
