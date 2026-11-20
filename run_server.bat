@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ========================================================
echo  KHOI DONG SERVER AI SCREW & NUT COUNTER
echo  Web Dashboard: http://127.0.0.1:5000/
echo  TCP Stream Port: 5001 | UDP Auto-Discovery: 5002
echo ========================================================

:: Tùy chọn mở kết nối cho thiết bị phần cứng ESP32 trong mạng LAN thử nghiệm (lab/demo)
if "%TCP_BIND_HOST%"=="" set TCP_BIND_HOST=0.0.0.0
if "%ALLOW_INSECURE_DEFAULT_PSK%"=="" set ALLOW_INSECURE_DEFAULT_PSK=1

start "" http://127.0.0.1:5000/
if exist "D:\python\python.exe" (
    "D:\python\python.exe" server.py
) else (
    python server.py
)
pause
