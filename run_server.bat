@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ========================================================
echo  KHOI DONG SERVER AI SCREW & NUT COUNTER
echo  Web Dashboard: http://127.0.0.1:5000/
echo  TCP Stream Port: 5001 | UDP Auto-Discovery: 5002
echo ========================================================
start "" http://127.0.0.1:5000/
if exist "D:\python\python.exe" (
    "D:\python\python.exe" server.py
) else (
    python server.py
)
pause
