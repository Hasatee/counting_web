@echo off
chcp 65001 >nul
cd /d "%~dp0"
title Cloudflare Tunnel - ESP32-S3 Live Camera
echo ========================================================================
echo  CLOUDFLARE TUNNEL - KET NOI TRUC TIEP CAMERA ESP32-S3 LEN INTERNET
echo  Origin cuc bo : http://127.0.0.1:5000
echo  Web Cloudflare: https://mo-hinh-dem-va-phan-loai.xuongsuper2004.workers.dev
echo ========================================================================
echo.
echo [Luu y bao mat] Khuyen nghi dat SERVER_AUTH_TOKEN truoc khi chia se cong khai!
echo.

if exist "D:\python\python.exe" (
    "D:\python\python.exe" -u start_cloudflare_live.py %*
) else (
    python -u start_cloudflare_live.py %*
)
pause
