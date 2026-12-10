@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ========================================================================
echo  CLOUDFLARE TUNNEL - KET NOI TRUC TIEP CAMERA ESP32-S3 LEN INTERNET
echo  Origin cuc bo: http://127.0.0.1:5000
echo ========================================================================
echo.
echo [Luu y bao mat] Khuyen nghi dat SERVER_AUTH_TOKEN truoc khi chia se cong khai!
echo.

set "CF_BIN=C:\Program Files (x86)\cloudflared\cloudflared.exe"
if not exist "%CF_BIN%" (
    set "CF_BIN=cloudflared"
)

:: Neu da cau hinh tunnel dinh danh + ten mien rieng tren Cloudflare, dat bien CLOUDFLARE_TUNNEL_NAME
if not "%CLOUDFLARE_TUNNEL_NAME%"=="" (
    echo [Cloudflare] Khoi chay Named Tunnel: %CLOUDFLARE_TUNNEL_NAME%
    "%CF_BIN%" tunnel run "%CLOUDFLARE_TUNNEL_NAME%"
) else (
    echo [Cloudflare] Khoi chay Quick Tunnel -> sao chep URL https://*.trycloudflare.com
    echo              roi dan vao o "Lien ket truc tiep Camera ESP32-S3" tren trang Cloudflare Pages!
    echo.
    "%CF_BIN%" tunnel --url http://127.0.0.1:5000
)
pause
