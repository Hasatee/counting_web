@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ========================================================================
echo  DONG BO DU LIEU & CAP NHAT WEB LEN CLOUDFLARE
echo  URL: https://mo-hinh-dem-va-phan-loai.xuongsuper2004.workers.dev
echo ========================================================================
echo.

if exist "D:\python\python.exe" (
    "D:\python\python.exe" sync_web_data.py
) else (
    python sync_web_data.py
)
if errorlevel 1 (
    echo [LOI] Dong bo du lieu sync_web_data.py that bai!
    pause
    exit /b 1
)

set "PATH=C:\Program Files\nodejs;%APPDATA%\npm;%PATH%"
call cf deploy ./web
if errorlevel 1 (
    echo [LOI] Trien khai Cloudflare (cf deploy ./web) that bai!
    pause
    exit /b 1
)
echo.
echo Hoan tat! Mo https://mo-hinh-dem-va-phan-loai.xuongsuper2004.workers.dev
pause
