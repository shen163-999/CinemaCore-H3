@echo off
chcp 65001 >nul
setlocal
set "PYTHONDONTWRITEBYTECODE=1"
echo Starting CinemaCore H3 Unified Web Studio (http://127.0.0.1:8197)...
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0web_h3\launch_h3_studio.ps1"
if errorlevel 1 (
    echo [ERROR] Failed to start CinemaCore H3 Web Studio.
    pause
    exit /b 1
)
endlocal
exit /b 0
