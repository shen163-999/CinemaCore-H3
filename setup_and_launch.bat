@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set "PYTHONDONTWRITEBYTECODE=1"

echo ====================================================================
echo  CinemaCore H3 Unified — One-Click Setup and Launch (Port 8197)
echo ====================================================================
echo.

where python >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Python 3.10-3.12 not found on PATH.
    pause
    exit /b 1
)

python -B tools\auto_setup.py %*
if errorlevel 1 (
    echo [ERROR] Setup failed. See log above.
    pause
    exit /b 1
)

echo %* | findstr /i "--dry-run" >nul
if not errorlevel 1 exit /b 0

echo.
echo Starting CinemaCore H3 Unified Web Studio...
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0web_h3\launch_h3_studio.ps1"
endlocal
