# CinemaCore H3 Unified — Standalone Local Film Studio Launcher (127.0.0.1:8197)
$ErrorActionPreference = 'SilentlyContinue'

$ROOT = Split-Path -Parent $PSScriptRoot
$APP  = Join-Path $ROOT "web_h3\studio_h3_server.py"
$env:PYTHONDONTWRITEBYTECODE = "1"

$PY = Join-Path $ROOT "env-h3-py312\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $PY)) { $PY = Join-Path $ROOT ".venv\Scripts\python.exe" }
if (-not (Test-Path -LiteralPath $PY)) {
    $found = Get-Command python -ErrorAction SilentlyContinue
    if ($found) { $PY = $found.Source }
}
if (-not $PY -or -not (Test-Path -LiteralPath $PY)) {
    Write-Host "[ERROR] Python 3.12 runtime not found. Run setup_and_launch.bat or create .venv first." -ForegroundColor Red
    exit 1
}

$PORT = if ($env:CINEMACORE_H3_STUDIO_PORT) { [int]$env:CINEMACORE_H3_STUDIO_PORT } else { 8197 }
$URL  = "http://127.0.0.1:$PORT/"

function Get-H3Status([string]$u) {
    try { return Invoke-RestMethod -Uri "${u}api/status" -TimeoutSec 2 } catch { return $null }
}

$st = Get-H3Status $URL
if (-not ($st -and $st.ok)) {
    $tmpDir = Join-Path $ROOT "tmp"
    New-Item -ItemType Directory -Force -Path $tmpDir | Out-Null
    $logOut = Join-Path $tmpDir "studio_h3_stdout.log"
    $logErr = Join-Path $tmpDir "studio_h3_stderr.log"
    Start-Process -FilePath $PY -WorkingDirectory $ROOT -WindowStyle Hidden `
        -ArgumentList @("-B", "-u", $APP) `
        -RedirectStandardOutput $logOut -RedirectStandardError $logErr

    $ready = $false
    for ($i = 0; $i -lt 35; $i++) {
        $st2 = Get-H3Status $URL
        if ($st2 -and $st2.ok) { $ready = $true; break }
        Start-Sleep -Milliseconds 300
    }
    if (-not $ready) {
        Write-Host "[ERROR] CinemaCore H3 Studio failed to start on port $PORT. Check $logErr" -ForegroundColor Red
        if (Test-Path -LiteralPath $logErr) { Get-Content $logErr -Tail 30 }
        exit 1
    }
}

$candidates = @(
    (Join-Path ${env:ProgramFiles(x86)} 'Microsoft\Edge\Application\msedge.exe'),
    (Join-Path ${env:ProgramFiles}      'Microsoft\Edge\Application\msedge.exe'),
    (Join-Path ${env:ProgramFiles}      'Google\Chrome\Application\chrome.exe'),
    (Join-Path ${env:LOCALAPPDATA}      'Google\Chrome\Application\chrome.exe')
)
$opened = $false
foreach ($exe in $candidates) {
    if ($exe -and (Test-Path -LiteralPath $exe)) {
        Start-Process -FilePath $exe -ArgumentList @("--app=$URL", "--window-size=1440,890", "--window-position=90,45")
        $opened = $true
        break
    }
}
if (-not $opened) { Start-Process $URL }
exit 0
