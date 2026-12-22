<#
.SYNOPSIS
    CinemaCore H3 — Reversible "Quiet High-GPU" Windows Power Plan Setup (`CinemaCore-QuietGPU`).
.DESCRIPTION
    Solves laptop fan roar during AI video generation:
      - NEVER modifies your existing "办公" / "平衡" / "游戏" / "高性能" plans.
      - Clones a separate plan named `CinemaCore-QuietGPU` from High Performance (`a9932169-...`)
        (or Balanced fallback) so the RTX 5070 Ti Laptop GPU can run at ~95-115W instead of 65W Office cap,
        while DISABLING CPU Turbo Boost (`PERFBOOSTMODE = 0`) and capping CPU max state to 85%
        so the i7-14650HX stays ~60°C and stops triggering 5500 RPM jet-engine fans!
      - Also disables PCIe Link State Power Management (ASPM = 0) for full NVMe -> GPU DMA bandwidth.
.PARAMETER Mode
    Setup   : Create/configure `CinemaCore-QuietGPU` without changing active plan (default).
    Apply   : Activate `CinemaCore-QuietGPU` (records prior active GUID for clean restore).
    Restore : Restore prior active plan (defaults to original 办公 GUID).
    Status  : Show current active power plan and whether `CinemaCore-QuietGPU` exists.
#>
param(
    [ValidateSet("Setup", "Apply", "Restore", "Status")]
    [string]$Mode = "Setup"
)

$ErrorActionPreference = "Stop"
$PlanName = "CinemaCore-QuietGPU"
$OfficeGuid = "5da85d85-eb0c-4710-a805-6da8bbcf1f02"
$HighPerfGuid = "a9932169-f1fb-4dff-9034-fe1c4ca1886e"
$BalancedGuid = "381b4222-f694-41f0-9685-ff5bb260df2e"
$StateFile = Join-Path (Split-Path -Parent $PSScriptRoot) "tmp\power_plan_state.json"

function Get-ActiveGuid {
    $line = (powercfg /getactivescheme) -join " "
    if ($line -match "([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})") {
        return $Matches[1].ToLower()
    }
    return ""
}

function Find-PlanGuid([string]$Name) {
    $lines = powercfg /list
    foreach ($l in $lines) {
        if ($l -match "\($([regex]::Escape($Name))\)" -and $l -match "([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})") {
            return $Matches[1].ToLower()
        }
    }
    return ""
}

function Ensure-QuietGpuPlan {
    $guid = Find-PlanGuid $PlanName
    if (-not $guid) {
        $all = (powercfg /list) -join "`n"
        $base = if ($all -match $HighPerfGuid) { $HighPerfGuid } else { $BalancedGuid }
        $dup = (powercfg /duplicatescheme $base) -join " "
        if ($dup -match "([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})") {
            $guid = $Matches[1].ToLower()
        } else {
            throw "Failed to duplicate power scheme from $base : $dup"
        }
        powercfg /changename $guid $PlanName "CinemaCore H3 Quiet High-GPU (CPU Turbo OFF, PCIe Full BW)" | Out-Null
    }
    # Disable CPU Turbo Boost (kills 95C CPU spikes -> silences laptop fans!)
    powercfg /setacvalueindex $guid SUB_PROCESSOR be337238-0d82-4146-a960-4f3749d470c7 0 | Out-Null
    powercfg /setdcvalueindex $guid SUB_PROCESSOR be337238-0d82-4146-a960-4f3749d470c7 0 | Out-Null
    # Cap CPU max processor state to 85% on AC (plenty for NVMe/Python feeder, zero heat spikes)
    powercfg /setacvalueindex $guid SUB_PROCESSOR PROCTHROTTLEMAX 85 | Out-Null
    # Disable PCIe Link State Power Management (full PCIe DMA throughput for cold block streaming)
    powercfg /setacvalueindex $guid SUB_PCIEXPRESS ASPM 0 | Out-Null
    return $guid
}

if ($Mode -eq "Status") {
    Write-Output "ACTIVE: $((powercfg /getactivescheme) -join ' ')"
    $q = Find-PlanGuid $PlanName
    Write-Output "QUIET_GPU_GUID: $(if ($q) { $q } else { 'NOT_CREATED' })"
    exit 0
}

if ($Mode -eq "Setup") {
    $q = Ensure-QuietGpuPlan
    Write-Output "SETUP_OK | $PlanName GUID=$q | ACTIVE_UNCHANGED=$((powercfg /getactivescheme) -join ' ')"
    exit 0
}

if ($Mode -eq "Apply") {
    $prev = Get-ActiveGuid
    $q = Ensure-QuietGpuPlan
    $dir = Split-Path -Parent $StateFile
    if (-not (Test-Path $dir)) { New-Item -ItemType Directory -Force -Path $dir | Out-Null }
    if ($prev -and ($prev -ne $q)) {
        @{ previous_guid = $prev; quiet_gpu_guid = $q; applied_at = (Get-Date).ToString("o") } |
            ConvertTo-Json | Set-Content -Path $StateFile -Encoding UTF8
    }
    powercfg /setactive $q | Out-Null
    Write-Output "APPLIED_OK | ACTIVE=$((powercfg /getactivescheme) -join ' ')"
    exit 0
}

if ($Mode -eq "Restore") {
    $target = $OfficeGuid
    if (Test-Path $StateFile) {
        try {
            $st = Get-Content -Path $StateFile -Raw | ConvertFrom-Json
            if ($st.previous_guid) { $target = [string]$st.previous_guid }
        } catch {}
    }
    powercfg /setactive $target | Out-Null
    Write-Output "RESTORED_OK | ACTIVE=$((powercfg /getactivescheme) -join ' ')"
    exit 0
}
