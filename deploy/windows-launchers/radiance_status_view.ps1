# radiance_status_view.ps1 -- inspect the Radiance server. Read-only.
#
# Two output shapes:
#   default   the full block, for a one-off look
#   -OneLine  one row per call, for a viewer that appends line after line
#
# Nothing here signals the engine; Ctrl+C on the caller cannot stop it.
param(
    [string]$PidFile = '',
    [string]$LogFile = '',
    [int]$Interval = 2,
    [switch]$OneLine
)
$ErrorActionPreference = 'SilentlyContinue'

# The engine's PID: the pid file the start script writes, else any radiance.
$serverPid = $null
if ($PidFile -and (Test-Path -LiteralPath $PidFile)) {
    $t = (Get-Content -LiteralPath $PidFile -First 1).Trim()
    if ($t -match '^\d+$') { $serverPid = [int]$t }
}
# Get-Process has no -First, and the foreground start writes no pid file, so the
# fallback must be a pipe. Written this way it also works when several engines run.
$p = if ($serverPid) { Get-Process -Id $serverPid } else { Get-Process -Name radiance | Select-Object -First 1 }

# The API view: state, context, VRAM, capabilities.
$api = $null
$apiPort = 0
foreach ($pt in 8099, 8080) {
    try {
        $api = ((Invoke-WebRequest -Uri ('http://127.0.0.1:' + $pt + '/v1/models') -UseBasicParsing -TimeoutSec 4).Content | ConvertFrom-Json).data[0]
        $apiPort = $pt
        break
    } catch { }
}

if ($OneLine) {
    $now = Get-Date -Format 'HH:mm:ss'
    if (-not $p) { Write-Host ("{0}   engine NOT RUNNING" -f $now); return }
    $up = (Get-Date) - $p.StartTime
    $upS = '{0}h{1:00}m{2:00}s' -f [int]$up.TotalHours, $up.Minutes, $up.Seconds
    $mem = '{0:N2}G' -f ($p.WorkingSet64 / 1GB)
    if ($api) {
        Write-Host ("{0}  pid {1,-7} up {2,-10} wrk {3,6}  {4,-9} ctx {5,6}  vram {6,5:N2}G" -f `
            $now, $p.Id, $upS, $mem, $api.state, $api.max_model_len, ($api.vram_bytes_per_card/1GB))
    } else {
        Write-Host ("{0}  pid {1,-7} up {2,-10} wrk {3,6}  API not answering" -f $now, $p.Id, $upS, $mem)
    }
    return
}

Write-Host ''
Write-Host '============================================================================'
Write-Host (' Radiance + Qwen4-35B-A3B Uncensored IQ4R-V4    ' + (Get-Date -Format 'HH:mm:ss'))
Write-Host '============================================================================'

if (-not $p) {
    Write-Host '  process : NOT RUNNING'
    Write-Host ''
    Write-Host '  Start with: start-radiance-qwen4.bat'
    return
}

$up = (Get-Date) - $p.StartTime
Write-Host ('  process : running, PID ' + $p.Id)
Write-Host ('  uptime  : {0:N0}h {1:N0}m {2:N0}s    CPU {3:N0} s' -f $up.TotalHours, $up.Minutes, $up.Seconds, $p.CPU)
Write-Host ('  memory  : working {0:N2} GiB, private {1:N2} GiB' -f ($p.WorkingSet64/1GB), ($p.PrivateMemorySize64/1GB))

$cc = Get-Counter '\GPU Adapter Memory(*)\Dedicated Usage'
$top = $cc.CounterSamples | Sort-Object CookedValue -Descending | Select-Object -First 1
if ($top) { Write-Host ('  VRAM    : {0:N2} GiB dedicated (card counter)' -f ($top.CookedValue/1GB)) }

Write-Host ''
Write-Host '  API:'
if ($api) {
    Write-Host ('    http://127.0.0.1:' + $apiPort + '/v1  OK')
    Write-Host ('      model   : ' + $api.id)
    Write-Host ('      state   : ' + $api.state + '    context ' + $api.max_model_len + ' tokens')
    Write-Host ('      VRAM    : {0:N2} GiB    loaded {1:N1} s' -f ($api.vram_bytes_per_card/1GB), $api.load_seconds)
    Write-Host ('      caps    : image ' + $api.capabilities.image + ', video ' + $api.capabilities.video + ', tools ' + $api.capabilities.tools + ', reasoning ' + $api.capabilities.reasoning)
} else {
    Write-Host '    not answering on 8099 or 8080 (still loading?)'
}

if ($LogFile -and (Test-Path -LiteralPath $LogFile)) {
    Write-Host ''
    Write-Host ('  Log: ' + $LogFile)
    Get-Content -LiteralPath $LogFile -Tail 3 | ForEach-Object { Write-Host ('     ' + $_) }
}

Write-Host ''
Write-Host '  Stop engine : stop-radiance-qwen4.bat'
