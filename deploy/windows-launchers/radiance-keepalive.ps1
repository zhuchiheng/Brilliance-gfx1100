# Radiance keep-alive: one 1-token completion every run so the card never counts
# as idle, preventing the driver (TheRock#7221, unfixed on 32.0.23033.1002) from
# parking VRAM contents into host RAM after ~1h idle.
#
# Runs silently from the "RadianceKeepAlive" scheduled task every 5 minutes.
# If the service is down it does nothing (it never starts or stops anything).
# Appends one timestamped line to keepalive.log so the ping history is visible
# and the parking workaround can be audited later.

$ErrorActionPreference = 'SilentlyContinue'
$base = 'http://127.0.0.1:8099'
$log  = Join-Path $PSScriptRoot 'keepalive.log'

try {
    $null = Invoke-WebRequest -Uri "$base/v1/models" -UseBasicParsing -TimeoutSec 3
} catch {
    exit 0   # server not up: no-op
}

$utf8 = New-Object System.Text.UTF8Encoding $false
$body = $utf8.GetBytes((@{
    model            = 'qwen4-unc'
    prompt           = 'ping'
    max_tokens       = 1
    temperature      = 0
    reasoning_effort = 'none'
} | ConvertTo-Json -Compress))

$ok = 'ok'
$ms = 0
$sw = [Diagnostics.Stopwatch]::StartNew()
try {
    $null = Invoke-WebRequest -Uri "$base/v1/completions" -Method Post -Body $body `
        -ContentType 'application/json; charset=utf-8' -UseBasicParsing -TimeoutSec 30
    $sw.Stop(); $ms = [int]$sw.Elapsed.TotalMilliseconds
} catch {
    $sw.Stop(); $ok = 'fail'
}

# Trim the log: keep last 500 lines.
if ((Test-Path $log) -and ((Get-Item $log).Length -gt 200KB)) {
    $tail = Get-Content $log -Tail 400
    $tail | Set-Content $log -Encoding ASCII
}
"{0}`t{1}`t{2}ms" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $ok, $ms | Add-Content $log -Encoding ASCII
exit 0
