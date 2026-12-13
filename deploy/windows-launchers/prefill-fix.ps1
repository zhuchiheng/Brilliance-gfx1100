# Prefill-fix A/B, all at ~250K prompt, same content builder, fresh nonce per call.
# Hypotheses from the kvstage trace: staging is O(n^2) in chunk count x ctx, the
# USB4 v1 link caps it, and PAL_DISABLE_SDMA=1 (Windows default) puts copies on
# the compute path.
#
# Phases (each = engine start -> one 250K call -> kill):
#   P0  production defaults                  (fresh same-method baseline)
#   P1  + BRILLIANCE_SDMA=1                  (SDMA copy engines back on)
#   P2  + max-num-batched-tokens 4096 (config copy; kv-host-tokens raised to 413696)
#   P3  = P1 + P2 together
#
# Reads TTFT + prompt_per_second + total staged bytes from the trace log.

$ErrorActionPreference = 'Stop'
$utf8 = New-Object System.Text.UTF8Encoding $false
$Dir = 'D:\software\radiance-qwen4'
$Cfg = Join-Path $Dir 'qwen4-unc.radiance.yaml'
$Engine = 'D:\software\_brilliance_probe\build-win\hip\bin\radiance.exe'
$Base = 'http://127.0.0.1:8099'
$Log  = Join-Path $Dir 'prefill-fix.log'

function Log($m) { if (-not $m) { $m = ' ' }; $l = ('{0}  {1}' -f (Get-Date -Format 'HH:mm:ss'), $m); Write-Output $l; Add-Content $Log $l -Encoding ASCII }
function Invoke-Json($uri, $obj, $to) {
    $bytes = $utf8.GetBytes(($obj | ConvertTo-Json -Compress -Depth 10))
    (Invoke-WebRequest -Uri $uri -Method Post -Body $bytes -ContentType 'application/json; charset=utf-8' -UseBasicParsing -TimeoutSec $to).Content | ConvertFrom-Json
}

Set-Content $Log "=== prefill-fix start $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" -Encoding ASCII

cmd /c "$Dir\stop-radiance-qwen4.bat > $env:TEMP\pf_stop.txt 2>&1"
Start-Sleep -Seconds 8

# P2 config copy
$txt = [System.IO.File]::ReadAllText($Cfg, $utf8)
$t2 = [regex]::Replace($txt, '(?m)^(\s*)model:', "`${1}max-num-batched-tokens: 4096`r`n`${1}model:")
$t2 = [regex]::Replace($t2, '(?m)^(\s*)kv-host-tokens:\s*\d+', '${1}kv-host-tokens: 413696')
[System.IO.File]::WriteAllText("$Cfg.b4096", $t2, $utf8)

# 250K haystack, md-first like the trace run
$md = [System.IO.File]::ReadAllText('C:\Users\X\.dsh\profiles\desktop\node_modules\dsh-vibe-math\prompt-corpus-v2\formal-verify-v2.md', $utf8)
$hay0 = $md.Substring(0, [int](250000 * 2.37))
$hay = $hay0.Substring(0, $hay0.LastIndexOf("`n"))

$phases = @(
    @{ N='P0 baseline';       Cfg=$Cfg;      Sdma=$false },
    @{ N='P1 sdma';           Cfg=$Cfg;      Sdma=$true  },
    @{ N='P2 batched4096';    Cfg="$Cfg.b4096"; Sdma=$false },
    @{ N='P3 sdma+batched';   Cfg="$Cfg.b4096"; Sdma=$true  }
)

foreach ($ph in $phases) {
    Log ('--- ' + $ph.N)
    $env:HIP_VISIBLE_DEVICES = '0'
    if ($ph.Sdma) { $env:BRILLIANCE_SDMA = '1'; $env:PAL_DISABLE_SDMA = '' } else { $env:BRILLIANCE_SDMA = ''; $env:PAL_DISABLE_SDMA = '1' }
    $env:RADIANCE_KV_STAGE_TRACE = '1'
    $errf = Join-Path $Dir ("pf-" + $ph.N.Split(' ')[0] + ".err")
    $p = Start-Process -FilePath $Engine -ArgumentList '--config', "`"$($ph.Cfg)`"" -NoNewWindow -PassThru -RedirectStandardError $errf -RedirectStandardOutput "$env:TEMP\pf_out.txt"
    $dead = (Get-Date).AddSeconds(180); $up = $false
    while ((Get-Date) -lt $dead) { try { Invoke-WebRequest "$Base/v1/models" -UseBasicParsing -TimeoutSec 5 | Out-Null; $up = $true; break } catch { Start-Sleep -Seconds 4 } }
    if (-not $up) { Log '  start failed; skipping'; try { Stop-Process -Id $p.Id -Force } catch {}; continue }
    $sw = [Diagnostics.Stopwatch]::StartNew()
    $j = Invoke-Json "$Base/v1/completions" @{ model='qwen4-unc'; prompt="[$([guid]::NewGuid().ToString('N').Substring(0,10))]`n$hay"; max_tokens=8; temperature=0; reasoning_effort='none' } 1800
    $sw.Stop()
    $t = $j.timings
    $staged = 0.0
    foreach ($ln in (Get-Content $errf | Where-Object { $_ -match 'stage pass .* moved ([\d.]+) (MiB|GiB)' })) {
        $staged += [double]$matches[1] * $(if ($matches[2] -eq 'GiB') { 1024 } else { 1 })
    }
    Log ("  TTFT {0:N1}s | prefill {1:N0} tok/s | prompt_n {2:N0} cache {3} | staged {4:N1} GiB | wall {5:N1}s" -f `
        ($t.ttft_ms/1000), $t.prompt_per_second, $t.prompt_n, $t.cache_n, ($staged/1024), $sw.Elapsed.TotalSeconds)
    Stop-Process -Id $p.Id -Force
    Start-Sleep -Seconds 8
}

Remove-Item "$Cfg.b4096" -Force -ErrorAction SilentlyContinue
cmd /c "$Dir\start-radiance-qwen4.bat detach > $env:TEMP\pf_start.txt 2>&1"
Log ("production back: rc=" + $LASTEXITCODE)
Log 'PREFILL-FIX DONE'
