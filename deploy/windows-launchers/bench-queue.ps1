# One-variable-at-a-time A/B queue for the three untested config changes, run
# against the live local service. Pure ASCII (PS 5.1 ANSI-code-page trap).
#
# Phases (each = config edit -> restart -> verify active -> measure -> restore):
#   0  baseline      : current shipped config (depth 3, adaptive, kv-resident 65536)
#   1  draft-hybrid  : + draft-hybrid on      (official profile ships it, we lacked it)
#   2  kv-resident   : + kv-resident 131072   (ring-vs-window decode effect at 16K prompt)
#   3  checkpoint-f16: + checkpoint-dtype f16 (pinned relief, ~1 GiB back)
#
# Measurement per phase: two haystack styles (C++ source = repetitive/code,
# technical markdown = prose), 16K-token prompt each, unique nonce prefix,
# ignore_eos, 256 generated, one warm call then median of three, engine timings.
# Also records: model VRAM, radiance GPU-shared counter (pinned proxy),
# per-position draft acceptance from /stats.
#
# Log: bench-queue.log next to this script.

$ErrorActionPreference = 'Stop'
$utf8 = New-Object System.Text.UTF8Encoding $false

$Dir     = 'D:\software\radiance-qwen4'
$Cfg     = Join-Path $Dir 'qwen4-unc.radiance.yaml'
$Base    = 'http://127.0.0.1:8099'
$Log     = Join-Path $Dir 'bench-queue.log'
$CodeSrc = 'D:\software\_brilliance_probe\libr3d\r3d_rows.cpp'
$ProseSrc= 'C:\Users\X\.dsh\profiles\desktop\node_modules\dsh-vibe-math\prompt-corpus-v2\formal-verify-v2.txt'
if (-not (Test-Path $ProseSrc)) { $ProseSrc = 'C:\Users\X\.dsh\profiles\desktop\node_modules\dsh-vibe-math\prompt-corpus-v2\formal-verify-v2.md' }

function Log($m) { if (-not $m) { $m = ' ' }; $line = ('{0}  {1}' -f (Get-Date -Format 'HH:mm:ss'), $m); Write-Output $line; Add-Content $Log $line -Encoding ASCII }

function Invoke-Json($uri, $obj, $timeoutSec) {
    $bytes = $utf8.GetBytes(($obj | ConvertTo-Json -Compress -Depth 10))
    $r = Invoke-WebRequest -Uri $uri -Method Post -Body $bytes `
        -ContentType 'application/json; charset=utf-8' -UseBasicParsing -TimeoutSec $timeoutSec
    return $r.Content | ConvertFrom-Json
}
function Get-Json($uri, $timeoutSec) {
    (Invoke-WebRequest -Uri $uri -UseBasicParsing -TimeoutSec $timeoutSec).Content | ConvertFrom-Json
}
function Get-Median($v) {
    $s = @($v | Sort-Object); if (-not $s.Count) { return 0 }
    if ($s.Count % 2) { return $s[($s.Count-1)/2] } else { return ($s[$s.Count/2-1]+$s[$s.Count/2])/2 }
}

function Edit-Yaml {
    param([string]$AddLine = '', [string]$RemovePattern = '', [string]$ReplacePattern = '', [string]$ReplaceWith = '')
    $txt = [System.IO.File]::ReadAllText($Cfg, $utf8)
    if ($RemovePattern) { $txt = [regex]::Replace($txt, "(?m)^\s*$RemovePattern.*\r?\n", '') }
    if ($ReplacePattern) { $txt = [regex]::Replace($txt, "(?m)^(\s*)$ReplacePattern", "`${1}$ReplaceWith") }
    if ($AddLine -and $txt -notmatch [regex]::Escape($AddLine.TrimStart())) {
        $txt = [regex]::Replace($txt, '(?m)^(\s*)(num-speculative-tokens:.*)$', "`${1}$AddLine`r`n`${1}`${2}")
    }
    [System.IO.File]::WriteAllText($Cfg, $txt, $utf8)
}

function Restart-Service {
    cmd /c "$Dir\stop-radiance-qwen4.bat > $env:TEMP\bq_stop.txt 2>&1" | Out-Null
    Start-Sleep -Seconds 8
    cmd /c "$Dir\start-radiance-qwen4.bat detach > $env:TEMP\bq_start.txt 2>&1" | Out-Null
    # poll readiness up to 150 s
    $dead = (Get-Date).AddSeconds(150); $up = $false
    while ((Get-Date) -lt $dead) { try { $null = Get-Json "$Base/v1/models" 5; $up = $true; break } catch { Start-Sleep -Seconds 4 } }
    if (-not $up) { throw 'service did not come up' }
    # memory guard
    $av = (Get-Counter '\Memory\Available MBytes').CounterSamples[0].CookedValue
    if ($av -lt 5120) { throw "memory guard: only $([math]::Round($av/1024,1)) GB available (<5 GB), aborting queue" }
    Start-Sleep -Seconds 3
}

function Measure-Text {
    param([string]$Name, [string]$Text, [int]$TargetTok = 16000)
    # one calibration pass on chars-per-token of this text
    $slice = $Text.Substring(0, [math]::Min(20000, $Text.Length))
    $tok = (Invoke-Json "$Base/tokenize" @{ model='qwen4-unc'; prompt=$slice } 120).tokens.Count
    $cpt = $slice.Length / [math]::Max(1, $tok)
    $need = [int]($TargetTok * $cpt)
    $body0 = "[$([guid]::NewGuid().ToString('N').Substring(0,10))]`n" + $Text.Substring(0, [math]::Min($need, $Text.Length))
    $v = @(); $pv = @()
    for ($i = 0; $i -le 3; $i++) {   # i=0 warm
        $tagged = if ($i -eq 0) { $body0 } else { "[$([guid]::NewGuid().ToString('N').Substring(0,8))]$i`n" + $body0 }
        $t = (Invoke-Json "$Base/v1/completions" @{ model='qwen4-unc'; prompt=$tagged; max_tokens=256; temperature=0; ignore_eos=$true; reasoning_effort='none' } 1200).timings
        if ($i -gt 0) { $v += [double]$t.predicted_per_second; $pv += [double]$t.prompt_per_second }
    }
    return [pscustomobject]@{
        Style = $Name; Tok = $t.prompt_n
        Decode = [math]::Round((Get-Median $v), 1)
        Prefill = [math]::Round((Get-Median $pv), 0)
    }
}

function Read-PinAndVRAM {
    $pid2 = (Get-Process -Name radiance -ErrorAction SilentlyContinue).Id
    $shared = 0
    try {
        $g = Get-Counter "\GPU Process Memory(pid_$pid2*)\Shared Usage" -ErrorAction Stop
        $shared = [math]::Round(($g.CounterSamples | Measure-Object CookedValue -Sum).Sum/1GB, 2)
    } catch {}
    $m = (Get-Json "$Base/v1/models" 10).data[0]
    $s = Get-Json "$Base/stats" 10
    $pos = ($s.draft_positions | ForEach-Object { [math]::Round($_.rate*100) }) -join '/'
    return "VRAM=$([math]::Round($m.vram_bytes_per_card/1GB,2))GiB GPUpin=$shared GiB pos-acc=$pos"
}

# ---- run ---------------------------------------------------------------------
Set-Content $Log "=== bench queue start $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" -Encoding ASCII
try { schtasks /change /tn RadianceKeepAlive /disable 2>&1 | Out-Null } catch {}

$code  = [System.IO.File]::ReadAllText($CodeSrc, $utf8)
$prose = [System.IO.File]::ReadAllText($ProseSrc, $utf8)

$phases = @(
    @{ N='baseline';  Set={ } },
    @{ N='draft-hybrid'; Set={ Edit-Yaml -AddLine '    draft-hybrid: on' } },
    @{ N='kv-131072'; Set={ Edit-Yaml -RemovePattern 'draft-hybrid:' -ReplacePattern 'kv-resident:\s*\d+' -ReplaceWith 'kv-resident: 131072' } },
    @{ N='ck-f16';    Set={ Edit-Yaml -ReplacePattern 'kv-resident:\s*\d+' -ReplaceWith 'kv-resident: 65536'; Edit-Yaml -AddLine '    checkpoint-dtype: f16' } }
)

$results = @()
try {
foreach ($ph in $phases) {
    Log ('--- phase ' + $ph.N)
    & $ph.Set
    Restart-Service
    # confirm the phase switch actually landed in the engine
    $d = Get-Json "$Base/diagnostics" 15
    $watch = @('draft-hybrid','kv-resident','checkpoint-dtype','num-speculative-tokens')
    $vals = ($d.configuration | Where-Object { $watch -contains $_.option.TrimStart('-') } | ForEach-Object { "$($_.option)=$($_.value)" }) -join ' '
    Log ("  engine: " + $vals)
    $mc = Read-PinAndVRAM
    Log ("  " + $mc)
    foreach ($pair in @(@('code',$code), @('prose',$prose))) {
        $r = Measure-Text -Name $pair[0] -Text $pair[1]
        $results += [pscustomobject]@{ Phase = $ph.N; Style = $r.Style; Tok = $r.Tok; Decode = $r.Decode; Prefill = $r.Prefill }
        Log ("  {0,-6} tok={1,6} decode={2,6} prefill={3,6}" -f $r.Style, $r.Tok, $r.Decode, $r.Prefill)
    }
}
} finally {
# restore shipped config exactly (runs even if a phase threw)
$final = [System.IO.File]::ReadAllText($Cfg, $utf8)
$final = [regex]::Replace($final, '(?m)^\s*draft-hybrid:.*\r?\n', '')
$final = [regex]::Replace($final, '(?m)^\s*checkpoint-dtype:.*\r?\n', '')
$final = [regex]::Replace($final, '(?m)^(\s*)kv-resident:\s*\d+', '${1}kv-resident: 65536')
[System.IO.File]::WriteAllText($Cfg, $final, $utf8)
try { Restart-Service; Log 'restored shipped config; service back up' } catch { Log ('restore restart failed: ' + $_.Exception.Message) }
try { schtasks /change /tn RadianceKeepAlive /enable 2>&1 | Out-Null } catch {}

Log '=== SUMMARY ==='
$results | Format-Table | Out-String -Width 200 | ForEach-Object { $_ -split "`r?`n" | ForEach-Object { Log $_ } }
Log 'QUEUE DONE'
}
