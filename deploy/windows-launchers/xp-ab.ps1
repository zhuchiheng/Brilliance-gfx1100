# XP shim A/B regression, back-to-back on the same binary and corpus.
# Phase 1 gate OFF (env unset) -> measure -> phase 2 gate ON (BRILLIANCE_KVPIPE=1) -> measure.
# Sizes: 16K code, 16K prose, 128K prose, 256K mixed-distinct (md+book), unique nonce per call,
# 1 warm + median-of-3, engine timings, decode via ignore_eos 256 tokens. Also counts
# "handed over" lines per phase from the captured stderr, and reads /stats draft acceptance.
# Median via Measure-Object (the earlier queue script's index bug is NOT copied here).

$ErrorActionPreference = 'Stop'
$utf8 = New-Object System.Text.UTF8Encoding $false
$Dir = 'D:\software\radiance-qwen4'
$Cfg = Join-Path $Dir 'qwen4-unc.radiance.yaml'
$Engine = 'D:\software\_brilliance_probe\build-win\hip\bin\radiance.exe'
$Base = 'http://127.0.0.1:8099'
$Log = Join-Path $Dir 'xp-ab.log'

function Log($m) { if (-not $m) { $m = ' ' }; $l = ('{0}  {1}' -f (Get-Date -Format 'HH:mm:ss'), $m); Write-Output $l; Add-Content $Log $l -Encoding ASCII }
function Invoke-Json($uri, $obj, $to) {
    $bytes = $utf8.GetBytes(($obj | ConvertTo-Json -Compress -Depth 10))
    (Invoke-WebRequest -Uri $uri -Method Post -Body $bytes -ContentType 'application/json; charset=utf-8' -UseBasicParsing -TimeoutSec $to).Content | ConvertFrom-Json
}
function Get-Json($uri, $to) { (Invoke-WebRequest -Uri $uri -UseBasicParsing -TimeoutSec $to).Content | ConvertFrom-Json }

Set-Content $Log "=== xp-ab start $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" -Encoding ASCII
try { schtasks /change /tn RadianceKeepAlive /disable 2>&1 | Out-Null } catch {}

# corpus (distinct, same for both phases)
$md = [System.IO.File]::ReadAllText('C:\Users\X\.dsh\profiles\desktop\node_modules\dsh-vibe-math\prompt-corpus-v2\formal-verify-v2.md', $utf8)
$parts = @()
foreach ($f in (Get-ChildItem 'D:\software\_novel_test\lijiacheng\chapters' -Filter '*.txt' | Sort-Object Name)) {
    $parts += [System.IO.File]::ReadAllText($f.FullName, $utf8)
}
$book = $parts -join "`n"
$cpp  = [System.IO.File]::ReadAllText('D:\software\_brilliance_probe\libr3d\r3d_rows.cpp', $utf8)
$cases = @(
    @{ N='code16k';  Text=$cpp;   Tok=16000  },
    @{ N='md16k';    Text=$md;    Tok=16000  },
    @{ N='md128k';   Text=$md;    Tok=128000 },
    @{ N='mix256k';  Text=($md + "`n" + $book); Tok=256000 }
)
# per-case chars-per-token measured once via /tokenize of a mid slice, needs an engine: do lazily in phase-1

function Start-Engine([bool]$gate) {
    if ($gate) { $env:BRILLIANCE_KVPIPE = '1' } else { Remove-Item Env:BRILLIANCE_KVPIPE -ErrorAction SilentlyContinue }
    $env:HIP_VISIBLE_DEVICES = '0'
    $env:RADIANCE_KV_STAGE_TRACE = '1'
    $errf = Join-Path $Dir ("xp-ab-{0}.err" -f $(if ($gate) {'on'} else {'off'}))
    $p = Start-Process -FilePath $Engine -ArgumentList '--config', "`"$Cfg`"" -PassThru -WindowStyle Hidden `
         -RedirectStandardError $errf -RedirectStandardOutput "$env:TEMP\xp-ab.out"
    $dead = (Get-Date).AddSeconds(240); $up = $false
    while ((Get-Date) -lt $dead) { try { Get-Json "$Base/v1/models" 5 | Out-Null; $up = $true; break } catch { Start-Sleep -Seconds 4 } }
    if (-not $up) { throw "engine (gate=$gate) did not come up" }
    return @{ P = $p; Err = $errf }
}

$results = @()
foreach ($gateOn in $false, $true) {
    $tag = if ($gateOn) { 'gate-on' } else { 'gate-off' }
    Log "--- phase $tag"
    Get-Process -Name radiance -ErrorAction SilentlyContinue | Stop-Process -Force
    Start-Sleep -Seconds 10
    $eng = Start-Engine $gateOn
    Log ("  engine up pid={0}  avail={1:N1} GB" -f $eng.P.Id, ((Get-Counter '\Memory\Available MBytes').CounterSamples[0].CookedValue/1024))
    foreach ($c in $cases) {
        if (-not $c.Cpt) {
            $sl = $c.Text.Substring([int]($c.Text.Length*0.3), 20000)
            $n = (Invoke-Json "$Base/tokenize" @{ model='qwen4-unc'; prompt=$sl } 120).tokens.Count
            $c.Cpt = 20000 / [math]::Max(1, $n)
        }
        $body = $c.Text.Substring(0, [math]::Min([int]($c.Tok * $c.Cpt), $c.Text.Length))
        $cut = $body.LastIndexOf("`n"); if ($cut -gt 0) { $body = $body.Substring(0, $cut) }
        $tt = @(); $pf = @(); $dec = @()
        for ($i = 0; $i -le 3; $i++) {
            $nonce = [guid]::NewGuid().ToString('N').Substring(0, 12)
            $j = Invoke-Json "$Base/v1/completions" @{ model='qwen4-unc'; prompt="[$nonce]`n$body"; max_tokens=256; temperature=0; ignore_eos=$true; reasoning_effort='none' } 1800
            $t = $j.timings
            if ($i -gt 0) {
                if ($t.cache_n -ne 0) { Log ("  {0} run{1} INVALID cache={2}" -f $c.N, $i, $t.cache_n); continue }
                $dec += [double]$t.predicted_per_second; $pf += [double]$t.prompt_per_second; $tt += [double]($t.ttft_ms/1000)
            }
        }
        $r = [pscustomobject]@{ Phase=$tag; Case=$c.N; Tok=($t.cache_n + $t.prompt_n); TTFT=[math]::Round((($tt | Measure-Object -Median).Median), 1); PF=[math]::Round((($pf | Measure-Object -Median).Median), 0); DEC=[math]::Round((($dec | Measure-Object -Median).Median), 1) }
        $results += $r
        Log ("  {0,-8} tok={1,7:N0} TTFT={2,6:N1}s prefill={3,6:N0} decode={4,6:N1}" -f $r.Case, $r.Tok, $r.TTFT, $r.PF, $r.DEC)
    }
    $s = Get-Json "$Base/stats" 20
    $pos = ($s.draft_positions | ForEach-Object { [math]::Round($_.rate*100) }) -join '/'
    Log ("  draft positions acc: {0}" -f $pos)
    $ho = (Get-Content $eng.Err | Select-String 'handed over' | Measure-Object).Count
    $fb = (Get-Content $eng.Err | Select-String 'no spare ride|serially' | Measure-Object).Count
    Log ("  trace: handed-over={0} serial-fallback={1}" -f $ho, $fb)
    Stop-Process -Id $eng.P.Id -Force
    Start-Sleep -Seconds 10
}

# restore production (gate off, no trace)
cmd /c "$Dir\start-radiance-qwen4.bat detach > $env:TEMP\xp-ab-start.txt 2>&1"
Log ("production back rc=" + $LASTEXITCODE)
try { schtasks /change /tn RadianceKeepAlive /enable 2>&1 | Out-Null } catch {}
Log '=== SUMMARY'
$results | Format-Table Phase, Case, Tok, TTFT, PF, DEC -AutoSize | Out-String -Width 160 | ForEach-Object { $_ -split "`r?`n" | ForEach-Object { Log $_ } }
Log 'XP-AB DONE'
