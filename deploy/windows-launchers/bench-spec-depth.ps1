# Controlled A/B of num-speculative-tokens, one variable at a time.
#
# Everything else is held fixed: same prompt, same size, same generation length,
# same temperature, cold cache each run (unique prefix). Only the draft depth
# changes, and it is changed in the YAML and the server restarted, because
# Radiance takes no settings on the command line.
#
# Reports decode and prefill per depth, plus the draft acceptance, so a depth
# that is slower can be explained (low acceptance = wasted draft work).
#
# Usage: powershell -File bench-spec-depth.ps1 -Depths 0,1,2,3 -Runs 2

param(
    [string]$Base   = 'http://127.0.0.1:8099',
    [string]$Cfg    = 'D:\software\radiance-qwen4\qwen4-unc.radiance.yaml',
    [string]$Starter = 'D:\software\radiance-qwen4\start-radiance-qwen4.bat',
    # Taken as a string and split here: `-Depths 0,1,2,3` on the command line binds to
    # [int[]] as the single integer 123, which is how a run once wrote
    # "num-speculative-tokens: 123" into the YAML and the engine refused to start.
    [string]$Depths = '0,1,2,3',
    [int]$Runs      = 2,
    [int]$PromptTokens = 16000,
    [int]$GenTokens = 256
)

$depthList = @($Depths -split '[,;\s]+' | Where-Object { $_ -ne '' } | ForEach-Object { [int]$_ })
if ($depthList.Count -eq 0) { throw "no depths parsed from '$Depths'" }

$ErrorActionPreference = 'Stop'
$utf8 = New-Object System.Text.UTF8Encoding $false

function Invoke-Json($uri, $obj, $timeoutSec) {
    $bytes = $utf8.GetBytes(($obj | ConvertTo-Json -Compress -Depth 10))
    $r = Invoke-WebRequest -Uri $uri -Method Post -Body $bytes `
        -ContentType 'application/json; charset=utf-8' -UseBasicParsing -TimeoutSec $timeoutSec
    return $r.Content | ConvertFrom-Json
}

function Set-Depth([int]$depth) {
    $text = [System.IO.File]::ReadAllText($Cfg, $utf8)
    # Match on the key, not on the whole text: when the value is already $depth the
    # replacement is a no-op and comparing before/after would look like a failure.
    if ($text -notmatch '(?m)^\s*num-speculative-tokens:\s*\d+') {
        throw "no num-speculative-tokens line in $Cfg"
    }
    $new = [regex]::Replace($text, '(?m)^(\s*)num-speculative-tokens:\s*\d+', "`${1}num-speculative-tokens: $depth")
    [System.IO.File]::WriteAllText($Cfg, $new, $utf8)
}

function Restart-Server {
    Get-Process -Name radiance -ErrorAction SilentlyContinue | Stop-Process -Force
    Start-Sleep -Seconds 8
    $out = "$env:TEMP\_depth_restart.txt"
    cmd /c "`"$Starter`" detach > `"$out`" 2>&1"
    if ($LASTEXITCODE -ne 0) {
        Write-Host "  [warn] starter returned $LASTEXITCODE"
        Get-Content $out -Tail 10 -ErrorAction SilentlyContinue | ForEach-Object { Write-Host "    $_" }
    }

    # Poll for the API rather than assuming it is up: the starter already waits, but a
    # load can still be finishing, and a bare Invoke-WebRequest here would throw and
    # abandon the whole sweep. Bounded, so a server that never comes up fails this depth
    # instead of hanging the run.
    $deadline = (Get-Date).AddSeconds(90)
    while ((Get-Date) -lt $deadline) {
        try {
            $null = Invoke-WebRequest -Uri "$Base/v1/models" -UseBasicParsing -TimeoutSec 5
            break
        } catch {
            Start-Sleep -Seconds 3
        }
    }
    try {
        $d = (Invoke-WebRequest -Uri "$Base/diagnostics" -UseBasicParsing -TimeoutSec 20).Content | ConvertFrom-Json
    } catch {
        Write-Host "  [error] the server did not come back for depth $depth; skipping it"
        return $null
    }
    $opt = $d.configuration | Where-Object { $_.option -eq '--num-speculative-tokens' }
    return $opt.value
}

function New-Prompt([int]$target, [string]$tag) {
    $filler = 'The quick brown fox jumps over the lazy dog and keeps running through the forest. '
    $lines = [math]::Max(1, [int]($target / 14))
    $text = "[$tag] " + ($filler * $lines)
    $n = (Invoke-Json "$Base/tokenize" @{ model = 'qwen4-unc'; prompt = $text } 180).tokens.Count
    while ($n -gt $target -and $lines -gt 1) {
        $lines = [int]($lines * 0.95)
        $text = "[$tag] " + ($filler * $lines)
        $n = (Invoke-Json "$Base/tokenize" @{ model = 'qwen4-unc'; prompt = $text } 180).tokens.Count
    }
    return @{ Text = $text; Tokens = $n }
}

function Get-Median($values) {
    $s = @($values | Sort-Object)
    if ($s.Count -eq 0) { return 0 }
    if ($s.Count % 2 -eq 1) { return $s[[int](($s.Count - 1) / 2)] }
    return ($s[$s.Count / 2 - 1] + $s[$s.Count / 2]) / 2
}

Write-Host ''
Write-Host "Controlled A/B: num-speculative-tokens, prompt ~$PromptTokens tokens, gen $GenTokens, $Runs runs each"
Write-Host ''

$rows = @()

foreach ($depth in $depthList) {
    Write-Host ("=== depth {0}" -f $depth)
    Set-Depth $depth
    $reported = Restart-Server
    if ($null -eq $reported) { continue }
    Write-Host ("  server reports num-speculative-tokens = {0}" -f $reported)

    $decode = @(); $prefill = @(); $acc = @(); $drafted = @()

    for ($run = 1; $run -le $Runs; $run++) {
        $tag = "d$depth-r$run-" + [guid]::NewGuid().ToString('N').Substring(0, 6)
        $p = New-Prompt $PromptTokens $tag
        $body = @{
            model            = 'qwen4-unc'
            prompt           = $p.Text
            max_tokens       = $GenTokens
            temperature      = 0
            ignore_eos       = $true
            reasoning_effort = 'none'
        }
        $t = (Invoke-Json "$Base/v1/completions" $body 1800).timings
        $decode  += [double]$t.predicted_per_second
        $prefill += [double]$t.prompt_per_second
        if ($t.draft_n -gt 0) {
            $acc += [double]($t.draft_n_accepted / $t.draft_n)
            $drafted += [int]$t.draft_n
        }
        Write-Host ("  run {0}: {1,6:N0} tok | decode {2,6:N1} tok/s | draft {3} accepted {4} | cache {5}" -f `
            $run, $t.prompt_n, $t.predicted_per_second, $t.draft_n, $t.draft_n_accepted, $t.cache_n)
    }

    $rows += [pscustomobject]@{
        Depth   = $depth
        Reported = $reported
        Decode  = [math]::Round((Get-Median $decode), 1)
        Prefill = [math]::Round((Get-Median $prefill), 0)
        Accept  = if ($acc.Count) { [math]::Round((Get-Median $acc) * 100, 0) } else { $null }
        DraftN  = if ($drafted.Count) { [int](Get-Median $drafted) } else { 0 }
    }
}

Write-Host ''
Write-Host '================================================================'
$rows | Format-Table -AutoSize

Write-Host 'Markdown:'
Write-Host ''
Write-Host '| num-speculative-tokens | decode tok/s | prefill tok/s | draft accepted | drafted |'
Write-Host '|---:|---:|---:|---:|---:|'
foreach ($r in $rows) {
    $a = if ($null -ne $r.Accept) { "$($r.Accept)%" } else { 'n/a (spec off)' }
    Write-Host ("| {0} | {1:N1} | {2:N0} | {3} | {4} |" -f $r.Depth, $r.Decode, $r.Prefill, $a, $r.DraftN)
}
Write-Host ''
Write-Host "Restore your working depth afterwards: edit $Cfg and restart."
