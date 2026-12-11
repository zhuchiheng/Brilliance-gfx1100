# Benchmark aligned with the lcz.me reports (topic/3758, 3716):
#
#   - one fresh random prefix per context size, so cache_n stays 0 (verified in output)
#   - prompt length pinned with /tokenize, not estimated from characters
#   - 256 tokens generated per request (short outputs understate a spec-decoding engine:
#     topic/3716 measured 32.9 tok/s at max_tokens=32 against 163.9 at 128)
#   - three runs per size, median reported
#   - prefill and decode read from the engine's own timings, never mixed
#
# Usage: powershell -File bench-aligned.ps1 [-Base http://127.0.0.1:8099] [-Runs 3]

param(
    [string]$Base = 'http://127.0.0.1:8099',
    [int]$Runs = 3,
    [int]$GenTokens = 256
)

$ErrorActionPreference = 'Stop'
$utf8 = New-Object System.Text.UTF8Encoding $false

function Invoke-Json($uri, $obj, $timeoutSec) {
    $bytes = $utf8.GetBytes(($obj | ConvertTo-Json -Compress -Depth 10))
    $r = Invoke-WebRequest -Uri $uri -Method Post -Body $bytes `
        -ContentType 'application/json; charset=utf-8' -UseBasicParsing -TimeoutSec $timeoutSec
    return $r.Content | ConvertFrom-Json
}

function Get-TokenCount($text) {
    $j = Invoke-Json "$Base/tokenize" @{ model = 'qwen4-unc'; prompt = $text } 180
    return $j.tokens.Count
}

# Build a prompt of about $target tokens. Each call gets its own random lead-in so no
# two runs share a prefix and the engine cannot serve one from cache.
function New-Prompt([int]$target, [string]$tag) {
    $filler = 'The quick brown fox jumps over the lazy dog and keeps running through the forest. '
    $lines = [math]::Max(1, [int]($target / 14))
    $text = "[$tag] " + ($filler * $lines)

    $n = Get-TokenCount $text
    if ($n -le $target) { return @{ Text = $text; Tokens = $n } }

    # Too long: binary search the line count until it fits under the target.
    $lo = 1
    $hi = $lines
    while ($hi - $lo -gt 1) {
        $mid = [int](($lo + $hi) / 2)
        $probe = "[$tag] " + ($filler * $mid)
        if ((Get-TokenCount $probe) -le $target) { $lo = $mid } else { $hi = $mid }
    }
    $text = "[$tag] " + ($filler * $lo)
    return @{ Text = $text; Tokens = (Get-TokenCount $text) }
}

function Get-Median($values) {
    $sorted = @($values | Sort-Object)
    $n = $sorted.Count
    if ($n -eq 0) { return 0 }
    if ($n % 2 -eq 1) { return $sorted[[int](($n - 1) / 2)] }
    return ($sorted[$n / 2 - 1] + $sorted[$n / 2]) / 2
}

$sizes = @(
    @{ Label = '4K';   Tokens = 4000 },
    @{ Label = '16K';  Tokens = 16000 },
    @{ Label = '32K';  Tokens = 32000 },
    @{ Label = '64K';  Tokens = 64000 },
    @{ Label = '128K'; Tokens = 128000 }
)

$results = @()

foreach ($size in $sizes) {
    Write-Host ''
    Write-Host ("=== {0}  (target {1:N0} tokens, {2} runs)" -f $size.Label, $size.Tokens, $Runs)

    $prefill = @(); $decode = @(); $ttft = @(); $accept = @(); $actual = @(); $cached = @()

    for ($run = 1; $run -le $Runs; $run++) {
        $tag = "{0}-{1}-{2}" -f $size.Label, $run, ([guid]::NewGuid().ToString('N').Substring(0, 8))
        $p = New-Prompt $size.Tokens $tag

        $body = @{
            model            = 'qwen4-unc'
            prompt           = $p.Text
            max_tokens       = $GenTokens
            temperature      = 0
            ignore_eos       = $true
            reasoning_effort = 'none'
        }
        $j = Invoke-Json "$Base/v1/completions" $body 3600
        $t = $j.timings

        $prefill += [double]$t.prompt_per_second
        $decode  += [double]$t.predicted_per_second
        $ttft    += [double]$t.ttft_ms
        $actual  += [int]$t.prompt_n
        $cached  += [int]$t.cache_n
        if ($t.draft_n -gt 0) { $accept += [double]($t.draft_n_accepted / $t.draft_n) }

        Write-Host ("  run {0}: {1,7:N0} tok | prefill {2,7:N0} tok/s | TTFT {3,6:N2} s | decode {4,6:N1} tok/s | cache {5}" -f `
            $run, $t.prompt_n, $t.prompt_per_second, ($t.ttft_ms / 1000), $t.predicted_per_second, $t.cache_n)
    }

    $results += [pscustomobject]@{
        Size       = $size.Label
        Tokens     = [int](Get-Median $actual)
        Cached     = [int](Get-Median $cached)
        Prefill    = [math]::Round((Get-Median $prefill), 0)
        TTFT_s     = [math]::Round((Get-Median $ttft) / 1000, 2)
        Decode     = [math]::Round((Get-Median $decode), 1)
        Accept_pct = if ($accept.Count) { [math]::Round((Get-Median $accept) * 100, 0) } else { $null }
    }
}

Write-Host ''
Write-Host '================================================================'
Write-Host ' Radiance / Qwen4-35B-A3B IQ4R-V4 / RX 7900 XTX gfx1100 / Windows'
Write-Host (' gen {0} tokens, temperature 0, ignore_eos, median of {1}' -f $GenTokens, $Runs)
Write-Host '================================================================'
$results | Format-Table -AutoSize

Write-Host 'Markdown:'
Write-Host ''
Write-Host '| context | prompt tokens | cache | prefill tok/s | TTFT | decode tok/s | accept |'
Write-Host '|---|---:|---:|---:|---:|---:|---:|'
foreach ($r in $results) {
    $acc = if ($null -ne $r.Accept_pct) { "$($r.Accept_pct)%" } else { 'n/a' }
    Write-Host ("| {0} | {1:N0} | {2} | {3:N0} | {4:N2} s | {5:N1} | {6} |" -f `
        $r.Size, $r.Tokens, $r.Cached, $r.Prefill, $r.TTFT_s, $r.Decode, $acc)
}
Write-Host ''
