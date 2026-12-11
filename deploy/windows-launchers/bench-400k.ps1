# Long-prompt prefill/decode at 256K / 384K / 400K under the FINAL config
# (draft-hybrid on, checkpoint-dtype f16, depth ceiling 3 + adaptive).
# All prior long-context numbers predate the two adopted changes, so this is the
# first measurement of the shipped stack.
#
# NO repeated text: a repeated haystack would let prompt-copy drafting recite the
# second copy at near-100% acceptance and inflate decode. The haystack is cut from
# ~550K tokens of distinct material in order: formal-verify md (English), the
# biography novel (Chinese), r3d_rows.cpp (C++), and the tail where generation
# continues is fresh novel prose.
#
# Protocol (session-hardened): unique nonce per call (cache_n must be 0 or the run
# is scored invalid), one discarded warm call per size, median of three measured,
# ignore_eos + 256 tokens, memory sampled around every size, engine timings only.
#
# Pure ASCII (PS 5.1 ANSI trap).

$ErrorActionPreference = 'Stop'
$utf8 = New-Object System.Text.UTF8Encoding $false
$Base = 'http://127.0.0.1:8099'
$Log  = 'D:\software\_novel_test\bench-400k.log'

function Log($m) { if (-not $m) { $m = ' ' }; $l = ('{0}  {1}' -f (Get-Date -Format 'HH:mm:ss'), $m); Write-Output $l; Add-Content $Log $l -Encoding ASCII }
function Invoke-Json($uri, $obj, $to) {
    $bytes = $utf8.GetBytes(($obj | ConvertTo-Json -Compress -Depth 10))
    (Invoke-WebRequest -Uri $uri -Method Post -Body $bytes -ContentType 'application/json; charset=utf-8' -UseBasicParsing -TimeoutSec $to).Content | ConvertFrom-Json
}

Set-Content $Log "=== bench-400k start $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" -Encoding ASCII

# ---- corpus: three distinct sections -----------------------------------------
$md = [System.IO.File]::ReadAllText('C:\Users\X\.dsh\profiles\desktop\node_modules\dsh-vibe-math\prompt-corpus-v2\formal-verify-v2.md', $utf8)
$parts = @()
foreach ($f in (Get-ChildItem 'D:\software\_novel_test\lijiacheng\chapters' -Filter '*.txt' | Sort-Object Name)) {
    $parts += [System.IO.File]::ReadAllText($f.FullName, $utf8)
}
$book = $parts -join "`n"
$cpp  = [System.IO.File]::ReadAllText('D:\software\_brilliance_probe\libr3d\r3d_rows.cpp', $utf8)

function Cpt([string]$text) {   # chars per token, measured on a middle slice
    $start = [int]($text.Length * 0.4)
    $slice = $text.Substring($start, [math]::Min(20000, $text.Length - $start))
    $n = (Invoke-Json "$Base/tokenize" @{ model='qwen4-unc'; prompt=$slice } 300).tokens.Count
    return $slice.Length / [math]::Max(1, $n)
}
$sections = @()
foreach ($pair in @(@('md',$md), @('book',$book), @('cpp',$cpp))) {
    $c = Cpt $pair[1]
    $sections += [pscustomobject]@{ Name=$pair[0]; Text=$pair[1]; Cpt=$c }
    Log ("section {0,-5} {1,9:N0} chars, chars/token {2:N2} ~= {3:N0} tok" -f $pair[0], $pair[1].Length, $c, ($pair[1].Length/$c))
}

function Build-Haystack([int]$target) {
    $sb = New-Object System.Text.StringBuilder
    $want = $target
    foreach ($sec in $sections) {
        $secTok = $sec.Text.Length / $sec.Cpt
        if ($secTok -ge $want) {
            $take = [int]($want * $sec.Cpt)
            [void]$sb.Append($sec.Text.Substring(0, [math]::Min($take, $sec.Text.Length)))
            $want = 0
            break
        } else {
            [void]$sb.Append($sec.Text)
            $want -= [int]$secTok
        }
    }
    $hay = $sb.ToString()
    $cut = $hay.Length
    while ($cut -lt $hay.Length -and $hay[$cut] -ne "`n") { $cut++ }
    if ($cut -lt $hay.Length) { $hay = $hay.Substring(0, $cut) }
    return $hay
}

$mem = (Get-Counter '\Memory\Available MBytes').CounterSamples[0].CookedValue
Log ("pre-test Available RAM: {0:N1} GB" -f ($mem/1024))

foreach ($target in @(256000, 384000, 400000)) {
    Log ("--- target {0:N0} tok ---" -f $target)
    $hay = Build-Haystack $target
    Log ("  haystack chars: {0:N0}" -f $hay.Length)

    $runs = @()
    for ($i = 0; $i -lt 4; $i++) {
        $nonce = [guid]::NewGuid().ToString('N').Substring(0, 12)
        $prompt = "[$nonce]`n" + $hay
        $tag = if ($i -eq 0) { 'warm' } else { "run$i" }
        $sw = [Diagnostics.Stopwatch]::StartNew()
        try {
            $j = Invoke-Json "$Base/v1/completions" @{ model='qwen4-unc'; prompt=$prompt; max_tokens=256; temperature=0; ignore_eos=$true; reasoning_effort='none' } 1800
        } catch { Log ("  $tag FAILED: $($_.Exception.Message)"); continue }
        $sw.Stop()
        $t = $j.timings
        $actual = $t.cache_n + $t.prompt_n
        Log ("  {0,-4} actual={1,7:N0} cache={2,6:N0} ttft={3,7:N1}s prefill={4,6:N0} decode={5,6:N1} wall={6,6:N1}s" -f `
             $tag, $actual, $t.cache_n, ($t.ttft_ms/1000), $t.prompt_per_second, $t.predicted_per_second, $sw.Elapsed.TotalSeconds)
        if ($i -gt 0) {
            if ($t.cache_n -ne 0) { Log '  !! cache nonzero - scored INVALID'; continue }
            $runs += [pscustomobject]@{ A=$actual; TTFT=$t.ttft_ms/1000; PF=$t.prompt_per_second; DEC=$t.predicted_per_second }
        }
    }
    if ($runs.Count -ge 3) {
        $mt = @($runs.TTFT | Sort-Object); $mp = @($runs.PF | Sort-Object); $mdv = @($runs.DEC | Sort-Object)
        $mid = [int]($runs.Count/2)
        Log ("  MEDIAN: actual={0:N0} tok | TTFT {1:N1}s | prefill {2:N0} tok/s | decode {3:N1} tok/s" -f `
             $runs[0].A, $mt[$mid], $mp[$mid], $mdv[$mid])
    } else { Log '  fewer than 3 valid runs' }

    try {
        $s = (Invoke-WebRequest "$Base/stats" -UseBasicParsing -TimeoutSec 30).Content | ConvertFrom-Json
        $pos = ($s.draft_positions | ForEach-Object { [math]::Round($_.rate*100) }) -join '/'
    } catch { $pos = '?' }
    $mem2 = (Get-Counter '\Memory\Available MBytes').CounterSamples[0].CookedValue
    Log ("  after: Available RAM {0:N1} GB | draft positions acc={1}" -f ($mem2/1024), $pos)
}

Log 'BENCH-400K DONE'
