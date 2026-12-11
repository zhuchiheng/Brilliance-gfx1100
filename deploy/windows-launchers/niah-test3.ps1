# NIAH, third attempt: minimal probe, minimal question, one variable at a time.
#
# What the first two attempts taught:
#   - a probe sentence written in the haystack's own narrative register gets
#     continued rather than retrieved; the model treats it as more prose
#   - a long instruction at the end (asking the model to answer only the code) is
#     also treated as prose, and the model resumes the sentence the haystack was
#     cut in
#   - only a probe repeated twice retrieved reliably, which tests repetition, not
#     retrieval
#
# So this version uses the shape the English NIAH literature uses:
#   haystack: one sentence, plain, declarative, no narrative framing
#   question: three to six words, no instruction, no request to suppress output
#   separator: a line of dashes and the word for "question", nothing else
#
# It also records whether the answer came back at all, so a model that continues
# the prose is scored as a miss rather than as an ambiguous result.
#
# Usage:
#   powershell -File niah-test3.ps1 -Targets 32000 -Depths 0.1,0.5,0.9

param(
    [string]$Base    = 'http://127.0.0.1:8099',
    [string]$BookDir = 'D:\software\_novel_test\lijiacheng\chapters',
    [string]$Targets = '32000,128000,256000',
    [string]$Depths  = '0.10,0.50,0.90',
    [int]$GenTokens  = 32,
    [int]$Repeat     = 3,
    [string]$OutFile = 'D:\software\_novel_test\niah-result3.txt'
)

$ErrorActionPreference = 'Stop'
$utf8 = New-Object System.Text.UTF8Encoding $false

$targetList = @($Targets -split '[,;\s]+' | Where-Object { $_ -ne '' } | ForEach-Object { [int]$_ })
$depthList  = @($Depths  -split '[,;\s]+' | Where-Object { $_ -ne '' } | ForEach-Object { [double]$_ })

function ConvertFrom-Escapes([string]$s) {
    return [regex]::Replace($s, '\\u([0-9A-Fa-f]{4})', { param($m) [string][char][Convert]::ToInt32($m.Groups[1].Value, 16) })
}

# The probe: one short declarative sentence, no framing, no narrative voice.
# \u7F16\u53F7 ZK-4827-QM\u3002  =  "code: ZK-4827-QM."
$probe = ConvertFrom-Escapes '\u7F16\u53F7\uFF1AZK-4827-QM\u3002'
# The question: three characters plus a question mark.
# \u7F16\u53F7\uFF1F  =  "code?"
$question = ConvertFrom-Escapes '\u7F16\u53F7\uFF1F'
# Separator: \u95EE\uFF1A  =  "Q:"
$sepWord = ConvertFrom-Escapes '\u95EE\uFF1A'

function Invoke-Json($uri, $obj, $timeoutSec) {
    $bytes = $utf8.GetBytes(($obj | ConvertTo-Json -Compress -Depth 10))
    $r = Invoke-WebRequest -Uri $uri -Method Post -Body $bytes `
        -ContentType 'application/json; charset=utf-8' -UseBasicParsing -TimeoutSec $timeoutSec
    return $r.Content | ConvertFrom-Json
}
function Get-TokenCount([string]$t) { return (Invoke-Json "$Base/tokenize" @{ model = 'qwen4-unc'; prompt = $t } 300).tokens.Count }

if (-not (Test-Path $BookDir)) { throw "no such directory: $BookDir" }
$parts = New-Object System.Collections.ArrayList
foreach ($f in (Get-ChildItem $BookDir -Filter '*.txt' | Sort-Object Name)) {
    [void]$parts.Add([System.IO.File]::ReadAllText($f.FullName, $utf8))
}
$unit = $parts -join "`n"
$unitTok = Get-TokenCount $unit
$tpc = $unit.Length / [math]::Max(1, $unitTok)

Write-Host ("probe    : {0}" -f $probe)
Write-Host ("question : {0}" -f $question)
Write-Host ("haystack : {0:N0} chars = {1:N0} tok" -f $unit.Length, $unitTok)
Write-Host ("runs     : {0} lengths x {1} depths x {2} repeats" -f $targetList.Count, $depthList.Count, $Repeat)
Write-Host ''

$rows = New-Object System.Collections.ArrayList

foreach ($target in $targetList) {
    foreach ($depth in $depthList) {
        $results = @()
        for ($r = 1; $r -le $Repeat; $r++) {
            $need = [int]($target * $tpc)
            $reps = [math]::Max(1, [int][math]::Ceiling($need / $unit.Length))
            $hay = $unit * $reps
            if ($hay.Length -gt $need) {
                $cut = $need
                while ($cut -lt $hay.Length -and $hay[$cut] -ne "`n") { $cut++ }
                $hay = $hay.Substring(0, $cut)
            }

            # Insert the probe at the depth.
            $pos = [int]($hay.Length * $depth)
            while ($pos -lt $hay.Length -and $hay[$pos] -ne "`n") { $pos++ }
            $hay = $hay.Substring(0, $pos) + "`n" + $probe + "`n" + $hay.Substring($pos)

            # End on a paragraph boundary so the model has nothing to continue.
            $end = $hay.Length
            $guard = 0
            while ($end -gt 1 -and $guard -lt 8000) {
                if ($hay[$end-1] -eq "`n") {
                    $k = $end - 2
                    while ($k -gt 0 -and ($hay[$k] -eq ' ' -or $hay[$k] -eq "`t")) { $k-- }
                    if ($k -gt 0 -and $hay[$k] -eq "`n") { break }
                }
                $end--; $guard++
            }
            if ($end -gt 0) { $hay = $hay.Substring(0, $end) }

            # Unique nonce so the prefix cache cannot serve this prompt.
            $nonce = [guid]::NewGuid().ToString('N').Substring(0, 10)
            $prompt = "[$nonce]`n" + $hay + "`n`n---`n`n" + $sepWord + $question

            $body = @{ model='qwen4-unc'; prompt=$prompt; max_tokens=$GenTokens; temperature=0; reasoning_effort='none' }
            $j = Invoke-Json "$Base/v1/completions" $body 3600
            $t = $j.timings
            $ans = ''
            foreach ($ln in ($j.choices[0].text -split "`r?`n")) { if ($ln.Trim().Length -gt 0) { $ans = $ln.Trim(); break } }

            $results += [pscustomobject]@{
                Hit   = ($ans.ToUpper() -match 'ZK-4827')
                Ans   = $ans
                Cache = $t.cache_n
                Tok   = $t.cache_n + $t.prompt_n
                TTFT  = $t.ttft_ms / 1000
                Pre   = $t.prompt_per_second
            }
        }
        $hits = ($results | Where-Object { $_.Hit }).Count
        $valid = ($results | Where-Object { $_.Cache -eq 0 }).Count
        $rows += [pscustomobject]@{
            Target = $target
            Tok    = [int](($results | Measure-Object -Property Tok -Average).Average)
            Depth  = ('{0:P0}' -f $depth)
            Hits   = "$hits/$Repeat"
            Rate   = [math]::Round($hits / $Repeat * 100)
            Valid  = "$valid/$Repeat"
            TTFT   = [math]::Round((($results | Measure-Object -Property TTFT -Average).Average), 1)
            Sample = if ($results[0].Ans.Length -gt 30) { $results[0].Ans.Substring(0, 30) } else { $results[0].Ans }
        }
        Write-Host ("  {0,7} tok {1,5} : {2}/{3} hit  (cache=0: {4}/{3})  ttft {5,5:N1}s  first: {6}" -f `
            $rows[$rows.Count-1].Tok, $rows[$rows.Count-1].Depth, $hits, $Repeat, $valid, $rows[$rows.Count-1].TTFT, $rows[$rows.Count-1].Sample)
    }
}

# ---- report ------------------------------------------------------------------
$lines = New-Object System.Collections.ArrayList
[void]$lines.Add('NIAH attempt 3: minimal probe, minimal question')
[void]$lines.Add('')
[void]$lines.Add(("- probe    : {0}" -f $probe))
[void]$lines.Add(("- question : {0}" -f $question))
[void]$lines.Add(("- prompt   : [nonce] + haystack + ""---"" + the separator word and question"))
[void]$lines.Add(("- haystack : real Chinese prose; unique nonce defeats the prefix cache,"))
[void]$lines.Add(("             and every run reports cache_n so a cached run is visible"))
[void]$lines.Add(("- repeats  : {0} per cell, hit rate reported" -f $Repeat))
[void]$lines.Add('')
[void]$lines.Add('| target tok | actual tok | depth | hits | rate | cache=0 | avg TTFT | first answer |')
[void]$lines.Add('|---:|---:|---:|---|---:|---|---:|---|')
foreach ($r in $rows) {
    [void]$lines.Add(("| {0:N0} | {1:N0} | {2} | {3} | {4}% | {5} | {6:N1}s | {7} |" -f `
        $r.Target, $r.Tok, $r.Depth, $r.Hits, $r.Rate, $r.Valid, $r.TTFT, ($r.Sample -replace '\|', '\|')))
}
$totalHits = 0; $totalRuns = 0
foreach ($r in $rows) { $totalHits += [int]($r.Hits.Split('/')[0]); $totalRuns += [int]($r.Hits.Split('/')[1]) }
[void]$lines.Add('')
[void]$lines.Add(("overall: {0} / {1} = {2}%" -f $totalHits, $totalRuns, [math]::Round($totalHits / $totalRuns * 100)))

$text = $lines -join "`n"
Write-Host ''
Write-Host $text
[System.IO.File]::WriteAllText($OutFile, $text, $utf8)
Write-Host ''
Write-Host ("written: {0}" -f $OutFile)
